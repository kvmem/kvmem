"""Model-free invariants for PolyStrata's unified monitor."""
import collections
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'backends/polystrata/terminal'))
from serve.kvmem_monitor import StorageLog, execution, snapshot


class MonitorTest(unittest.TestCase):
    def service(self):
        now = time.time()
        return NS(started_at=now-10, status_lock=threading.Lock(), live_reqs={}, status={'busy':False},
                  rate=[], history=[], totals={'requests':0}, kvmem_monitor_gpu_uuid='GPU-test',
                  kvmem_monitor_log=StorageLog(), engine=NS(batch=0, info={'kvmem_host_mib':256,'ssd':0}),
                  telemetry=NS(snapshot=lambda: {'now':{'gpu_util':42,'ram_used':123},
                     'static':{'gpu_name':'test GPU'},'sampled_at_ms':(now-8)*1000}),
                  _rate_of=lambda st, rate: rate[-1][1])

    def test_lifecycle_parallel_rates_identity_privacy_and_missing(self):
        s = self.service();now=time.time()
        a = {'busy':True,'started':now-1,'first_token':now-.5,'generated':12,
             'prompt_tokens':100,'max_tokens':50,'kvmem_monitor_id':'a','tail':'SECRET'}
        b = dict(a, kvmem_monitor_id='b',generated=25)
        s.live_reqs={1:(a,[(now,8)]),2:(b,[(now,17)])};s.engine.batch=2
        with patch('serve.kvmem_monitor.time.time', return_value=now):
            x=snapshot(s)
        self.assertEqual([r['decode_tps'] for r in x['active']],[8,17])
        self.assertEqual([r['decode_tps_mean'] for r in x['active']],[24,50])
        self.assertEqual([r['id'] for r in x['active']],['a','b'])
        self.assertNotIn('SECRET',str(x))
        self.assertIsNone(x['kvmem']['retained_sessions'])
        self.assertIsNone(x['kvmem']['host_payload_bytes'])
        self.assertLess(x['hardware']['sampled_at_ms'],x['sampled_at_ms']-5000)
        self.assertEqual(execution(s)['monitor_devices'],[{'uuid':'GPU-test'}])
        s.live_reqs={};s.status=a;s.rate=[(now,8)];s.engine.batch=0
        s.engine.reused=80;s.engine.prefill_tok_s_mean=250
        row=snapshot(s)['active'][0]
        self.assertEqual(row['cached_tokens'],80)
        self.assertEqual(row['prefill_tps'],250)
        a.update(planned_cached_tokens=90,actual_cached_tokens=80,cache_source='shared')
        s.engine.batch=2;s.live_reqs={1:(a,[(now,8)])}
        live=snapshot(s)['active'][0]
        self.assertEqual(live['cached_tokens'],80)
        self.assertEqual(live['planned_cached_tokens'],90)
        self.assertEqual(live['cache_source'],'shared')
        s.engine.batch=0
        s.status={'busy':False}
        s.live_reqs={};s.history=[{'time':now-1,'duration_s':1,'finish':'disconnect',
            'output_tokens':1,'decode_tok_s':1000000,'kvmem_monitor_id':'a',
            'prompt_tokens':100,'reused':90,'prompt_read':10,'prompt_ms':20,
            'planned_cached_tokens':90,'actual_cached_tokens':90,'cache_source':'shared'}]
        x=snapshot(s)
        self.assertFalse(x['active']);self.assertEqual(x['recent'][0]['id'],'a')
        self.assertEqual(x['recent'][0]['decode_tps'],0)
        self.assertEqual(x['recent'][0]['decode_tps_mean'],0)
        self.assertEqual(x['recent'][0]['status'],'disconnected')
        self.assertEqual(x['recent'][0]['prefill_tps'],500)
        self.assertEqual(x['recent'][0]['planned_cached_tokens'],90)
        self.assertEqual(x['recent'][0]['actual_cached_tokens'],90)
        self.assertEqual(x['recent'][0]['cache_source'],'shared')

    def test_log_partial_line_and_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'native.log';path.write_bytes(b'KVMEM_STORAGE host_bytes=42\nKVMEM_SESSIONS parked=2')
            engine=NS(log_path=str(path),log_start=0);log=StorageLog()
            self.assertEqual(log.poll(engine),{'host_bytes':42})
            with path.open('ab') as stream:stream.write(b' restores=3\n')
            self.assertEqual(log.poll(engine)['parked'],2)
            engine.log_start=path.stat().st_size
            self.assertEqual(log.poll(engine),{})
            path.write_bytes(b'KVMEM_STORAGE host_bytes=1\n')
            self.assertEqual(log.poll(engine),{'host_bytes':1})

    def test_shared_bytes_are_native_counters(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'native.log'
            path.write_text('KVMEM_SHARED logical_payload_bytes=120 physical_payload_bytes=80 sharing_credit_bytes=40 shared_forks=2\n'
                            'KVMEM_SHARED logical_state_bytes=200 physical_state_bytes=100 state_sharing_credit_bytes=100 state_references=2\n')
            engine=NS(log_path=str(path),log_start=0)
            counters=StorageLog().poll(engine)
            self.assertEqual(counters['sharing_credit_bytes'],40)
            self.assertEqual(counters['physical_state_bytes'],100)
            self.assertEqual(counters['state_references'],2)

    def test_global_batch_catalog_and_native_request_observations(self):
        s=self.service();s.engine.batch=2;s.engine.gen=4
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'native.log'
            path.write_text('KVMEM_SESSIONS parked=3 evictions=2 restores=7\nKVMEM_SHARED scope_version=2 logical_payload_bytes=120 physical_payload_bytes=80\n')
            s.engine.log_path=str(path);s.engine.log_start=0
            s.kvmem_reuse_generation=(id(s.engine),4)
            s.kvmem_reuse_totals={'own':5,'shared':3,'miss':2}
            usage=snapshot(s)['kvmem']
            self.assertEqual(usage['retained_sessions'],3)
            self.assertEqual(usage['history_evictions'],2)
            self.assertEqual(usage['history_hits'],8)
            self.assertEqual(usage['shared_history_hits'],3)
            self.assertEqual(usage['history_misses'],2)
            self.assertEqual(usage['sampling_scope'],'request_end_all_native_sequences')
            s.engine.gen+=1
            self.assertIsNone(snapshot(s)['kvmem']['history_hits'])

    def test_native_capacity_groups_are_distinct_from_snapshot_records(self):
        s=self.service()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'native.log'
            path.write_text('KVMEM_SESSIONS parked=12 parked_groups=3 evictions=2 restores=7\n')
            s.engine.log_path=str(path);s.engine.log_start=0
            usage=snapshot(s)['kvmem']
            self.assertEqual(usage['retained_sessions'],3)
            self.assertEqual(usage['retained_records'],12)

    def test_live_prefill_progress_solo_fallback_and_batch_isolation(self):
        s = self.service()
        now = time.time()
        # Untracked solo request falls back to engine.progress/progress_ms/reused while reading.
        s.engine.batch = 0
        s.engine.progress = (60, 100)
        s.engine.progress_ms = 200.0
        s.engine.reused = 20
        s.engine.prefill_tok_s_mean = 200.0
        s.status = {'busy': True, 'started': now - 0.3, 'first_token': None, 'generated': 0,
                    'prompt_tokens': 100, 'max_tokens': 32, 'kvmem_monitor_id': 'solo-1'}
        with patch('serve.kvmem_monitor.time.time', return_value=now):
            row = snapshot(s)['active'][0]
        self.assertEqual(row['status'], 'reading')
        self.assertEqual(row['prompt_processed_tokens'], 60)
        self.assertEqual(row['prefill_elapsed_ms'], 200.0)
        self.assertEqual(row['cached_tokens'], 20)
        self.assertEqual(row['prefill_ms'], 200.0)
        self.assertEqual(row['prefill_tps'], 200.0)

        # Tracked batch requests isolate per-request progress and ignore stale global engine.progress.
        s.engine.batch = 2
        s.engine.progress = (9999, 9999)
        s.engine.progress_ms = 9999.0
        s.engine.reused = 9999
        s.status = {'busy': False}
        req_a = {'busy': True, 'started': now - 1.0, 'first_token': None, 'generated': 0,
                 'prompt_tokens': 16384, 'max_tokens': 64, 'kvmem_monitor_id': 'req-a',
                 '_kvmem_prefill_tracked': True, 'actual_cached_tokens': 8192,
                 'prompt_processed_tokens': 9216, 'prefill_elapsed_ms': 512.0, 'prefill_tps': 2000.0}
        req_b = {'busy': True, 'started': now - 0.2, 'first_token': None, 'generated': 0,
                 'prompt_tokens': 4096, 'max_tokens': 64, 'kvmem_monitor_id': 'req-b',
                 '_kvmem_prefill_tracked': True}
        s.live_reqs = {1: (req_a, []), 2: (req_b, [])}
        with patch('serve.kvmem_monitor.time.time', return_value=now):
            rows = {r['id']: r for r in snapshot(s)['active']}
        self.assertEqual(rows['req-a']['prompt_processed_tokens'], 9216)
        self.assertEqual(rows['req-a']['prefill_elapsed_ms'], 512.0)
        self.assertEqual(rows['req-a']['cached_tokens'], 8192)
        self.assertEqual(rows['req-a']['prefill_tps'], 2000.0)
        self.assertIsNone(rows['req-b']['prompt_processed_tokens'])
        self.assertIsNone(rows['req-b']['prefill_elapsed_ms'])
        self.assertIsNone(rows['req-b']['cached_tokens'])
        self.assertIsNone(rows['req-b']['prefill_tps'])

    def test_control_pp_and_resume_update_tracked_status_until_first_token(self):
        from serve.server import Service, StrataEngine

        class ScriptedLines:
            def __init__(self, lines):
                self._lines = list(lines)

            def get(self, *, timeout):
                return self._lines.pop(0)

        engine = StrataEngine.__new__(StrataEngine)
        engine.batch, engine.gen = 2, 1
        engine.cache_reuse = {}
        engine.prefill_progress = None
        engine.last = {}
        engine._ctl_mode = 'batch'
        engine.lines = ScriptedLines([
            'CACHE_REUSE planned_cached_tokens=8192 actual_cached_tokens=8192 cache_source=shared\n',
            'RESUME 8192\n',
            'PP 9216 16384 512 2000.0\n',
            'T 42\n',
            'DONE 1 16384 512 10 stop\n',
        ])
        service = Service.__new__(Service)
        service.engine = engine
        service.status_lock = threading.Lock()
        st = {'busy': True, 'started': time.time(), 'first_token': None, 'generated': 0,
              'prompt_tokens': 16384, 'max_tokens': 64, 'kvmem_monitor_id': 'ctl-1',
              '_kvmem_prefill_tracked': True}
        service._begin_native_cache_observation(st)
        tokens = []
        control = engine._control(threading.Event(), tokens.append)
        try:
            self.assertIsNone(next(control))  # CACHE_REUSE
            service._observe_native_cache(st, {})
            service._observe_prefill_progress(st)
            self.assertIsNone(next(control))  # PP (after RESUME)
            service._observe_native_cache(st, {})
            service._observe_prefill_progress(st)
            self.assertEqual(st['prompt_processed_tokens'], 9216)
            self.assertEqual(st['prefill_elapsed_ms'], 512.0)
            self.assertEqual(st['prefill_reused_tokens'], 8192)
            self.assertEqual(st['prefill_tps'], 2000.0)
            self.assertFalse(next(control))   # T 42
            st['first_token'] = time.time()
            engine._record_prefill_progress(processed=12345, elapsed_ms=999.0, rate=111.0)
            service._observe_prefill_progress(st)
            self.assertEqual(st['prompt_processed_tokens'], 9216)
            self.assertEqual(st['prefill_elapsed_ms'], 512.0)
        finally:
            control.close()

    def test_prefill_compute_and_kvmem_timing_split_live_and_recent(self):
        from serve.server import Service, StrataEngine

        class ScriptedLines:
            def __init__(self, lines):
                self._lines = list(lines)

            def get(self, *, timeout):
                return self._lines.pop(0)

        engine = StrataEngine.__new__(StrataEngine)
        engine.batch, engine.gen = 0, 1
        engine.cache_reuse = {}
        engine.prefill_progress = None
        engine.last = {}
        engine._ctl_mode = 'solo'
        engine.lines = ScriptedLines([
            'CACHE_REUSE planned_cached_tokens=8192 actual_cached_tokens=8192 cache_source=own restore_path=continuation\n',
            'RESUME 8192\n',
            'PP 10240 16384 2000 1024.0 compute_ms=1024.0 kvmem_ms=976.0\n',
            'T 42\n',
            'DONE 16 16384 5000.0 320.0 stop 8 10 8192 50 60 0 0 0.0 8192 0 '
            'planned_cached_tokens=8192 actual_cached_tokens=8192 cache_source=own cache_semantics_revision=2 '
            'restore_path=continuation prefill_compute_ms=3200.0 kvmem_ms=1800.0 '
            'kvmem_restore_ms=200.0 kvmem_paging_ms=900.0 kvmem_checkpoint_ms=100.0 kvmem_recall_ms=600.0\n',
        ])
        service = Service.__new__(Service)
        service.engine = engine
        service.status_lock = threading.Lock()
        st = {'busy': True, 'started': time.time(), 'first_token': None, 'generated': 0,
              'prompt_tokens': 16384, 'max_tokens': 64, 'kvmem_monitor_id': 'split-1',
              '_kvmem_prefill_tracked': True}
        service._begin_native_cache_observation(st)
        tokens = []
        control = engine._control(threading.Event(), tokens.append)
        try:
            self.assertIsNone(next(control))  # CACHE_REUSE
            service._observe_native_cache(st, {})
            self.assertIsNone(next(control))  # PP with compute_ms / kvmem_ms
            service._observe_prefill_progress(st)
            self.assertEqual(st['prefill_compute_ms'], 1024.0)
            self.assertEqual(st['kvmem_ms'], 976.0)
            self.assertFalse(next(control))   # T 42
            with self.assertRaises(StopIteration):
                next(control)                 # DONE
        finally:
            control.close()

        self.assertEqual(engine.last['prefill_compute_ms'], 3200.0)
        self.assertEqual(engine.last['kvmem_ms'], 1800.0)
        self.assertEqual(engine.last['kvmem_restore_ms'], 200.0)
        self.assertEqual(engine.last['kvmem_paging_ms'], 900.0)
        self.assertEqual(engine.last['kvmem_checkpoint_ms'], 100.0)
        self.assertEqual(engine.last['kvmem_recall_ms'], 600.0)

        s = self.service()
        now = time.time()
        s.history = [{
            'time': now - 5, 'duration_s': 5.3, 'finish': 'stop', 'output_tokens': 16,
            'decode_tok_s': 50.0, 'kvmem_monitor_id': 'split-1',
            'prompt_tokens': 16384, 'reused': 8192, 'prompt_read': 8192, 'prompt_ms': 5000.0,
            'prefill_compute_ms': 3200.0, 'kvmem_ms': 1800.0,
            'kvmem_restore_ms': 200.0, 'kvmem_paging_ms': 900.0,
            'kvmem_checkpoint_ms': 100.0, 'kvmem_recall_ms': 600.0,
        }]
        rec = snapshot(s)['recent'][0]
        self.assertAlmostEqual(rec['prefill_tps'], 8192 * 1000 / 5000.0)
        self.assertAlmostEqual(rec['prefill_compute_tps'], 8192 * 1000 / 3200.0)
        self.assertEqual(rec['prefill_compute_ms'], 3200.0)
        self.assertEqual(rec['kvmem_ms'], 1800.0)
        self.assertEqual(rec['kvmem_restore_ms'], 200.0)
        self.assertEqual(rec['kvmem_paging_ms'], 900.0)
        self.assertEqual(rec['kvmem_checkpoint_ms'], 100.0)
        self.assertEqual(rec['kvmem_recall_ms'], 600.0)


if __name__ == '__main__':unittest.main()
