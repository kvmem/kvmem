"""Performance evidence failure injection without a server or GPU."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from benchmark_evidence import (ERROR_BODY_LIMIT, input_provenance, record_http_turn,
                                validate_performance_input, verify_layerwise_question, verify_question_query)
from layerwise_probe import score_register


class EvidenceTest(unittest.TestCase):
    def record(self, action):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        native = Path(directory.name) / 'native.log'
        native.write_bytes(b'previous turn\n')
        row = {'turns': []}
        snapshots = []
        body = {'messages': [{'role': 'user', 'content': 'question'}]}
        class Opener:
            def open(self, request, timeout):
                with native.open('ab') as stream:
                    stream.write(b'question native evidence\n')
                return action(request)
        def invoke():
            return record_http_turn(Opener(), 'http://fixture.invalid/v1/chat/completions', body,
                                    'question', native, row, lambda: snapshots.append(copy.deepcopy(row)))
        return invoke, row, snapshots, body

    def test_success_records_intent_before_send_and_question_log_only(self):
        invoke, row, snapshots, body = self.record(lambda _: io.BytesIO(b'{"ok":true}'))
        turn = invoke()
        self.assertEqual(snapshots[0]['turns'][0]['status'], 'running')
        self.assertEqual(turn['response'], {'ok': True})
        self.assertEqual(turn['native'], 'question native evidence\n')
        body['messages'].clear()
        self.assertEqual(len(turn['request']['messages']), 1)

    def test_http_error_keeps_failed_request_status_and_body(self):
        for code in (400, 500):
            with self.subTest(code=code):
                def fail(request):
                    raise HTTPError(request.full_url, code, 'fixture failure', {}, io.BytesIO(b'{"error":"specific cause"}'))
                invoke, row, snapshots, _ = self.record(fail)
                with self.assertRaises(HTTPError): invoke()
                turn = row['turns'][0]
                self.assertEqual(turn['status'], 'fail')
                self.assertEqual(turn['http_status'], code)
                self.assertEqual(json.loads(turn['error_body']), {'error': 'specific cause'})
                self.assertEqual(turn['stage'], 'question')
                self.assertIn('question', turn['request']['messages'][0]['content'])
                self.assertGreaterEqual(turn['wall_s'], 0)
                self.assertEqual(snapshots[-1], row)

    def test_error_body_has_a_bounded_capture(self):
        def fail(request):
            raise HTTPError(request.full_url, 500, 'failure', {}, io.BytesIO(b'x' * (ERROR_BODY_LIMIT + 10)))
        invoke, row, _, _ = self.record(fail)
        with self.assertRaises(HTTPError): invoke()
        self.assertEqual(len(row['turns'][0]['error_body']), ERROR_BODY_LIMIT)
        self.assertTrue(row['turns'][0]['error_body_truncated'])

    def test_timeout_keeps_request_and_native_evidence(self):
        def fail(_): raise TimeoutError('fixture timeout')
        invoke, row, _, _ = self.record(fail)
        with self.assertRaises(TimeoutError): invoke()
        self.assertIn('fixture timeout', row['turns'][0]['error'])
        self.assertEqual(row['turns'][0]['status'], 'fail')
        self.assertEqual(row['turns'][0]['native'], 'question native evidence\n')

    def test_log_error_does_not_mask_http_error(self):
        def fail(request):
            raise HTTPError(request.full_url, 400, 'failure', {}, io.BytesIO(b'original cause'))
        invoke, row, _, _ = self.record(fail)
        with patch.object(Path, 'read_bytes', side_effect=OSError('unreadable log')):
            with self.assertRaises(HTTPError): invoke()
        self.assertIn('unreadable log', row['turns'][0]['native_log_error'])
        self.assertEqual(row['turns'][0]['error_body'], 'original cause')

    def test_query_replay_must_belong_to_question_and_match_bounds(self):
        with self.assertRaises(ValueError):
            verify_question_query('KVMEM_QUERY source=tool_or_continuation recall=0\n', 12536, 12501, 512, 2048)
        question = ('KVMEM_QUERY query_begin=12511 query_end=12527 prefix=12511\n'
                    'KVMEM_QUERY replay=1 reason=bounded_replay begin=12511 end=12536\n')
        self.assertEqual(verify_question_query(question, 12536, 12501, 512, 2048)['scope'], 'question_turn_only')
        with self.assertRaises(ValueError):
            verify_question_query(question.replace('prefix=12511', 'prefix=12510'), 12536, 12501, 512, 2048)

    def test_current_layer_question_requires_every_real_user_row(self):
        log = ('KVMEM_LAYER_REUSE observed=47054 bound=47040 resume=47008\n'
               'KVMEM_LAYER_REQUEST mode=current_q reuse=47008 query_begin=47060 query_end=47190 '
               'evaluation_begin=47040 prompt_end=47199 probe=0 replay=0\n'
               'KVMEM_REUSE actual_tokens=47008 query_begin=47060 query_end=47190 '
               'requested_query_begin=47060 requested_query_end=47190\n'
               'KVMEM_LAYER_TRANSFER event=query layer=3 visible=4096 pages=128 digest=abc\n'
               'KVMEM_LAYER_Q layer=3 ordinal=0 projection_begin=47040 rows=159 user_rows=130 '
               'source=pre_rope_gpu picks=1 history=4096\n'
               'KVMEM_LAYER_TRANSFER event=query layer=7 visible=4096 pages=128 digest=def\n'
               'KVMEM_LAYER_Q layer=7 ordinal=1 projection_begin=47040 rows=159 user_rows=130 '
               'source=pre_rope_gpu picks=1 history=4096\n'
               'KVMEM_LAYER_ACCEPT layers=2 frontier=47199 projected=318 attended=318 scored=260 probe=0 replay=0\n')
        def verify(text, cached=47008, scorer='mean_k'):
            return verify_layerwise_question(text, 47199, cached, 32, [3, 7], (47060, 47190), scorer)
        self.assertEqual(verify(log)['distinct_maps'], 2)
        qsa = log.replace('pre_rope_gpu', 'qsa_indexer')
        self.assertEqual(verify(qsa, scorer='qsa_indexer')['distinct_maps'], 2)
        with self.assertRaises(ValueError):
            verify(qsa)
        with self.assertRaises(ValueError):
            verify(log.replace('pre_rope_gpu', 'qsa_indexer', 1), scorer='qsa_indexer')
        lines = log.splitlines(keepends=True)
        for invalid in (log.replace('47040', '47054'), log.replace('user_rows=130', 'user_rows=159'),
                        log.replace('bound=47040', 'bound=47054'), log.replace('pages=128', 'pages=127'),
                        ''.join(lines[:3] + [lines[3], lines[5], lines[4]] + lines[6:]),
                        log.replace('4096', '4095'), log.replace('4096', '0'),
                        log.replace('ordinal=1', 'ordinal=0'), log.replace('visible=4096', 'visible=4064', 1),
                        log.replace('picks=1', 'picks=2'), log.replace('layer=7', 'layer=3'),
                        log + 'KVMEM_PROFILE phase=probe\n', log + 'KVMEM_QUERY replay=1\n',
                        log + 'KVMEM_LAYER_PRESSURE stage=output cold=1\n', log + log):
            with self.assertRaises(ValueError):
                verify(invalid)
        with self.assertRaises(ValueError):
            verify(log.replace('47008', '47054'), 47054)

    def test_register_scoring_preserves_missing_positions_and_rejects_extra_lines(self):
        targets = [dict(code=code) for code in ('123456', '234567', '345678')]
        for missing in ('(no entry)', '', 'not found', '3456789'):
            answer = f'123456\n{missing}\n345678'
            self.assertEqual(score_register(answer, targets), dict(ordered=2, present=2, total=3, exact=False))
        permuted = score_register('345678\n234567\n123456', targets)
        self.assertEqual(permuted, dict(ordered=1, present=3, total=3, exact=False))
        answer = '123456\r\n234567\r\n345678\n'
        self.assertTrue(score_register(answer, targets)['exact'])
        self.assertFalse(score_register(answer + 'extra', targets)['exact'])

    def test_smoke_and_incomplete_data_are_rejected(self):
        for value in ({'status': 'pass', 'smoke_only': True}, {'status': 'pass', 'measurement_kind': 'smoke'}, {'status': 'running'}):
            with self.subTest(value=value), self.assertRaises(ValueError): validate_performance_input(value)
        raw = {'status': 'pass', 'started': 123, 'workers': {'candidate': {'sha256': 'test'}}, 'smoke_only': False}
        validate_performance_input(raw)
        self.assertEqual(input_provenance(raw)['workers'], raw['workers'])
        self.assertIsNone(input_provenance({})['smoke_only'])


if __name__ == '__main__': unittest.main()
