"""Exercise ID-free update checks, 24h throttling, privacy invariants, and console HTTP APIs."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from urllib.parse import parse_qs, urlsplit
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('console', ROOT / 'scripts/local-console.py')
console = importlib.util.module_from_spec(spec)
spec.loader.exec_module(console)
from launcher import update_check


def invoke_handler(controller, method, path, headers=None, body=b''):
    handler = object.__new__(console.Handler)
    handler.path = path
    handler.server = SimpleNamespace(
        control=controller,
        server_address=('127.0.0.1', 18199),
        server_port=18199,
        gpus=[],
        hardware=MagicMock(),
    )
    handler.connection = SimpleNamespace(getsockname=lambda: ('127.0.0.1', 18199))
    raw_headers = {'Host': '127.0.0.1:18199'}
    if body:
        raw_headers['Content-Type'] = 'application/json'
        raw_headers['Content-Length'] = str(len(body))
    if headers:
        raw_headers.update(headers)
    handler.headers = raw_headers
    handler.rfile = io.BytesIO(body)
    captured = {}
    handler.reply = lambda code, payload, _ctype=None: captured.update(code=code, payload=payload)
    if method == 'GET':
        handler.do_GET()
    else:
        handler.do_POST()
    return captured


class UpdateCheckTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        if os.name == 'nt':
            self.env = {'LOCALAPPDATA': str(self.temp / 'profile')}
        else:
            self.env = {'XDG_CONFIG_HOME': str(self.temp / 'profile')}

    def make_package(self, version, build_info=None, console_build=None, extra_files=()):
        package = self.temp / f'pkg-{version}-{len(list(self.temp.iterdir()))}'
        package.mkdir(parents=True, exist_ok=True)
        (package / 'VERSION').write_text(version + '\n', encoding='utf-8')
        if build_info is not None:
            (package / 'BUILD-INFO.json').write_text(json.dumps(build_info), encoding='utf-8')
        if console_build is not None:
            (package / 'console-build.json').write_text(json.dumps(console_build), encoding='utf-8')
        for rel in extra_files:
            target = package / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'')
        return package

    def test_version_comparison(self):
        self.assertTrue(update_check.is_newer_version('0.19.0', '0.19.1'))
        self.assertTrue(update_check.is_newer_version('0.19.1', '0.20.0'))
        self.assertTrue(update_check.is_newer_version('0.19.0', '0.19.rad1'))
        self.assertTrue(update_check.is_newer_version('0.19.rad1', '0.19.rad2'))
        self.assertTrue(update_check.is_newer_version('0.20.0-rc1', '0.20.0'))
        self.assertTrue(update_check.is_newer_version('0.20.0-rc1', '0.20.0-rc2'))
        self.assertTrue(update_check.is_newer_version('0.20.0-beta.1', '0.20.0-beta.2'))
        self.assertTrue(update_check.is_newer_version('0.19.ninfer2', '0.20.0'))
        self.assertTrue(update_check.is_newer_version('0.20.0', '0.20.poly1'))
        self.assertTrue(update_check.is_newer_version('0.20.poly1', '0.20.poly2'))
        self.assertTrue(update_check.is_newer_version('0.20.poly2', '0.20.poly10'))

        self.assertFalse(update_check.is_newer_version('0.19.1', '0.19.1'))
        self.assertFalse(update_check.is_newer_version('0.19.1', '0.19.0'))
        self.assertFalse(update_check.is_newer_version('0.20.0', '0.20.0-rc1'))
        self.assertFalse(update_check.is_newer_version('0.19.ninfer2', '0.19.1'))
        self.assertFalse(update_check.is_newer_version('0.19.rad2', '0.19.rad1'))
        self.assertFalse(update_check.is_newer_version('0.20.poly1', '0.20.rad2'))
        self.assertFalse(update_check.is_newer_version('0.20.poly1', '0.20.ninfer3'))

    def test_default_on_and_opt_out_precedence(self):
        package = self.make_package('0.19.1')
        with patch.dict(os.environ, self.env, clear=True):
            status = update_check.UpdateChecker.status(package)
            self.assertTrue(status['supported'])
            self.assertTrue(status['enabled'])
            self.assertTrue(status['preference'])
            self.assertEqual(status['source'], 'default_on')
            self.assertEqual(status['endpoint'], 'https://updates.kvmem.ai/v1/kvmem/latest')
            self.assertEqual(status['endpoint_host'], 'updates.kvmem.ai')
            self.assertEqual(status['current_version'], '0.19.1')
            self.assertIsNotNone(update_check.UpdateChecker.from_environment(package))
        self.assertFalse((self.temp / 'profile').exists())

        cases = (
            ({'DO_NOT_TRACK': '1'}, 'do_not_track'),
            ({'DO_NOT_TRACK': '1', 'KVMEM_UPDATE_CHECK': '1'}, 'do_not_track'),
            ({'KVMEM_NO_UPDATE_CHECK': '1'}, 'env_disabled'),
            ({'KVMEM_NO_UPDATE_CHECK': '1', 'KVMEM_UPDATE_CHECK': '1'}, 'env_disabled'),
            ({'KVMEM_UPDATE_CHECK': '0'}, 'env_disabled'),
            ({'KVMEM_UPDATE_CHECK_URL': 'http://example.com/latest'}, 'invalid_endpoint'),
            ({'KVMEM_UPDATE_CHECK_URL': 'https://user:pass@updates.kvmem.ai/v1/kvmem/latest'}, 'invalid_endpoint'),
            ({'KVMEM_UPDATE_CHECK_URL': 'https://updates.kvmem.ai/v1/kvmem/latest?foo=bar'}, 'invalid_endpoint'),
        )
        for overrides, expected_source in cases:
            with self.subTest(overrides=overrides), patch.dict(os.environ, self.env | overrides, clear=True):
                info = update_check.UpdateChecker.status(package)
                self.assertFalse(info['enabled'])
                self.assertEqual(info['source'], expected_source)
                self.assertIsNone(update_check.UpdateChecker.from_environment(package, require_auto_enabled=True))
        self.assertFalse((self.temp / 'profile').exists())

    def test_preference_and_marker_file_persist_across_releases(self):
        old_pkg = self.make_package('0.19.1')
        new_pkg = self.make_package('0.20.0')
        with patch.dict(os.environ, self.env, clear=True):
            off = update_check.UpdateChecker.set_preference(old_pkg, False)
            self.assertFalse(off['enabled'])
            self.assertFalse(off['preference'])
            self.assertEqual(off['source'], 'preference_off')
            self.assertIsNone(update_check.UpdateChecker.from_environment(new_pkg, require_auto_enabled=True))
            # Manual checks remain allowed when only auto-check is turned off.
            self.assertIsNotNone(update_check.UpdateChecker.from_environment(new_pkg, require_auto_enabled=False))

            # Explicit session override KVMEM_UPDATE_CHECK=1 overrides saved off preference.
            with patch.dict(os.environ, self.env | {'KVMEM_UPDATE_CHECK': '1'}, clear=True):
                forced_on = update_check.UpdateChecker.status(new_pkg)
                self.assertTrue(forced_on['enabled'])
                self.assertEqual(forced_on['source'], 'env_enabled')

            # Power-user opt-out marker file disables auto-check until re-enabled via UI.
            root = update_check._updates_root()
            (root / 'preferences.json').unlink()
            (root / 'no_update_check').write_text('', encoding='utf-8')
            marker_status = update_check.UpdateChecker.status(new_pkg)
            self.assertFalse(marker_status['enabled'])
            self.assertEqual(marker_status['source'], 'opt_out_file')

            on = update_check.UpdateChecker.set_preference(new_pkg, True)
            self.assertTrue(on['enabled'])
            self.assertEqual(on['source'], 'preference_on')
            self.assertFalse((root / 'no_update_check').exists())

    @unittest.skipUnless(os.name == 'nt', 'Windows release channel detection')
    def test_windows_channel_detection(self):
        unified = self.make_package('0.19.1', build_info={'backend': 'multi', 'supported_backends': ['ninfer', 'polystrata']})
        ninfer = self.make_package('0.19.ninfer2', build_info={'backend': 'ninfer'})
        poly = self.make_package('0.19.poly2', build_info={'backend': 'polystrata'})
        poly_amd = self.make_package('0.19.poly2', build_info={'backend': 'polystrata', 'gpu_backend': 'hip', 'target': 'windows-x64-amd-rx9000-polystrata'})
        poly_amd_dll = self.make_package('0.19.poly2', extra_files=('workers/polystrata/rocm/bin/amdhip64_7.dll', 'workers/polystrata/strata-poly.exe'))
        llama = self.make_package('0.19.llamacpp2', build_info={'backend': 'llamacpp'})
        rad = self.make_package('0.19.rad1', build_info={'target': 'windows-x64-amd-gfx1201', 'supported_backends': ['radiance']})
        rad_dll = self.make_package('0.19.rad1', extra_files=('bin/amdhip64_7.dll', 'bin/radiance-kvmem-server.exe'))
        src = self.make_package('0.19.0')

        self.assertEqual(update_check.detect_channel(unified), 'windows-x64-nvidia-unified')
        self.assertEqual(update_check.detect_channel(ninfer), 'windows-x64-nvidia-ninfer')
        self.assertEqual(update_check.detect_channel(poly), 'windows-x64-nvidia-polystrata')
        self.assertEqual(update_check.detect_channel(poly_amd), 'windows-x64-amd-polystrata')
        self.assertEqual(update_check.detect_channel(poly_amd_dll), 'windows-x64-amd-polystrata')
        self.assertEqual(update_check.detect_channel(llama), 'windows-x64-nvidia-llamacpp')
        self.assertEqual(update_check.detect_channel(rad), 'windows-x64-amd-radiance')
        self.assertEqual(update_check.detect_channel(rad_dll), 'windows-x64-amd-radiance')
        self.assertEqual(update_check.detect_channel(src), 'windows-x64-source')

    def test_24h_throttle_id_free_request_and_manual_bypass(self):
        pkg_a = self.make_package('0.19.0', build_info={'backend': 'multi', 'supported_backends': ['ninfer', 'polystrata']})
        pkg_b = self.make_package('0.19.0', build_info={'backend': 'multi', 'supported_backends': ['ninfer', 'polystrata']})
        with patch.dict(os.environ, self.env, clear=True):
            checker_a = update_check.UpdateChecker.from_environment(pkg_a)
            checker_b = update_check.UpdateChecker.from_environment(pkg_b)

        payload_bytes = json.dumps({
            'schema_version': 1,
            'latest_version': '0.19.1',
            'release_url': 'https://github.com/kvmem/kvmem/releases/tag/v0.19.1',
            'published_at': '2026-10-31T00:00:00Z',
            'notes_zh': '稳定版更新',
            'notes_en': 'Stable release',
        }).encode('utf-8')

        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self, _limit=-1): return payload_bytes

        t0 = datetime(2026, 11, 29, 10, 0, 0, tzinfo=timezone.utc)
        t_within = t0 + timedelta(hours=23, minutes=59)
        t_after = t0 + timedelta(hours=24, seconds=1)
        t_clock_back = t_after - timedelta(hours=2)

        with patch.dict(os.environ, self.env, clear=True), \
                patch.object(update_check, '_utc_now', side_effect=(t0, t_within, t_within, t_after, t_clock_back)), \
                patch.object(update_check.urllib.request, 'urlopen', return_value=FakeResponse()) as send:
            res1 = checker_a.check(mode='auto')
            checker_b.check(mode='auto')      # Throttled within 24h across folders
            checker_b.check(mode='manual')    # Manual check bypasses 24h auto throttle
            checker_b.check(mode='auto')      # Allowed after 24h
            checker_b.check(mode='auto')      # Clock jumped backwards -> allowed safely

        self.assertEqual(send.call_count, 4)
        self.assertTrue(res1['update_available'])
        self.assertEqual(res1['latest_version'], '0.19.1')
        self.assertEqual(res1['notes_zh'], '稳定版更新')
        self.assertEqual(res1['notes_en'], 'Stable release')

        for call in send.call_args_list:
            req, = call.args
            self.assertEqual(req.get_method(), 'GET')
            self.assertEqual(call.kwargs, {'timeout': 2.0})
            parsed = urlsplit(req.full_url)
            self.assertEqual(f'{parsed.scheme}://{parsed.netloc}{parsed.path}', 'https://updates.kvmem.ai/v1/kvmem/latest')
            qs = parse_qs(parsed.query)
            self.assertEqual(
                set(qs.keys()),
                {'v', 'channel', 'platform', 'mode', 'first_install', 'first_version'},
            )
            self.assertNotIn('install_id', qs)
            self.assertNotIn('uuid', qs)

        sent_flags = [
            (parse_qs(urlsplit(call.args[0].full_url).query)['first_install'],
             parse_qs(urlsplit(call.args[0].full_url).query)['first_version'])
            for call in send.call_args_list
        ]
        self.assertEqual(sent_flags[0], (['1'], ['1']))
        for flags in sent_flags[1:]:
            self.assertEqual(flags, (['0'], ['0']))

        # Verify SQLite state stores NO device or install identifier.
        with closing(sqlite3.connect(checker_a.state_path)) as db:
            columns = [row[1] for row in db.execute('PRAGMA table_info(update_check_state)').fetchall()]
            seen_cols = [row[1] for row in db.execute('PRAGMA table_info(update_check_seen_versions)').fetchall()]
            seen_rows = [row[0] for row in db.execute('SELECT version FROM update_check_seen_versions').fetchall()]
        self.assertEqual(columns, ['id', 'last_auto_attempt_at'])
        self.assertEqual(seen_cols, ['version'])
        self.assertEqual(seen_rows, ['0.19.0'])
        self.assertTrue(checker_a.last_check_path.is_file())
        saved = json.loads(checker_a.last_check_path.read_text(encoding='utf-8'))
        self.assertEqual(saved['request']['params']['v'], '0.19.0')

    def test_concurrent_auto_checks_only_send_once_and_reject_untrusted_release_urls(self):
        pkg = self.make_package('0.19.0')
        with patch.dict(os.environ, self.env, clear=True):
            checker = update_check.UpdateChecker.from_environment(pkg)

        evil_bytes = json.dumps({
            'schema_version': 1,
            'latest_version': '9.9.9',
            'release_url': 'https://evil.example/download.exe',
        }).encode('utf-8')

        class EvilResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self, _limit=-1): return evil_bytes

        with patch.dict(os.environ, self.env, clear=True), \
                patch.object(update_check.urllib.request, 'urlopen', return_value=EvilResponse()) as send:
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(lambda _: checker.check(mode='auto'), range(8)))
        send.assert_called_once()
        # Untrusted release URL must be rejected cleanly.
        with patch.dict(os.environ, self.env, clear=True):
            final_status = update_check.UpdateChecker.status(pkg)
        self.assertFalse(final_status['update_available'])
        self.assertEqual(final_status['last_error'], 'invalid_response')
        self.assertIsNone(update_check.validate_release_url('https://github.com/kvmem/kvmem/releases/../../other/repo'))
        self.assertIsNone(update_check.validate_release_url('https://github.com/kvmem/kvmem/releases-evil'))
        self.assertEqual(
            update_check.validate_release_url('https://github.com/kvmem/kvmem/releases/tag/v0.19.1'),
            'https://github.com/kvmem/kvmem/releases/tag/v0.19.1',
        )

    def test_console_http_endpoints_and_live_loopback_update_server(self):
        seen_queries = []

        class MockUpdateServer(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                parsed = urlsplit(self.path)
                seen_queries.append(parse_qs(parsed.query))
                body = json.dumps({
                    'schema_version': 1,
                    'latest_version': '9.9.0',
                    'release_url': 'https://github.com/kvmem/kvmem/releases/tag/v9.9.0',
                    'published_at': '2026-11-29T00:00:00Z',
                    'notes_zh': '测试新版本',
                    'notes_en': 'Test new release',
                }).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(('127.0.0.1', 0), MockUpdateServer)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        endpoint = f'http://127.0.0.1:{server.server_port}/v1/kvmem/latest'
        with patch.dict(os.environ, self.env | {'USERNAME': 'tester', 'KVMEM_UPDATE_CHECK_URL': endpoint}, clear=True):
            controller = console.Controller(ROOT, self.temp / 'state', 18199)
            self.addCleanup(controller._release)
            try:
                info_res = invoke_handler(controller, 'GET', '/api/launcher/info')
                self.assertEqual(info_res['code'], 200)
                info = info_res['payload']
                self.assertNotIn('startup_analytics', info)
                self.assertTrue(info['update_check']['enabled'])
                self.assertEqual(info['update_check']['source'], 'default_on')

                # Rejects missing CSRF console token on mutating endpoints.
                self.assertEqual(
                    invoke_handler(controller, 'POST', '/api/launcher/update-check',
                                   body=json.dumps({'enabled': False}).encode())['code'],
                    403,
                )
                self.assertEqual(
                    invoke_handler(controller, 'POST', '/api/launcher/update-check/run',
                                   body=b'{}')['code'],
                    403,
                )

                # Rejects non-boolean enabled payload.
                self.assertEqual(
                    invoke_handler(controller, 'POST', '/api/launcher/update-check',
                                   headers={'X-KVMem-Token': info['token']},
                                   body=json.dumps({'enabled': 'no'}).encode())['code'],
                    400,
                )

                # Manual check hits the live loopback server and updates cached status.
                run_res = invoke_handler(
                    controller, 'POST', '/api/launcher/update-check/run',
                    headers={'X-KVMem-Token': info['token']},
                    body=b'{}',
                )
                self.assertEqual(run_res['code'], 200)
                updated = run_res['payload']
                self.assertTrue(updated['update_available'])
                self.assertEqual(updated['latest_version'], '9.9.0')
                self.assertEqual(updated['last_check_mode'], 'manual')
                self.assertTrue(updated['last_check_ok'])
                self.assertEqual(len(seen_queries), 1)
                self.assertEqual(seen_queries[0]['mode'], ['manual'])
                self.assertNotIn('install_id', seen_queries[0])

                # GET /api/launcher/update-check returns the cached update state.
                get_res = invoke_handler(controller, 'GET', '/api/launcher/update-check')
                self.assertEqual(get_res['code'], 200)
                self.assertEqual(get_res['payload']['latest_version'], '9.9.0')

                # Disabling auto-check persists and stops start_auto_update_check().
                off_res = invoke_handler(
                    controller, 'POST', '/api/launcher/update-check',
                    headers={'X-KVMem-Token': info['token']},
                    body=json.dumps({'enabled': False}).encode(),
                )
                self.assertEqual(off_res['code'], 200)
                self.assertFalse(off_res['payload']['enabled'])
                self.assertFalse(controller.start_auto_update_check())

                # Re-enabling starts the periodic scheduler; repeated start_auto_update_check() is idempotent.
                invoke_handler(
                    controller, 'POST', '/api/launcher/update-check',
                    headers={'X-KVMem-Token': info['token']},
                    body=json.dumps({'enabled': True}).encode(),
                )
                self.assertTrue(controller.start_auto_update_check())
                deadline = time.monotonic() + 5
                while len(seen_queries) < 2 and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertEqual(len(seen_queries), 2)
                self.assertEqual(seen_queries[1]['mode'], ['auto'])
            finally:
                self.assertTrue(controller.stop_auto_update_check())


    def test_first_install_and_first_version_flags_across_upgrades_and_offline_retry(self):
        pkg_v1 = self.make_package('0.19.poly2', build_info={'backend': 'polystrata'})
        pkg_v2 = self.make_package('0.20.0', build_info={'backend': 'polystrata'})

        ok_payload = json.dumps({
            'schema_version': 1,
            'latest_version': '0.21.0',
            'release_url': 'https://github.com/kvmem/kvmem/releases/tag/v0.21.0',
        }).encode('utf-8')

        class OkResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self, _limit=-1): return ok_payload

        calls = []

        def fake_urlopen(req, timeout=2.0):
            calls.append(parse_qs(urlsplit(req.full_url).query))
            if len(calls) == 1:
                raise OSError('offline on first auto attempt')
            return OkResponse()

        with patch.dict(os.environ, self.env, clear=True), \
                patch.object(update_check.urllib.request, 'urlopen', side_effect=fake_urlopen):
            c1 = update_check.UpdateChecker.from_environment(pkg_v1)
            # 1. Offline first attempt -> does NOT consume first_install/first_version.
            c1.check(mode='auto')
            # 2. Manual retry once back online -> still reports first_install=1, first_version=1.
            c1.check(mode='manual')
            # 3. Repeat manual check on same version -> reports 0, 0.
            c1.check(mode='manual')
            # 4. Upgrade to newer version in a separate directory -> reports 0, 1.
            c2 = update_check.UpdateChecker.from_environment(pkg_v2)
            c2.check(mode='manual')
            # 5. Repeat check on newer version -> reports 0, 0.
            c2.check(mode='manual')

        self.assertEqual([(c['first_install'][0], c['first_version'][0], c['v'][0]) for c in calls], [
            ('1', '1', '0.19.poly2'),
            ('1', '1', '0.19.poly2'),
            ('0', '0', '0.19.poly2'),
            ('0', '1', '0.20.0'),
            ('0', '0', '0.20.0'),
        ])

        # Legacy upgrade path: pre-existing last_check.json (ok=True) without update_check_seen_versions table.
        legacy_env = {'LOCALAPPDATA' if os.name == 'nt' else 'XDG_CONFIG_HOME': str(self.temp / 'legacy-profile')}
        legacy_pkg = self.make_package('0.19.poly2', build_info={'backend': 'polystrata'})
        legacy_calls = []

        def fake_legacy_urlopen(req, timeout=2.0):
            legacy_calls.append(parse_qs(urlsplit(req.full_url).query))
            if len(legacy_calls) == 1:
                raise OSError('transient offline before first v2 ok')
            return OkResponse()

        with patch.dict(os.environ, legacy_env, clear=True), \
                patch.object(update_check.urllib.request, 'urlopen', side_effect=fake_legacy_urlopen):
            legacy_root = update_check._updates_root()
            update_check._atomic_write_json(legacy_root / 'last_check.json', {
                'schema_version': 1,
                'checked_at': '2026-11-30T00:00:00Z',
                'mode': 'auto',
                'ok': True,
                'error': None,
                'request': {'method': 'GET', 'url': 'https://updates.kvmem.ai/v1/kvmem/latest?v=0.19.1'},
                'result': {
                    'latest_version': '0.19.1',
                    'update_available': False,
                    'release_url': 'https://github.com/kvmem/kvmem/releases',
                },
            })
            cl = update_check.UpdateChecker.from_environment(legacy_pkg)
            cl.check(mode='auto')
            cl.check(mode='manual')
            cl.check(mode='manual')

        self.assertEqual([(c['first_install'][0], c['first_version'][0]) for c in legacy_calls], [
            ('0', '1'),
            ('0', '1'),
            ('0', '0'),
        ])

    def test_last_check_cache_is_isolated_by_channel(self):
        poly_pkg = self.make_package('0.20.poly1', build_info={'backend': 'polystrata'})
        ninfer_pkg = self.make_package('0.19.ninfer1', build_info={'backend': 'ninfer'})

        with patch.dict(os.environ, self.env, clear=True), \
                patch.object(update_check, 'current_platform', return_value='windows'):
            root = update_check._updates_root()
            update_check._atomic_write_json(root / 'last_check.json', {
                'schema_version': 1,
                'checked_at': '2026-12-05T10:00:00Z',
                'mode': 'manual',
                'ok': True,
                'error': None,
                'request': {
                    'method': 'GET',
                    'url': 'https://updates.kvmem.ai/v1/kvmem/latest?v=0.20.poly1&channel=windows-x64-nvidia-polystrata',
                    'params': {'v': '0.20.poly1', 'channel': 'windows-x64-nvidia-polystrata'},
                },
                'result': {
                    'latest_version': '0.20.poly2',
                    'update_available': True,
                    'release_url': 'https://github.com/kvmem/kvmem/releases/tag/v0.20.poly2',
                },
            })

            poly_status = update_check.UpdateChecker.status(poly_pkg)
            self.assertEqual(poly_status['channel'], 'windows-x64-nvidia-polystrata')
            self.assertTrue(poly_status['update_available'])
            self.assertEqual(poly_status['latest_version'], '0.20.poly2')

            # Different backend channel on an older minor line must not inherit PolyStrata's cached result.
            ninfer_status = update_check.UpdateChecker.status(ninfer_pkg)
            self.assertEqual(ninfer_status['channel'], 'windows-x64-nvidia-ninfer')
            self.assertFalse(ninfer_status['update_available'])
            self.assertIsNone(ninfer_status['latest_version'])

    def _make_ok_response(self, latest_version='9.9.0'):
        payload = json.dumps({
            'schema_version': 1,
            'latest_version': latest_version,
            'release_url': f'https://github.com/kvmem/kvmem/releases/tag/v{latest_version}',
            'published_at': '2026-12-08T00:00:00Z',
            'notes_zh': '测试新版',
            'notes_en': 'Test release',
        }).encode('utf-8')

        class OkResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self, _limit=-1): return payload

        return OkResponse()

    def _wait_for(self, predicate, timeout=3.0, message='condition timed out'):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail(message)
            time.sleep(0.01)

    def test_periodic_auto_check_triggers_again_after_24h_and_throttles_within_24h(self):
        t0 = datetime(2026, 12, 8, 10, 0, 0, tzinfo=timezone.utc)
        now_box = [t0]
        sent = []
        tick_cond = threading.Condition()
        ticks = [0]

        def fake_urlopen(req, timeout=2.0):
            sent.append(parse_qs(urlsplit(req.full_url).query))
            return self._make_ok_response()

        with patch.dict(os.environ, self.env | {'USERNAME': 'tester'}, clear=True), \
                patch.object(update_check, '_utc_now', side_effect=lambda: now_box[0]), \
                patch.object(update_check.urllib.request, 'urlopen', side_effect=fake_urlopen):
            controller = console.Controller(ROOT, self.temp / 'state-periodic', 18199)
            self.addCleanup(controller._release)
            original_once = controller._run_auto_update_check_once

            def tracked_once():
                try:
                    return original_once()
                finally:
                    with tick_cond:
                        ticks[0] += 1
                        tick_cond.notify_all()

            controller._run_auto_update_check_once = tracked_once
            try:
                self.assertTrue(controller.start_auto_update_check(interval=0.02))
                self._wait_for(lambda: len(sent) == 1 and ticks[0] >= 1, message='initial auto check did not run')
                self.assertEqual(sent[0]['mode'], ['auto'])
                self.assertEqual(sent[0]['first_install'], ['1'])
                self.assertEqual(sent[0]['first_version'], ['1'])
                self.assertEqual(
                    set(sent[0].keys()),
                    {'v', 'channel', 'platform', 'mode', 'first_install', 'first_version'},
                )

                # Wakeups within 24h must remain throttled by SQLite and send no extra requests.
                now_box[0] = t0 + timedelta(hours=23, minutes=59)
                with tick_cond:
                    target = ticks[0] + 3
                    self.assertTrue(tick_cond.wait_for(lambda: ticks[0] >= target, timeout=3.0))
                self.assertEqual(len(sent), 1)

                # Once 24h have elapsed, the resident scheduler triggers the 2nd mode=auto check.
                now_box[0] = t0 + timedelta(hours=24, seconds=1)
                self._wait_for(lambda: len(sent) == 2, message='second auto check after 24h did not run')
                self.assertEqual(sent[1]['mode'], ['auto'])
                self.assertEqual(sent[1]['first_install'], ['0'])
                self.assertEqual(sent[1]['first_version'], ['0'])
                self.assertEqual(
                    set(sent[1].keys()),
                    {'v', 'channel', 'platform', 'mode', 'first_install', 'first_version'},
                )
            finally:
                self.assertTrue(controller.stop_auto_update_check())

    def test_start_auto_update_check_is_singleton_even_under_concurrency(self):
        spawned = []
        real_spawn = update_check.spawn_background_check

        def tracked_spawn(target):
            thread = real_spawn(target)
            spawned.append(thread)
            return thread

        with patch.dict(os.environ, self.env | {'USERNAME': 'tester'}, clear=True), \
                patch.object(update_check.urllib.request, 'urlopen', return_value=self._make_ok_response()), \
                patch.object(update_check, 'spawn_background_check', side_effect=tracked_spawn):
            controller = console.Controller(ROOT, self.temp / 'state-singleton', 18199)
            self.addCleanup(controller._release)
            try:
                for bad in (0, -1, float('nan'), float('inf'), True, '60'):
                    with self.subTest(bad=bad), self.assertRaises(ValueError):
                        controller.start_auto_update_check(interval=bad)

                with ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(pool.map(lambda _: controller.start_auto_update_check(interval=0.05), range(8)))
                self.assertTrue(all(results))
                self.assertTrue(controller.start_auto_update_check(interval=0.05))
                self.assertEqual(len(spawned), 1)
                self.assertIs(controller._update_thread, spawned[0])
                self.assertTrue(spawned[0].daemon)
                self.assertTrue(spawned[0].is_alive())
            finally:
                self.assertTrue(controller.stop_auto_update_check())

    def test_dynamic_disable_prevents_subsequent_periodic_network_requests(self):
        t0 = datetime(2026, 12, 8, 10, 0, 0, tzinfo=timezone.utc)
        now_box = [t0]
        sent = []
        tick_cond = threading.Condition()
        ticks = [0]

        def fake_urlopen(req, timeout=2.0):
            sent.append(parse_qs(urlsplit(req.full_url).query))
            return self._make_ok_response()

        with patch.dict(os.environ, self.env | {'USERNAME': 'tester'}, clear=True), \
                patch.object(update_check, '_utc_now', side_effect=lambda: now_box[0]), \
                patch.object(update_check.urllib.request, 'urlopen', side_effect=fake_urlopen):
            controller = console.Controller(ROOT, self.temp / 'state-disable', 18199)
            self.addCleanup(controller._release)
            original_once = controller._run_auto_update_check_once

            def tracked_once():
                try:
                    return original_once()
                finally:
                    with tick_cond:
                        ticks[0] += 1
                        tick_cond.notify_all()

            controller._run_auto_update_check_once = tracked_once
            try:
                self.assertTrue(controller.start_auto_update_check(interval=0.02))
                self._wait_for(lambda: len(sent) == 1, message='initial auto check did not run')

                def wait_ticks(count=3):
                    with tick_cond:
                        target = ticks[0] + count
                        self.assertTrue(tick_cond.wait_for(lambda: ticks[0] >= target, timeout=3.0))

                # 1. Dynamic env opt-outs while resident (overlap next opt-out before clearing previous to avoid races).
                os.environ['DO_NOT_TRACK'] = '1'
                now_box[0] = t0 + timedelta(hours=25)
                wait_ticks(3)
                self.assertEqual(len(sent), 1, 'DO_NOT_TRACK=1 should block network checks')

                os.environ['KVMEM_NO_UPDATE_CHECK'] = '1'
                os.environ.pop('DO_NOT_TRACK', None)
                now_box[0] = t0 + timedelta(hours=50)
                wait_ticks(3)
                self.assertEqual(len(sent), 1, 'KVMEM_NO_UPDATE_CHECK=1 should block network checks')

                os.environ['KVMEM_UPDATE_CHECK'] = '0'
                os.environ.pop('KVMEM_NO_UPDATE_CHECK', None)
                now_box[0] = t0 + timedelta(hours=75)
                wait_ticks(3)
                self.assertEqual(len(sent), 1, 'KVMEM_UPDATE_CHECK=0 should block network checks')

                # 2. Marker file opt-out created while resident.
                marker = update_check._updates_root() / 'no_update_check'
                marker.write_text('', encoding='utf-8')
                os.environ.pop('KVMEM_UPDATE_CHECK', None)
                now_box[0] = t0 + timedelta(hours=100)
                wait_ticks(3)
                self.assertEqual(len(sent), 1, 'no_update_check marker should block network checks')

                # 3. Disabling via UI preference stops scheduler and sends no further requests.
                off = controller.set_update_check({'enabled': False})
                marker.unlink()
                self.assertFalse(off['enabled'])
                self.assertIsNone(controller._update_thread)
                now_box[0] = t0 + timedelta(hours=125)
                time.sleep(0.08)
                self.assertEqual(len(sent), 1)
            finally:
                self.assertTrue(controller.stop_auto_update_check())

    def test_enabling_auto_check_at_runtime_starts_periodic_scheduler(self):
        t0 = datetime(2026, 12, 8, 10, 0, 0, tzinfo=timezone.utc)
        now_box = [t0]
        sent = []

        def fake_urlopen(req, timeout=2.0):
            sent.append(parse_qs(urlsplit(req.full_url).query))
            return self._make_ok_response()

        with patch.dict(os.environ, self.env | {'USERNAME': 'tester'}, clear=True), \
                patch.object(update_check, '_utc_now', side_effect=lambda: now_box[0]), \
                patch.object(update_check.urllib.request, 'urlopen', side_effect=fake_urlopen):
            update_check.UpdateChecker.set_preference(ROOT, False)
            controller = console.Controller(ROOT, self.temp / 'state-enable', 18199)
            self.addCleanup(controller._release)
            controller._update_check_interval = 0.02
            try:
                # Initially disabled: no thread started and no requests sent.
                self.assertFalse(controller.start_auto_update_check())
                self.assertIsNone(controller._update_thread)
                self.assertEqual(len(sent), 0)

                # Enabling via API starts the periodic scheduler automatically.
                on = controller.set_update_check({'enabled': True})
                self.assertTrue(on['enabled'])
                self.assertIsNotNone(controller._update_thread)
                self.assertTrue(controller._update_thread.is_alive())
                self._wait_for(lambda: len(sent) == 1, message='check after runtime enable did not run')
                self.assertEqual(sent[0]['mode'], ['auto'])

                # After >24h, scheduler fires the 2nd automatic check.
                now_box[0] = t0 + timedelta(hours=24, seconds=1)
                self._wait_for(lambda: len(sent) == 2, message='2nd check after runtime enable did not run')
                self.assertEqual(sent[1]['mode'], ['auto'])
            finally:
                self.assertTrue(controller.stop_auto_update_check())

        # Env opt-out still prevents set_update_check({'enabled': True}) from starting a scheduler.
        with patch.dict(os.environ, self.env | {'USERNAME': 'tester', 'KVMEM_NO_UPDATE_CHECK': '1'}, clear=True), \
                patch.object(update_check.urllib.request, 'urlopen', side_effect=fake_urlopen):
            controller = console.Controller(ROOT, self.temp / 'state-env-locked', 18199)
            self.addCleanup(controller._release)
            try:
                res = controller.set_update_check({'enabled': True})
                self.assertTrue(res['preference'])
                self.assertFalse(res['enabled'])
                self.assertIsNone(controller._update_thread)
            finally:
                self.assertTrue(controller.stop_auto_update_check())

    def test_stop_auto_update_check_close_and_loop_resilience(self):
        first_done = threading.Event()
        calls = []

        def fake_urlopen(req, timeout=2.0):
            calls.append(req.full_url)
            first_done.set()
            return self._make_ok_response()

        # 1. stop_auto_update_check() and close() promptly interrupt a 3600s wait; stop() keeps console scheduler alive.
        with patch.dict(os.environ, self.env | {'USERNAME': 'tester'}, clear=True), \
                patch.object(update_check.urllib.request, 'urlopen', side_effect=fake_urlopen):
            controller = console.Controller(ROOT, self.temp / 'state-stop', 18199)
            self.addCleanup(controller._release)
            try:
                self.assertEqual(controller._update_check_interval, 3600.0)
                self.assertTrue(controller.start_auto_update_check())
                self.assertTrue(first_done.wait(timeout=3.0))
                thread = controller._update_thread
                self.assertIsNotNone(thread)

                # Stopping only the inference service must leave the console update scheduler running.
                controller.stop()
                self.assertIs(controller._update_thread, thread)
                self.assertTrue(thread.is_alive())

                t_stop = time.monotonic()
                self.assertTrue(controller.stop_auto_update_check())
                self.assertLess(time.monotonic() - t_stop, 1.0)
                self.assertFalse(thread.is_alive())
                self.assertIsNone(controller._update_thread)
                self.assertTrue(controller._update_stop_event.is_set())

                # Controller.close() also gracefully stops the background scheduler.
                self.assertTrue(controller.start_auto_update_check())
                thread2 = controller._update_thread
                self.assertIsNotNone(thread2)
                t_close = time.monotonic()
                controller.close()
                self.assertLess(time.monotonic() - t_close, 1.0)
                self.assertFalse(thread2.is_alive())
                self.assertIsNone(controller._update_thread)
            finally:
                controller.stop_auto_update_check()

        # 2. Unexpected check errors and manual-check lock contention do not crash the scheduler loop.
        t0 = datetime(2026, 12, 8, 10, 0, 0, tzinfo=timezone.utc)
        now_box = [t0]
        check_attempts = [0]
        tick_cond = threading.Condition()
        ticks = [0]
        original_check = update_check.UpdateChecker.check

        def flaky_check(checker_self, mode='auto'):
            check_attempts[0] += 1
            if check_attempts[0] == 1:
                raise RuntimeError('simulated unexpected failure')
            return original_check(checker_self, mode=mode)

        resilient_env = {
            ('LOCALAPPDATA' if os.name == 'nt' else 'XDG_CONFIG_HOME'): str(self.temp / 'profile-resilient'),
            'USERNAME': 'tester',
        }
        with patch.dict(os.environ, resilient_env, clear=True), \
                patch.object(update_check, '_utc_now', side_effect=lambda: now_box[0]), \
                patch.object(update_check.UpdateChecker, 'check', autospec=True, side_effect=flaky_check), \
                patch.object(update_check.urllib.request, 'urlopen', return_value=self._make_ok_response()) as send:
            controller = console.Controller(ROOT, self.temp / 'state-resilient', 18199)
            self.addCleanup(controller._release)
            original_once = controller._run_auto_update_check_once

            failed_once = threading.Event()
            failed_cleanup_ok = [False]

            def tracked_once():
                before = check_attempts[0]
                try:
                    return original_once()
                finally:
                    if before == 0 and check_attempts[0] == 1:
                        failed_cleanup_ok[0] = (
                            not controller._update_checking
                            and not controller._update_check_lock.locked()
                        )
                        failed_once.set()
                    with tick_cond:
                        ticks[0] += 1
                        tick_cond.notify_all()

            controller._run_auto_update_check_once = tracked_once
            try:
                # Hold lock first to simulate concurrent manual check; loop must skip without exiting.
                controller._update_check_lock.acquire()
                try:
                    self.assertTrue(controller.start_auto_update_check(interval=0.02))
                    with tick_cond:
                        self.assertTrue(tick_cond.wait_for(lambda: ticks[0] >= 2, timeout=3.0))
                    self.assertEqual(check_attempts[0], 0)
                    self.assertTrue(controller._update_thread.is_alive())
                finally:
                    controller._update_check_lock.release()

                # Next tick hits simulated RuntimeError; cleanup must reset flag/lock and loop must survive.
                self.assertTrue(failed_once.wait(timeout=3.0))
                self.assertTrue(failed_cleanup_ok[0])
                self._wait_for(
                    lambda: send.call_count == 1 and not controller._update_checking,
                    message='scheduler did not recover after exception',
                )
                self.assertGreaterEqual(check_attempts[0], 2)
                self.assertTrue(controller._update_thread.is_alive())
            finally:
                self.assertTrue(controller.stop_auto_update_check())
                self.assertFalse(controller._update_checking)
                self.assertFalse(controller._update_check_lock.locked())

    def test_reenable_after_marker_file_checks_immediately_and_concurrent_toggles_stay_consistent(self):
        # 1. Re-enabling via UI after a no_update_check marker file wakes a 3600s sleeping scheduler immediately.
        t0 = datetime(2026, 12, 8, 10, 0, 0, tzinfo=timezone.utc)
        now_box = [t0]
        sent = []

        def fake_urlopen(req, timeout=2.0):
            sent.append(parse_qs(urlsplit(req.full_url).query))
            return self._make_ok_response()

        with patch.dict(os.environ, self.env | {'USERNAME': 'tester'}, clear=True), \
                patch.object(update_check, '_utc_now', side_effect=lambda: now_box[0]), \
                patch.object(update_check.urllib.request, 'urlopen', side_effect=fake_urlopen):
            controller = console.Controller(ROOT, self.temp / 'state-marker-wake', 18199)
            self.addCleanup(controller._release)
            try:
                self.assertTrue(controller.start_auto_update_check())  # default 3600s
                self._wait_for(lambda: len(sent) == 1, message='initial check did not run')
                old_thread = controller._update_thread
                self.assertIsNotNone(old_thread)

                # User creates no_update_check while console stays open >24h, then re-enables via UI.
                marker = update_check._updates_root() / 'no_update_check'
                marker.write_text('', encoding='utf-8')
                now_box[0] = t0 + timedelta(hours=25)

                t_enable = time.monotonic()
                res = controller.set_update_check({'enabled': True})
                self.assertTrue(res['enabled'])
                self.assertFalse(marker.exists())
                self._wait_for(lambda: len(sent) == 2, timeout=2.0, message='re-enable did not check immediately')
                self.assertLess(time.monotonic() - t_enable, 2.0)
                self.assertFalse(old_thread.is_alive())
                self.assertIsNotNone(controller._update_thread)
                self.assertIsNot(controller._update_thread, old_thread)
            finally:
                self.assertTrue(controller.stop_auto_update_check())

        # 2. Concurrent opposing set_update_check() calls never leave disk preference and scheduler out of sync.
        toggle_env = {
            ('LOCALAPPDATA' if os.name == 'nt' else 'XDG_CONFIG_HOME'): str(self.temp / 'profile-toggle-race'),
            'USERNAME': 'tester',
        }
        with patch.dict(os.environ, toggle_env, clear=True), \
                patch.object(update_check.urllib.request, 'urlopen', return_value=self._make_ok_response()):
            controller = console.Controller(ROOT, self.temp / 'state-toggle-race', 18199)
            self.addCleanup(controller._release)
            try:
                for _ in range(10):
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        list(pool.map(
                            lambda flag: controller.set_update_check({'enabled': flag}),
                            [True, False, True, False],
                        ))
                    final_enabled = controller.update_check_status()['enabled']
                    thread = controller._update_thread
                    running = thread is not None and thread.is_alive()
                    self.assertEqual(final_enabled, running)
            finally:
                self.assertTrue(controller.stop_auto_update_check())


if __name__ == '__main__':
    unittest.main()
