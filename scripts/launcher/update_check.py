"""Default-on, ID-free update check for the KVMem local console.

Privacy invariants:
- No persistent install ID, device ID, hardware metadata, model path, or prompt data.
- Sends only version, channel, platform, mode, first-run flags and a bounded activity gap.
- After a successful check, skip automatic checks for the rest of the UTC+8 day.
- Never downloads or executes updates automatically; displays a release link only.
"""

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from threading import Thread
import urllib.error
from urllib.parse import urlencode, urlsplit
import urllib.request


DEFAULT_ENDPOINT = 'https://updates.kvmem.ai/v1/kvmem/latest'
SCHEMA_VERSION = 1
ACTIVITY_TIMEZONE = timezone(timedelta(hours=8))
AUTO_RETRY_COOLDOWN = timedelta(hours=1)
REQUEST_TIMEOUT_SECONDS = 2.0
MAX_RESPONSE_BYTES = 16384
MAX_NOTE_CHARS = 280

VERSION_PATTERN = re.compile(r'^[0-9][A-Za-z0-9.+_-]{0,63}$')
LOOPBACK_HOSTS = frozenset({'127.0.0.1', 'localhost', '::1'})
ALLOWED_RELEASE_HOSTS = frozenset({'github.com', 'kvmem.ai', 'www.kvmem.ai', 'updates.kvmem.ai'})
ALLOWED_PLATFORMS = frozenset({'windows', 'linux', 'darwin'})
ALLOWED_MODES = frozenset({'auto', 'manual'})
ALLOWED_CHANNELS = frozenset({
    'windows-x64-nvidia-unified',
    'windows-x64-nvidia-ninfer',
    'windows-x64-nvidia-polystrata',
    'windows-x64-nvidia-llamacpp',
    'windows-x64-amd-unified',
    'windows-x64-amd-radiance',
    'windows-x64-amd-polystrata',
    'windows-x64-amd-llamacpp',
    'windows-x64-source',
    'linux-x64-source',
    'darwin-source',
    'other',
})


def current_platform():
    if os.name == 'nt':
        return 'windows'
    if sys.platform == 'darwin':
        return 'darwin'
    return 'linux'


def validate_endpoint(url):
    text = (url or '').strip()
    if not text or len(text) > 512 or any(ch.isspace() for ch in text):
        return None
    parsed = urlsplit(text)
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        return None
    host = (parsed.hostname or '').lower()
    if not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is not None and not 1 <= port <= 65535:
        return None
    if parsed.scheme == 'https':
        return text
    if parsed.scheme == 'http' and host in LOOPBACK_HOSTS:
        return text
    return None


def validate_release_url(url):
    if not isinstance(url, str):
        return None
    text = url.strip()
    if not text or len(text) > 512 or any(ch.isspace() for ch in text):
        return None
    parsed = urlsplit(text)
    if parsed.scheme != 'https' or parsed.username or parsed.password:
        return None
    host = (parsed.hostname or '').lower()
    if host not in ALLOWED_RELEASE_HOSTS:
        return None
    segments = parsed.path.split('/')
    if '..' in segments or '\\' in parsed.path:
        return None
    if host == 'github.com' and not (
        parsed.path == '/kvmem/kvmem/releases'
        or parsed.path.startswith('/kvmem/kvmem/releases/')
    ):
        return None
    return text


def _clean_note(value):
    if not isinstance(value, str):
        return ''
    text = ''.join(ch if ch >= ' ' else ' ' for ch in value).strip()
    return text[:MAX_NOTE_CHARS]


def _parse_version(version):
    if not isinstance(version, str) or not VERSION_PATTERN.fullmatch(version):
        return None
    match = re.fullmatch(
        r'(\d+)\.(\d+)(?:\.(\d+))?(?:[-._]?([A-Za-z][A-Za-z0-9_-]*?)(?:[-._]?(\d+))?)?',
        version,
    )
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3)) if match.group(3) is not None else None
    tag = (match.group(4) or '').lower().strip('-._')
    tag_num = int(match.group(5)) if match.group(5) is not None else 0
    return (major, minor, patch, tag, tag_num)


def is_newer_version(current, latest):
    """Compare two KVMem version strings conservatively without suggesting downgrades."""
    if not current or not latest or current == latest:
        return False
    cur = _parse_version(current)
    lat = _parse_version(latest)
    if cur is None or lat is None:
        return False
    cur_major, cur_minor, cur_patch, cur_tag, cur_num = cur
    lat_major, lat_minor, lat_patch, lat_tag, lat_num = lat

    if (lat_major, lat_minor) != (cur_major, cur_minor):
        return (lat_major, lat_minor) > (cur_major, cur_minor)

    if cur_patch is not None and lat_patch is not None:
        if lat_patch != cur_patch:
            return lat_patch > cur_patch
        if lat_tag == '' and cur_tag != '':
            return True
        if lat_tag != '' and cur_tag == '':
            return False
        if lat_tag == cur_tag:
            return lat_num > cur_num
        return False

    if cur_patch is None and lat_patch is None:
        if lat_tag == cur_tag:
            return lat_num > cur_num
        return False

    # A source checkout (e.g. 0.19.0) is older than a tagged pre-release on the same minor line.
    if cur_patch == 0 and cur_tag == '' and lat_patch is None and lat_tag != '':
        return True
    return False


def _read_json(path):
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_current_version(package_root):
    try:
        text = (Path(package_root) / 'VERSION').read_text(encoding='utf-8-sig').strip()
    except OSError:
        return None
    return text if VERSION_PATTERN.fullmatch(text) else None


def detect_channel(package_root):
    """Identify the installed KVMem release channel strictly from local package metadata."""
    root = Path(package_root)
    plat = current_platform()
    if plat != 'windows':
        return 'darwin-source' if plat == 'darwin' else 'linux-x64-source'

    build_info = _read_json(root / 'BUILD-INFO.json') or {}
    console_build = _read_json(root / 'console-build.json') or {}
    has_release_meta = bool(build_info or console_build)

    target = str(build_info.get('target') or '').lower()
    backend = str(build_info.get('backend') or '').lower()
    raw_backends = build_info.get('supported_backends') or console_build.get('supported_backends') or []
    backends = [str(item).lower() for item in raw_backends if isinstance(item, str)]
    backend_set = set(backends)

    gpu_backend = str(build_info.get('gpu_backend') or '').lower()
    build_options = build_info.get('build_options') if isinstance(build_info.get('build_options'), dict) else {}
    has_rad = any((root / p).is_file() for p in (
        'radiance-kvmem-server.exe', 'bin/radiance-kvmem-server.exe',
        'workers/radiance/radiance-kvmem-server.exe',
    ))
    has_ninfer = any((root / p).is_file() for p in (
        'ninfer-kvmem-server.exe', 'ninfer-serve.exe',
        'bin/ninfer-kvmem-server.exe', 'workers/ninfer/ninfer-kvmem-server.exe',
    ))
    has_poly = any((root / p).is_file() for p in (
        'workers/polystrata/strata-poly.exe', 'bin/strata-poly.exe',
    ))
    has_llama = any((root / p).is_file() for p in (
        'llama-kvmem-server.exe', 'bin/llama-kvmem-server.exe',
        'workers/llamacpp/llama-kvmem-server.exe',
    ))

    is_amd = (
        'amd' in target
        or 'rocm' in target
        or 'gfx' in target
        or gpu_backend == 'hip'
        or str(build_options.get('GGML_HIP') or '').upper() == 'ON'
        or bool(build_info.get('hip_archs'))
        or bool(build_info.get('rocm_version'))
        or backend_set == {'radiance'}
        or backend == 'radiance'
        or has_rad
        or (root / 'bin' / 'amdhip64_7.dll').is_file()
        or (root / 'runtime' / 'rocm' / 'bin' / 'amdhip64_7.dll').is_file()
        or (root / 'workers' / 'polystrata' / 'rocm' / 'bin' / 'amdhip64_7.dll').is_file()
        or (root / 'workers' / 'polystrata' / 'amdhip64_7.dll').is_file()
        or (root / 'workers' / 'llamacpp' / 'rocm' / 'bin' / 'amdhip64_7.dll').is_file()
        or (root / 'workers' / 'llamacpp' / 'amdhip64_7.dll').is_file()
    )
    if is_amd:
        if backend == 'radiance' or backend_set == {'radiance'} or (has_rad and not (has_poly or has_llama)):
            return 'windows-x64-amd-radiance'
        if backend == 'multi' or len(backend_set) >= 2 or (has_llama and has_poly):
            return 'windows-x64-amd-unified'
        if backend == 'polystrata' or backend_set == {'polystrata'} or has_poly:
            return 'windows-x64-amd-polystrata'
        return 'windows-x64-amd-llamacpp'

    if backend == 'multi' or len(backend_set) >= 2:
        return 'windows-x64-nvidia-unified'
    if backend == 'ninfer' or backend_set == {'ninfer'}:
        return 'windows-x64-nvidia-ninfer'
    if backend == 'polystrata' or backend_set == {'polystrata'}:
        return 'windows-x64-nvidia-polystrata'
    if backend == 'llamacpp' or backend_set == {'llamacpp'}:
        return 'windows-x64-nvidia-llamacpp'

    if has_release_meta:
        if sum(bool(present) for present in (has_ninfer, has_poly, has_llama)) >= 2:
            return 'windows-x64-nvidia-unified'
        if has_ninfer:
            return 'windows-x64-nvidia-ninfer'
        if has_poly:
            return 'windows-x64-nvidia-polystrata'
        if has_llama:
            return 'windows-x64-nvidia-llamacpp'
        return 'windows-x64-nvidia-unified'

    return 'windows-x64-source'


def _updates_root():
    if os.name == 'nt':
        raw = os.environ.get('LOCALAPPDATA', '').strip()
        if not raw:
            return None
        local_app_data = Path(raw)
        if not local_app_data.is_absolute():
            return None
        return local_app_data / 'KVMem' / 'updates'

    xdg = os.environ.get('XDG_CONFIG_HOME', '').strip()
    if xdg:
        base = Path(xdg)
        if not base.is_absolute():
            return None
        return base / 'kvmem' / 'updates'
    home = os.environ.get('HOME', '').strip()
    if not home:
        return None
    base = Path(home)
    if not base.is_absolute():
        return None
    return base / '.config' / 'kvmem' / 'updates'


def _ensure_updates_directory(directory):
    directory = Path(directory)
    if os.name == 'nt':
        try:
            from console_state import prepare_windows_state_directory
            prepare_windows_state_directory(directory)
            return
        except ImportError:
            pass
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)


def _atomic_write_json(path, data):
    target = Path(path)
    _ensure_updates_directory(target.parent)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + '\n'
    fd, temp_name = tempfile.mkstemp(prefix='.' + target.stem + '-', suffix='.tmp', dir=str(target.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(payload)
        os.replace(temp_name, target)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _read_preference(root):
    if root is None:
        return None
    data = _read_json(root / 'preferences.json')
    if not data or not isinstance(data.get('auto_check'), bool):
        return None
    return data['auto_check']


def _write_preference(root, enabled):
    _atomic_write_json(root / 'preferences.json', {
        'schema_version': SCHEMA_VERSION,
        'auto_check': bool(enabled),
    })
    if enabled:
        marker = root / 'no_update_check'
        try:
            if marker.is_file():
                marker.unlink()
        except OSError:
            pass


def _parse_iso_utc(value):
    if not isinstance(value, str) or not value.endswith('Z') or len(value) > 40:
        return None
    try:
        parsed = datetime.fromisoformat(value[:-1] + '+00:00')
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _utc_now():
    return datetime.now(timezone.utc)


def _format_iso_utc(value):
    return value.astimezone(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def _read_activity(db):
    """Load the shared calendar day and retry timer inside the check transaction."""
    db.execute(
        'CREATE TABLE IF NOT EXISTS update_check_state ('
        'id INTEGER PRIMARY KEY CHECK (id = 1), last_auto_attempt_at TEXT NOT NULL, '
        'last_active_day TEXT, last_auto_failure_at TEXT)'
    )
    columns = {row[1] for row in db.execute('PRAGMA table_info(update_check_state)')}
    if 'last_active_day' not in columns:
        db.execute('ALTER TABLE update_check_state ADD COLUMN last_active_day TEXT')
    if 'last_auto_failure_at' not in columns:
        db.execute('ALTER TABLE update_check_state ADD COLUMN last_auto_failure_at TEXT')
    db.execute(
        "INSERT OR IGNORE INTO update_check_state (id, last_auto_attempt_at) VALUES (1, '')"
    )
    day, attempt, failure = db.execute(
        'SELECT last_active_day, last_auto_attempt_at, last_auto_failure_at '
        'FROM update_check_state WHERE id = 1'
    ).fetchone()
    # Legacy clients recorded attempts before sending. Use that time only as an
    # in-memory seed. A failed retry must neither replace it nor create a seed.
    try:
        last_active_day = date.fromisoformat(day) if day else None
    except (TypeError, ValueError):
        last_active_day = None
    if last_active_day is None:
        legacy = _parse_iso_utc(attempt)
        if legacy is not None:
            last_active_day = legacy.astimezone(ACTIVITY_TIMEZONE).date()
    return last_active_day, _parse_iso_utc(failure)


def _active_gap_days(today_bj, last_active_day):
    if last_active_day is None:
        return 'new'
    return str(max(0, min(31, (today_bj - last_active_day).days)))


def _record_success(db, version, mode, now, today_bj, last_active_day):
    db.execute('INSERT OR IGNORE INTO update_check_seen_versions (version) VALUES (?)', (version,))
    if last_active_day is None or today_bj > last_active_day:
        db.execute(
            'UPDATE update_check_state SET last_active_day = ?, last_auto_failure_at = NULL WHERE id = 1',
            (today_bj.isoformat(),),
        )
    if mode == 'auto':
        db.execute(
            'UPDATE update_check_state SET last_auto_attempt_at = ? WHERE id = 1',
            (_format_iso_utc(now),),
        )


def _read_last_check(root, current_version, channel=None):
    if root is None:
        return None
    data = _read_json(root / 'last_check.json')
    if not data or data.get('schema_version') != SCHEMA_VERSION:
        return None
    request = data.get('request') if isinstance(data.get('request'), dict) else None
    if channel is not None:
        params = request.get('params') if isinstance(request, dict) else None
        cached_channel = params.get('channel') if isinstance(params, dict) else None
        if isinstance(cached_channel, str) and cached_channel and cached_channel != channel:
            return None
    result = data.get('result')
    if isinstance(result, dict):
        latest = result.get('latest_version')
        if current_version and isinstance(latest, str) and VERSION_PATTERN.fullmatch(latest):
            result = {
                **result,
                'update_available': is_newer_version(current_version, latest),
            }
        else:
            result = None
    else:
        result = None
    return {
        'checked_at': data.get('checked_at') if isinstance(data.get('checked_at'), str) else None,
        'mode': data.get('mode') if data.get('mode') in ALLOWED_MODES else None,
        'ok': bool(data.get('ok')),
        'error': data.get('error') if isinstance(data.get('error'), str) else None,
        'request': data.get('request') if isinstance(data.get('request'), dict) else None,
        'result': result,
    }


def _reject_json_constant(value):
    # Python otherwise accepts NaN and Infinity, which are not JSON numbers.
    raise ValueError(f'Invalid JSON constant {value}')


def parse_server_response(raw_bytes, current_version):
    if not raw_bytes or len(raw_bytes) > MAX_RESPONSE_BYTES:
        return None
    try:
        data = json.loads(raw_bytes.decode('utf-8'), parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get('schema_version') not in (None, SCHEMA_VERSION):
        return None
    latest = data.get('latest_version')
    if not isinstance(latest, str) or not VERSION_PATTERN.fullmatch(latest):
        return None
    release_url = validate_release_url(data.get('release_url'))
    if release_url is None:
        return None
    published_at = data.get('published_at')
    if published_at is not None and _parse_iso_utc(published_at) is None:
        published_at = None
    return {
        'latest_version': latest,
        'update_available': is_newer_version(current_version, latest),
        'release_url': release_url,
        'published_at': published_at,
        'notes_zh': _clean_note(data.get('notes_zh')),
        'notes_en': _clean_note(data.get('notes_en')),
    }


def spawn_background_check(target):
    thread = Thread(target=target, daemon=True)
    thread.start()
    return thread


class UpdateChecker:
    def __init__(self, package_root, state_root, endpoint):
        self.package_root = Path(package_root)
        self.state_root = Path(state_root)
        self.state_path = self.state_root / 'state.sqlite3'
        self.last_check_path = self.state_root / 'last_check.json'
        self.endpoint = endpoint

    @classmethod
    def status(cls, package_root, *, checking=False):
        root = _updates_root()
        supported = root is not None
        version = read_current_version(package_root)
        channel = detect_channel(package_root)
        platform_name = current_platform()

        do_not_track = os.environ.get('DO_NOT_TRACK', '').strip() == '1'
        no_update_check = os.environ.get('KVMEM_NO_UPDATE_CHECK', '').strip() == '1'
        env_flag = os.environ.get('KVMEM_UPDATE_CHECK', '').strip()
        opt_out_file = bool(supported and (root / 'no_update_check').exists())
        saved_pref = _read_preference(root) if supported else None
        preference = True if saved_pref is None else saved_pref
        if opt_out_file and saved_pref is None:
            preference = False

        raw_override = os.environ.get('KVMEM_UPDATE_CHECK_URL')
        if raw_override is not None and raw_override.strip() != '':
            endpoint = validate_endpoint(raw_override)
            invalid_endpoint = endpoint is None
        else:
            endpoint = DEFAULT_ENDPOINT
            invalid_endpoint = False

        if not supported:
            enabled, source = False, 'unsupported'
        elif invalid_endpoint:
            enabled, source = False, 'invalid_endpoint'
        elif do_not_track:
            enabled, source = False, 'do_not_track'
        elif no_update_check or env_flag == '0':
            enabled, source = False, 'env_disabled'
        elif env_flag == '1':
            enabled, source = True, 'env_enabled'
        elif opt_out_file:
            enabled, source = False, 'opt_out_file'
        elif saved_pref is False:
            enabled, source = False, 'preference_off'
        elif saved_pref is True:
            enabled, source = True, 'preference_on'
        else:
            enabled, source = True, 'default_on'

        endpoint_host = urlsplit(endpoint).netloc if endpoint else ''
        last = _read_last_check(root, version, channel=channel) if supported else None
        result = last['result'] if last else None
        return {
            'supported': supported,
            'enabled': enabled,
            'preference': preference,
            'source': source,
            'do_not_track': do_not_track,
            'endpoint': endpoint,
            'endpoint_host': endpoint_host,
            'current_version': version,
            'channel': channel,
            'platform': platform_name,
            'checking': bool(checking),
            'update_available': bool(result and result.get('update_available')),
            'latest_version': result.get('latest_version') if result else None,
            'release_url': result.get('release_url') if result else None,
            'published_at': result.get('published_at') if result else None,
            'notes_zh': result.get('notes_zh', '') if result else '',
            'notes_en': result.get('notes_en', '') if result else '',
            'last_checked_at': last['checked_at'] if last else None,
            'last_check_mode': last['mode'] if last else None,
            'last_check_ok': last['ok'] if last else None,
            'last_error': last['error'] if last else None,
            'last_request': last['request'] if last else None,
            'last_check_file': str(root / 'last_check.json') if supported else None,
        }

    @classmethod
    def set_preference(cls, package_root, enabled):
        if not isinstance(enabled, bool):
            raise ValueError('enabled must be a boolean')
        root = _updates_root()
        if root is None:
            raise ValueError('Update check preferences are unavailable without a user config directory')
        _write_preference(root, enabled)
        return cls.status(package_root)

    @classmethod
    def from_environment(cls, package_root, *, require_auto_enabled=True):
        info = cls.status(package_root)
        if not info['supported'] or not info['endpoint']:
            return None
        if require_auto_enabled and not info['enabled']:
            return None
        root = _updates_root()
        if root is None:
            return None
        return cls(package_root, root, info['endpoint'])

    def _first_run_flags(self, db, version):
        db.execute(
            'CREATE TABLE IF NOT EXISTS update_check_seen_versions (version TEXT PRIMARY KEY)'
        )
        seen_any, seen_version = db.execute(
            'SELECT EXISTS(SELECT 1 FROM update_check_seen_versions), '
            'EXISTS(SELECT 1 FROM update_check_seen_versions WHERE version = ?)',
            (version,),
        ).fetchone()
        previous = _read_last_check(self.state_root, version)
        prior_from_last = previous and (previous['ok'] or previous['result'] is not None)
        return not (seen_any or prior_from_last), not seen_version

    def check(self, mode='auto'):
        if mode not in ALLOWED_MODES:
            raise ValueError('mode must be auto or manual')

        current = self.status(self.package_root)
        version = current['current_version']
        if not version or (mode == 'auto' and not current['enabled']):
            return current

        # Serialize the decision, request and success across release folders.
        # Otherwise a concurrent manual check could send the same nonzero gap.
        timeout = 0.5 if mode == 'auto' else REQUEST_TIMEOUT_SECONDS + 0.5
        try:
            _ensure_updates_directory(self.state_root)
            with closing(sqlite3.connect(self.state_path, timeout=timeout)) as db, db:
                db.execute('BEGIN IMMEDIATE')
                now = _utc_now()
                today_bj = now.astimezone(ACTIVITY_TIMEZONE).date()
                last_active_day, last_failure = _read_activity(db)
                if mode == 'auto':
                    if last_active_day is not None and last_active_day >= today_bj:
                        return current
                    if last_failure is not None and timedelta(0) <= now - last_failure < AUTO_RETRY_COOLDOWN:
                        return current

                first_install, first_version = self._first_run_flags(db, version)
                params = {
                    'v': version,
                    'channel': current['channel'],
                    'platform': current['platform'],
                    'mode': mode,
                    'first_install': '1' if first_install else '0',
                    'first_version': '1' if first_version else '0',
                    'active_gap_days': _active_gap_days(today_bj, last_active_day),
                }
                request_summary, result, error_code = self._request(params)
                if result is not None:
                    _record_success(db, version, mode, now, today_bj, last_active_day)
                elif mode == 'auto':
                    db.execute(
                        'UPDATE update_check_state SET last_auto_failure_at = ? WHERE id = 1',
                        (_format_iso_utc(now),),
                    )
        except (OSError, sqlite3.Error) as error:
            if mode == 'manual':
                raise RuntimeError('Update check state is unavailable. Please try again.') from error
            return current

        previous = _read_last_check(self.state_root, version, channel=current['channel'])
        # Preserve the last known valid release info on transient offline errors.
        persisted_result = result if result is not None else (previous['result'] if previous else None)
        record = {
            'schema_version': SCHEMA_VERSION,
            'checked_at': _format_iso_utc(now),
            'mode': mode,
            'ok': result is not None,
            'error': error_code,
            'request': request_summary,
            'result': persisted_result,
        }
        try:
            _atomic_write_json(self.last_check_path, record)
        except OSError:
            pass
        return self.status(self.package_root)

    def _request(self, params):
        version = params['v']
        target_url = f'{self.endpoint}?{urlencode(params)}'
        request_summary = {
            'method': 'GET',
            'url': target_url,
            'params': params,
        }
        req = urllib.request.Request(
            target_url,
            headers={
                'Accept': 'application/json',
                'User-Agent': f'KVMem-Console/{version}',
            },
            method='GET',
        )

        result = None
        error_code = None
        parsed_endpoint = urlsplit(self.endpoint)
        endpoint_host = (parsed_endpoint.hostname or '').lower()
        opener = None
        if endpoint_host in LOOPBACK_HOSTS:
            if parsed_endpoint.scheme == 'http':
                # Avoid instantiating HTTPSHandler/OpenSSL when testing loopback HTTP with a cleared env.
                opener = urllib.request.OpenerDirector()
                for handler_cls in (
                    urllib.request.ProxyHandler({}),
                    urllib.request.UnknownHandler(),
                    urllib.request.HTTPHandler(),
                    urllib.request.HTTPDefaultErrorHandler(),
                    urllib.request.HTTPErrorProcessor(),
                ):
                    opener.add_handler(handler_cls)
            else:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            cm = (
                opener.open(req, timeout=REQUEST_TIMEOUT_SECONDS)
                if opener is not None
                else urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS)
            )
            with cm as response:
                if response.status != 200:
                    error_code = f'http_{response.status}'
                else:
                    result = parse_server_response(response.read(MAX_RESPONSE_BYTES + 1), version)
                    if result is None:
                        error_code = 'invalid_response'
        except urllib.error.HTTPError as error:
            error.close()
            error_code = f'http_{error.code}'
        except (OSError, HTTPException, ValueError):
            error_code = 'network_error'
        return request_summary, result, error_code
