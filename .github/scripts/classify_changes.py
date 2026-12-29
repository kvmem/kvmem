"""Classify changed repository paths into minimal CI execution domains.

Fail-closed policy:
- Pure documentation changes skip compilation and tests (`run_ci=false`).
- Known paths enable only the domain jobs that consume or test them.
- Any unknown path, path traversal, unparseable manifest/workflow diff, missing
  commit range, or manual/scheduled trigger conservatively enables all domains.
"""
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess

WORKFLOW = '.github/workflows/server-compat.yml'
LLAMA_SERVER = 'tools/llama-kvmem-server.cpp'
NARIQ_MTP_PATCH = 'backends/patches/llamacpp-nariq-mtp-shared-output.patch'
VERSIONS_MANIFEST = 'backends/versions.json'

DOC_SUFFIXES = {'.md', '.rst', '.txt', '.png', '.jpg', '.jpeg', '.gif', '.svg', '.webp', '.pdf'}

ALL_DOMAINS = (
    'run_console',
    'run_ui_build',
    'run_host_core',
    'run_host_server_tests',
    'run_llamacpp_cuda',
    'run_polystrata_py',
    'run_polystrata_native',
    'run_radiance',
    'run_ninfer',
)

ALL_OUTPUTS = (
    'run_ci',
    *ALL_DOMAINS,
    'run_llama_server',
    'run_nariq_mtp_host',
)

# Files checked purely by the fast `changes` job (never inputs to engine builds).
EVIDENCE_ONLY_PATHS = {
    'backends/radiance/README.md',
    'backends/radiance/tools/check_cpu_image_evidence.py',
    'backends/radiance/tests/cpu_image_evidence_test.py',
    '.github/scripts/classify_changes.py',
    'tests/test_ci_changes.py',
    'tests/test_ci_apt.py',
    'tests/test_multi_needle.py',
    'scripts/native_stats.py',
    'scripts/test_native_stats.py',
    'scripts/patch-stack.py',
}

# Handled by separate workflows, never consumed by server-compat builds.
DOCKER_ONLY_PATHS = {
    'Dockerfile',
    'Dockerfile.dockerignore',
    '.github/workflows/docker-worker.yml',
    '.github/workflows/tier1-lts-monthly.yml',
}

CONSOLE_EXACT_PATHS = {
    'START-HERE-CN.sh', 'START-HERE-EN.sh', 'START-HERE-CN.bat', 'START-HERE-EN.bat',
    'scripts/local-console.py', 'scripts/launcher-cli.py', 'scripts/launcher-capabilities.json',
    'scripts/console_chat.py', 'scripts/console_memory.py', 'scripts/console_radiance.py',
    'scripts/console_state.py', 'scripts/console_hardware.py', 'scripts/model_health.py',
    'scripts/requirements-console.txt', 'scripts/speculative-capabilities.json',
    'scripts/install-console-dependency.py',
    'scripts/windows_amd_hardware.py', 'scripts/windows_gpu_hardware.py',
    'scripts/linux/start-ui.sh', 'scripts/linux/package-console.py',
    'scripts/windows/start-ui.ps1', 'scripts/windows/start-backend.ps1',
    'scripts/windows/start-ninfer.ps1', 'scripts/windows/start-polystrata.ps1',
    'scripts/windows/start-server.ps1', 'scripts/windows/start-dflash2.ps1',
    'scripts/windows/start-iq3.ps1', 'scripts/windows/start-iq4.ps1',
    'scripts/windows/select-model.ps1', 'scripts/windows/token-settings.ps1',
    'scripts/windows/native-process.ps1', 'scripts/windows/describe-launch-json.ps1',
    'scripts/windows/query-scoring.ps1', 'scripts/windows/recall-strategy.ps1',
    'scripts/windows/test-backend-launcher.ps1', 'scripts/windows/test-launcher.ps1',
    'scripts/windows/package-console.ps1', 'scripts/windows/package-polystrata.ps1',
    'scripts/windows/package-unified.py',
    'scripts/public_evidence.py',
    'tests/test_public_evidence.py',
    'tests/test_validation_portability.py',
}

CONSOLE_TEST_RE = re.compile(
    r'tests/test_(launcher[^/]*|local_console|console_[^/]+|one_click|model_health'
    r'|auto_budget|radiance_launcher|layerwise_[^/]+|windows_[^/]+'
    r'|engine_defaults|unified_keep_bands)\.py'
)

HOST_CORE_EXACT_PATHS = {
    'scripts/windows/package.ps1',
    'scripts/windows/test-package.ps1',
    'scripts/start-server.py',
    'scripts/test_start_server.py',
    'scripts/build-rocm.py',
    'scripts/test_build_rocm.py',
    'tests/test_launcher_key_file.py',
    'tests/lane-pool-test.cpp',
    'tests/conversation-store-test.cpp',
    'tests/shared-cache-test.cpp',
    'tests/session-snapshot-test.cpp',
    'tests/session-transfer-test.cpp',
    'tests/spill-lifecycle-worker.cpp',
    'tests/test_spill_lifecycle.py',
    'tests/content-cache-regression.py',
    'tools/convert-exl3-to-gguf.py',
    'tests/test_exl3_tokenizer.py',
}

HOST_SERVER_TEST_PATHS = {
    'scripts/test_server_portable.sh',
    'tests/http-pool-test.cpp',
    'tests/http-host-memory-test.cpp',
    'tests/reasoning-budget-test.cpp',
    'tests/chat-template-test.cpp',
    'tests/chat-id-test.cpp',
    'tests/server-options-test.cpp',
    'tests/monitor-test.cpp',
    'tests/server-metrics-test.cpp',
    'tests/server-progress-test.cpp',
    'tests/output-limit-test.cpp',
    'tests/responses-test.cpp',
    'tests/responses-media-test.cpp',
}

LLAMACPP_CUDA_TESTS = {
    'tests/lane-conversations-test.cpp',
    'tests/speculative-shared-model-test.cpp',
    'tests/mtp-kv-test.cpp',
    'tests/checkpoint-tail-test.cpp',
    'tests/gemma4-prepare-test.cpp',
    'tests/gdn-replay-test.cpp',
    'tests/gdn-output-fusion-test.cpp',
    'tests/bonsai-quant-test.cpp',
    'tests/llama-backend-perf.cpp',
    'tests/llama-commit-order-test.cpp',
}

WORKFLOW_JOB_DOMAINS = {
    'console-python': ('run_console',),
    'console-browser-linux': ('run_console',),
    'console-browser-windows': ('run_console',),
    'ui-linux': ('run_ui_build',),
    'host-linux': ('run_host_core', 'run_host_server_tests'),
    'host-windows': ('run_host_core', 'run_host_server_tests'),
    'cuda-build-linux': ('run_llamacpp_cuda',),
    'polystrata-python': ('run_polystrata_py',),
    'polystrata-cuda-build-linux': ('run_polystrata_native',),
    'polystrata-hip-build-linux': ('run_polystrata_native',),
    'radiance-host-contracts': ('run_radiance',),
    'ninfer-pinned-sources': ('run_ninfer',),
}


def empty_domains(run_ci=False):
    result = {name: False for name in ALL_OUTPUTS}
    result['run_ci'] = run_ci
    return result


TIER1_LTS_DOMAINS = (
    'run_radiance',
    'run_ninfer',
)


def full_domains(include_tier1_lts=False):
    result = {name: True for name in ALL_OUTPUTS}
    # Full CUDA supersedes the focused host-only compile shortcuts.
    result['run_llama_server'] = False
    result['run_nariq_mtp_host'] = False
    if not include_tier1_lts:
        # Tier-1 LTS backends (Radiance, NInfer) are frozen out of default/daily CI;
        # they run only on explicit edits to their paths, manual workflow_dispatch,
        # or the monthly tier1-lts-monthly.yml sweep.
        for name in TIER1_LTS_DOMAINS:
            result[name] = False
    return result


def is_safe_path(path):
    if not path or path.startswith('/'):
        return False
    parts = PurePosixPath(path).parts
    return bool(parts) and '..' not in parts


def is_documentation(path):
    if not is_safe_path(path):
        return False
    parts = PurePosixPath(path).parts
    name = parts[-1]
    suffix = PurePosixPath(name).suffix.lower()
    if len(parts) == 1:
        return suffix in {'.md', '.rst'} or name in {'LICENSE', 'NOTICE', 'COPYING', 'AUTHORS'}
    if parts[0] == 'docs':
        return suffix in DOC_SUFFIXES
    return parts[0] == 'scripts' and name.startswith('README') and suffix in {'.md', '.rst'}


def git(*args, cwd=None):
    return subprocess.check_output(['git', *args], cwd=cwd, stderr=subprocess.PIPE)


def _valid_sha(ref):
    return isinstance(ref, str) and bool(re.fullmatch(r'[0-9a-f]{40}', ref)) and ref != '0' * 40


def _parse_workflow_sections(text):
    text = text.replace('\r\n', '\n')
    jobs_match = re.search(r'^jobs:[ \t]*$', text, re.MULTILINE)
    if jobs_match is None:
        return None, {}
    header = text[:jobs_match.start()]
    body = text[jobs_match.end():]
    matches = list(re.finditer(r'^  ([A-Za-z0-9_-]+):[ \t]*$', body, re.MULTILINE))
    if not matches:
        return None, {}
    jobs = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        jobs[match.group(1)] = body[match.start():end]
    return header, jobs


def _classify_workflow_change(before, after, cwd=None):
    """Map edits in server-compat.yml to only the affected job domains."""
    if not before or not after:
        return None
    try:
        old_text = git('show', f'{before}:{WORKFLOW}', cwd=cwd).decode('utf-8')
        new_text = git('show', f'{after}:{WORKFLOW}', cwd=cwd).decode('utf-8')
    except (OSError, UnicodeError, subprocess.CalledProcessError):
        return None
    old_header, old_jobs = _parse_workflow_sections(old_text)
    new_header, new_jobs = _parse_workflow_sections(new_text)
    if old_header is None or new_header is None or old_header != new_header:
        return None
    if set(old_jobs) != set(new_jobs):
        return None
    affected = set()
    for job_name, new_body in new_jobs.items():
        if new_body == old_jobs[job_name]:
            continue
        if job_name not in WORKFLOW_JOB_DOMAINS:
            return None
        affected.update(WORKFLOW_JOB_DOMAINS[job_name])
    return affected


def _gitattributes_only_crlf_notes(before, after, cwd=None):
    if not before or not after:
        return False
    try:
        old = git('show', f'{before}:.gitattributes', cwd=cwd).decode('utf-8').replace('\r\n', '\n')
        new = git('show', f'{after}:.gitattributes', cwd=cwd).decode('utf-8').replace('\r\n', '\n')
    except (OSError, UnicodeError, subprocess.CalledProcessError):
        return False
    if not new.startswith(old):
        return False
    added = [line.strip() for line in new[len(old):].splitlines() if line.strip() and not line.strip().startswith('#')]
    return bool(added) and all(line.endswith(' whitespace=cr-at-eol') for line in added)


def _nariq_mtp_only_manifest(old_llama, new_llama, after, cwd=None):
    try:
        old_copy = dict(old_llama)
        new_copy = dict(new_llama)
        old_stack = old_copy.pop('patches')
        new_stack = new_copy.pop('patches')
        old_tree = old_copy.pop('patched_tree')
        new_tree = new_copy.pop('patched_tree')
        if old_copy != new_copy or not old_stack or new_stack[:-1] != old_stack:
            return False
        entry = new_stack[-1]
        if (entry['path'] != NARIQ_MTP_PATCH or entry['after_tree'] != new_tree
                or old_stack[-1]['after_tree'] != old_tree):
            return False
        patch = git('show', f'{after}:{NARIQ_MTP_PATCH}', cwd=cwd)
        touched = re.findall(rb'^diff --git (.+)$', patch, re.MULTILINE)
        return sorted(touched) == [
            b'a/src/llama-model.cpp b/src/llama-model.cpp',
            b'a/src/models/qwen35.cpp b/src/models/qwen35.cpp',
        ]
    except (IndexError, KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError):
        return False


def _classify_versions_change(paths, before, after, cwd=None):
    """Diff backends/versions.json per top-level backend key."""
    if not before or not after:
        return None
    try:
        old = json.loads(git('show', f'{before}:{VERSIONS_MANIFEST}', cwd=cwd))
        new = json.loads(git('show', f'{after}:{VERSIONS_MANIFEST}', cwd=cwd))
    except (OSError, UnicodeError, ValueError, subprocess.CalledProcessError):
        return None
    if not isinstance(old, dict) or not isinstance(new, dict):
        return None
    changed_keys = {k for k in set(old) | set(new) if old.get(k) != new.get(k)}
    if not changed_keys:
        return set()
    affected = set()
    for key in changed_keys:
        if key == 'llamacpp':
            if (NARIQ_MTP_PATCH in paths
                    and isinstance(old.get('llamacpp'), dict)
                    and isinstance(new.get('llamacpp'), dict)
                    and _nariq_mtp_only_manifest(old['llamacpp'], new['llamacpp'], after, cwd)):
                affected.update(('run_host_core', 'run_host_server_tests', 'run_nariq_mtp_host'))
            else:
                affected.update(('run_host_core', 'run_host_server_tests', 'run_llamacpp_cuda', 'run_ui_build'))
        elif key == 'polystrata':
            affected.update(('run_polystrata_native', 'run_polystrata_py'))
        elif key == 'ninfer':
            affected.add('run_ninfer')
        elif key == 'schema_version':
            continue
        else:
            return None
    return affected


def classify_domains(paths, before=None, after=None, cwd=None):
    if not paths:
        return full_domains()
    if all(is_documentation(path) for path in paths):
        return empty_domains(run_ci=False)

    domains = empty_domains(run_ci=True)

    for path in paths:
        if not is_safe_path(path):
            return full_domains()
        if is_documentation(path):
            continue
        if path in EVIDENCE_ONLY_PATHS or path in DOCKER_ONLY_PATHS or path.startswith('scripts/docker/'):
            continue
        if re.fullmatch(r'docs/benchmarks/[A-Za-z0-9_.-]+\.json', path):
            continue
        if path == '.gitattributes':
            if _gitattributes_only_crlf_notes(before, after, cwd):
                continue
            return full_domains()
        if path == WORKFLOW:
            wf_domains = _classify_workflow_change(before, after, cwd)
            if wf_domains is None:
                return full_domains()
            for name in wf_domains:
                domains[name] = True
            continue
        if path == VERSIONS_MANIFEST:
            ver_domains = _classify_versions_change(paths, before, after, cwd)
            if ver_domains is None:
                return full_domains()
            for name in ver_domains:
                domains[name] = True
            continue
        if path == '.github/scripts/run_python_tests.py':
            domains['run_console'] = True
            domains['run_host_core'] = True
            continue
        if path == '.github/scripts/cache_key.py':
            for name in ('run_host_core', 'run_host_server_tests', 'run_llamacpp_cuda',
                         'run_polystrata_native', 'run_ui_build'):
                domains[name] = True
            continue
        if path == '.github/scripts/inspect_ninja.py':
            for name in ('run_llamacpp_cuda', 'run_polystrata_native', 'run_radiance'):
                domains[name] = True
            continue
        if path == 'VERSION':
            domains['run_console'] = True
            domains['run_host_core'] = True
            continue
        if path in {'CMakeLists.txt'} or path.startswith('kvmem/'):
            for name in ('run_host_core', 'run_host_server_tests', 'run_llamacpp_cuda',
                         'run_polystrata_native', 'run_polystrata_py'):
                domains[name] = True
            continue
        if path in {'ui/test-polystrata-contract.cjs', 'ui/test-polystrata-stream.cjs'}:
            domains['run_polystrata_py'] = True
            continue
        if path.startswith('ui/'):
            domains['run_console'] = True
            domains['run_ui_build'] = True
            continue
        if path in {'scripts/build-webui.py', 'tests/test_webui_builder.py'}:
            domains['run_ui_build'] = True
            continue
        if (path in CONSOLE_EXACT_PATHS
                or path.startswith(('scripts/launcher/', 'scripts/model_health_ninfer/'))
                or CONSOLE_TEST_RE.fullmatch(path)):
            domains['run_console'] = True
            continue
        if path in {'scripts/prepare-backends.py', 'tests/test_prepare_backends.py'}:
            for name in ('run_host_core', 'run_host_server_tests', 'run_polystrata_py'):
                domains[name] = True
            continue
        if path in HOST_CORE_EXACT_PATHS:
            domains['run_host_core'] = True
            continue
        if path in HOST_SERVER_TEST_PATHS:
            domains['run_host_core'] = True
            domains['run_host_server_tests'] = True
            continue
        if path == LLAMA_SERVER:
            domains['run_host_core'] = True
            domains['run_host_server_tests'] = True
            domains['run_llama_server'] = True
            continue
        if path == NARIQ_MTP_PATCH and VERSIONS_MANIFEST in paths:
            # Handled alongside backends/versions.json via _classify_versions_change;
            # if versions.json did not trigger the fast path, it already set run_llamacpp_cuda.
            domains['run_host_core'] = True
            domains['run_host_server_tests'] = True
            continue
        if (path in LLAMACPP_CUDA_TESTS
                or path.startswith(('src/adapter/', 'tools/llama-', 'tools/kvmem-'))
                or path == 'backends/llamacpp'
                or re.fullmatch(r'backends/patches/llamacpp-[^/]+\.patch', path)):
            domains['run_host_core'] = True
            domains['run_host_server_tests'] = True
            domains['run_llamacpp_cuda'] = True
            if path == 'backends/llamacpp' or path.startswith('backends/patches/llamacpp-'):
                domains['run_ui_build'] = True
            continue
        if path.startswith('tools/polystrata/') or re.fullmatch(r'tests/polystrata-[^/]+\.py', path):
            domains['run_polystrata_py'] = True
            continue
        if path == 'backends/polystrata' or re.fullmatch(r'backends/patches/polystrata[^/]*\.patch', path):
            domains['run_polystrata_native'] = True
            domains['run_polystrata_py'] = True
            continue
        if path.startswith('backends/radiance/') or re.fullmatch(r'backends/patches/radiance-[^/]+\.patch', path):
            domains['run_radiance'] = True
            continue
        if (path == 'backends/ninfer'
                or re.fullmatch(r'backends/patches/ninfer-[^/]+\.patch', path)
                or re.fullmatch(r'tests/(?:test_)?ninfer[^/]*\.py', path)
                or path in {'tests/query-pressure-regression.py', 'tests/query-policy-regression.py'}):
            domains['run_ninfer'] = True
            continue
        # Unknown path: fail closed and run all domains.
        return full_domains()

    # Full llama.cpp CUDA build supersedes the single-object host compile shortcuts.
    if domains['run_llamacpp_cuda']:
        domains['run_llama_server'] = False
        domains['run_nariq_mtp_host'] = False

    return domains


def classify_event(event_name, event, cwd=None):
    if event_name == 'workflow_dispatch':
        return full_domains(include_tier1_lts=True), 'workflow_dispatch runs full CI including Tier-1 LTS', []
    if event_name == 'schedule':
        return full_domains(include_tier1_lts=False), 'daily schedule runs Tier-0 full CI (Tier-1 LTS frozen)', []
    if event_name == 'pull_request':
        request = event.get('pull_request', {})
        before = request.get('base', {}).get('sha', '')
        after = request.get('head', {}).get('sha', '')
    elif event_name == 'push':
        before, after = event.get('before', ''), event.get('after', '')
    else:
        return full_domains(), 'unrecognized event runs full CI', []
    if not _valid_sha(before) or not _valid_sha(after):
        return full_domains(), 'missing comparison runs full CI', []
    try:
        if event_name == 'pull_request':
            before = git('merge-base', before, after, cwd=cwd).decode().strip()
        # A source-to-document rename must include the deleted source path.
        paths = [os.fsdecode(path) for path in git('diff', '--no-renames', '--name-only', '-z',
                                                   before, after, cwd=cwd).split(b'\0') if path]
    except (OSError, subprocess.CalledProcessError):
        return full_domains(), 'comparison unavailable runs full CI', []
    domains = classify_domains(paths, before, after, cwd=cwd)
    reason = 'documentation only' if not domains['run_ci'] else 'domain-routed change'
    return domains, reason, paths


def main():
    event = json.loads(Path(os.environ['GITHUB_EVENT_PATH']).read_text(encoding='utf-8'))
    domains, reason, paths = classify_event(os.environ['GITHUB_EVENT_NAME'], event)
    with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as output:
        for key in ALL_OUTPUTS:
            output.write(f'{key}={str(domains[key]).lower()}\n')
    print(json.dumps({**domains, 'reason': reason, 'paths': paths}, ensure_ascii=True))


if __name__ == '__main__':
    main()
