#!/usr/bin/env python3
"""Run independent Python test files in parallel with isolated temp directories."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]


def expand_targets(patterns):
    targets = []
    seen = set()
    for pattern in patterns:
        matches = sorted(glob.glob(str(ROOT / pattern)))
        if not matches:
            raise FileNotFoundError(f'No test files matched: {pattern}')
        for match in matches:
            rel = Path(match).resolve().relative_to(ROOT.resolve()).as_posix()
            if rel not in seen:
                seen.add(rel)
                targets.append(rel)
    return targets


def run_one(index, rel_path, base_temp):
    target = ROOT / rel_path
    worker_temp = Path(base_temp) / f'w{index:02d}-{target.stem}'
    worker_temp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env['TEMP'] = str(worker_temp)
    env['TMP'] = str(worker_temp)
    env['TMPDIR'] = str(worker_temp)
    env.setdefault('PYTHONUTF8', '1')
    cmd = [sys.executable, '-m', 'unittest', 'discover', '-s', str(target.parent), '-p', target.name]
    start = time.monotonic()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    elapsed = time.monotonic() - start
    rc = proc.returncode
    stderr = proc.stderr
    if rc == 0 and 'Ran 0 tests' in stderr:
        rc = 1
        stderr = (stderr + '\n' if stderr else '') + f'ERROR: unittest discovered 0 tests in {rel_path}\n'
    return rel_path, rc, elapsed, proc.stdout, stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 2),
                        help='Maximum parallel worker processes')
    parser.add_argument('patterns', nargs='+', help='Repository-relative test file paths or globs')
    args = parser.parse_args()

    targets = expand_targets(args.patterns)
    jobs = max(1, min(args.jobs, len(targets)))
    wall_start = time.monotonic()
    results = []

    with tempfile.TemporaryDirectory(prefix='kvmem-pytests-') as base_temp:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(run_one, idx, rel, base_temp)
                       for idx, rel in enumerate(targets)]
            for fut in as_completed(futures):
                rel, rc, elapsed, stdout, stderr = fut.result()
                results.append((rel, rc, elapsed, stdout, stderr))
                status = 'PASS' if rc == 0 else 'FAIL'
                print(f'[{status}] {elapsed:5.1f}s  {rel}', flush=True)
                if rc != 0:
                    if stdout:
                        print(f'--- stdout ({rel}) ---\n{stdout}', flush=True)
                    if stderr:
                        print(f'--- stderr ({rel}) ---\n{stderr}', flush=True)

    wall = time.monotonic() - wall_start
    failed = [r for r in results if r[1] != 0]
    print(f'Completed {len(results)} test files in {wall:.1f}s ({jobs} workers); {len(failed)} failed.', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
