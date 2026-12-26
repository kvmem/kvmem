#!/usr/bin/env python3
"""Run fixed, exact-answer cases against a local OpenAI chat endpoint."""

import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import urlsplit
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


# Keep local prompts off system proxies and reject redirects to other hosts.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def endpoint(base):
    url = urlsplit(base)
    if (url.scheme != 'http' or url.hostname not in ('127.0.0.1', 'localhost', '::1')
            or url.username is not None or url.query or url.fragment
            or url.path.rstrip('/') not in ('', '/v1') or url.port == 0):
        raise ValueError('expected a local HTTP base URL, e.g. http://127.0.0.1:8080/v1')
    return f'http://{url.netloc}/v1/chat/completions'


def has_text(value):
    return isinstance(value, str) and bool(value.strip())


def load_cases(data):
    cases = {}
    for line_no, line in enumerate(data.decode('utf-8-sig').split('\n'), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f'line {line_no}: {exc}') from exc
        if not isinstance(row, dict) or not has_text(row.get('id')) or not has_text(row.get('expected')):
            raise ValueError(f'line {line_no}: expected nonempty strings for id and expected')
        if row['id'] in cases:
            raise ValueError(f'line {line_no}: duplicate id')
        if ('prompt' in row) == ('messages' in row):
            raise ValueError(f'line {line_no}: provide either prompt or messages')
        messages = row.get('messages', [{'role': 'user', 'content': row.get('prompt')}])
        if not isinstance(messages, list) or not messages or not all(
                isinstance(m, dict) and m.get('role') in ('system', 'user', 'assistant')
                and has_text(m.get('content')) for m in messages):
            raise ValueError(f'line {line_no}: expected text chat messages')
        cases[row['id']] = (messages, row['expected'].strip())
    if not cases:
        raise ValueError('empty case file')
    return cases


def complete(url, body, expected, timeout):
    try:
        req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False, allow_nan=False).encode(),
                                     headers={'Content-Type': 'application/json'})
        with OPENER.open(req, timeout=timeout) as response:
            result = json.load(response)
        if result.get('error') is not None:
            return dict(status='failed', error='API error')
        choice = result['choices'][0]
        message = choice['message']
        if has_text(message.get('refusal')):
            return dict(status='refused', refusal=message['refusal'])
        reason = choice.get('finish_reason')
        if reason not in (None, 'stop'):
            return dict(status='failed', error=f'finish_reason={reason}')
        answer = message['content']
        if not has_text(answer):
            return dict(status='failed', error='empty or non-text response')
        row = dict(status='correct' if answer.strip() == expected else 'wrong', answer=answer)
        if isinstance(result.get('usage'), dict):
            row['usage'] = result['usage']
        return row
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError,
            IndexError, AttributeError) as exc:
        return dict(status='failed', error=str(exc) or type(exc).__name__)


def sample_vram(gpu, stop, metrics):
    while True:
        try:
            used = int(subprocess.check_output(
                ['nvidia-smi', '-i', gpu, '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                timeout=3, stderr=subprocess.DEVNULL))
        except (OSError, ValueError, subprocess.SubprocessError):
            metrics['status'] = 'partial' if metrics['samples'] else 'unavailable'
            return
        metrics['status'] = 'sampled'
        metrics['peak_mib'] = max(metrics['peak_mib'] or 0, used)
        metrics['samples'] += 1
        if stop.wait(0.5):
            return


def summarize(rows, seconds):
    count = len(rows)
    score = sum(row['score'] for row in rows)
    failures = sum(row['status'] == 'failed' for row in rows)
    refusals = sum(row['status'] == 'refused' for row in rows)
    return dict(attempts=count, score=score, accuracy=score / count, seconds=seconds,
                score_per_minute=60 * score / seconds if seconds else None,
                failures=failures, failure_rate=failures / count,
                refusals=refusals, refusal_rate=refusals / count)


def benchmark(args, url, cases):
    params = dict(model=args.model, temperature=args.temperature, max_tokens=args.max_tokens,
                  stream=False)
    if args.reasoning_effort:
        params['reasoning_effort'] = args.reasoning_effort
    vram = dict(gpu=args.gpu, status='disabled', samples=0, peak_mib=None)
    stop = threading.Event()
    if args.gpu is not None:
        sampler = threading.Thread(target=sample_vram, args=(args.gpu, stop, vram))
        sampler.start()
    rows, rounds = [], []
    try:
        started = time.perf_counter()
        for number in range(1, args.rounds + 1):
            round_start = time.perf_counter()
            for name, (messages, expected) in cases.items():
                before = time.perf_counter()
                result = complete(url, dict(params, messages=messages), expected, args.timeout)
                rows.append(dict(round=number, id=name, seconds=time.perf_counter() - before,
                                 score=int(result['status'] == 'correct'), **result))
            ended = time.perf_counter()
            rounds.append(dict(round=number, **summarize(rows[-len(cases):], ended - round_start)))
    finally:
        stop.set()
        if args.gpu is not None:
            sampler.join()
    total = summarize(rows, ended - started)
    total['mean_round_score'] = total['score'] / args.rounds
    return dict(summary=total, rounds=rounds, results=rows, vram=vram)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8080/v1')
    for name in ('model', 'engine', 'quantization', 'kv', 'hardware'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--context', type=int, required=True, help='configured context size in tokens')
    parser.add_argument('--cases', type=Path, required=True, help='UTF-8 JSONL case file')
    parser.add_argument('--output', type=Path, required=True, help='JSON report')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--max-tokens', type=int, default=64)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--reasoning-effort', help='optional backend-specific reasoning_effort')
    parser.add_argument('--timeout', type=float, default=180, help='socket timeout in seconds')
    parser.add_argument('--gpu', help='sample device memory via nvidia-smi by index or UUID')
    args = parser.parse_args(argv)
    if min(args.context, args.rounds, args.max_tokens) < 1 or not (0 < args.timeout < math.inf):
        parser.error('context, rounds, max-tokens and timeout must be positive')
    if not (0 <= args.temperature < math.inf):
        parser.error('temperature must be finite and nonnegative')
    try:
        url = endpoint(args.base_url)
        data = args.cases.read_bytes()
        cases = load_cases(data)
        if not args.output.parent.is_dir() or args.output.is_dir():
            parser.error('output must be a file in an existing directory')
        if args.output.exists() and args.output.samefile(args.cases):
            parser.error('output must differ from the case file')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    report = benchmark(args, url, cases)
    report['config'] = {k: v for k, v in vars(args).items() if k not in ('cases', 'output')}
    report['cases_sha256'] = hashlib.sha256(data).hexdigest()
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n',
                           encoding='utf-8', errors='backslashreplace')
    print(json.dumps(report['summary']))
    return int(report['summary']['failures'] > 0)


if __name__ == '__main__':
    raise SystemExit(main())
