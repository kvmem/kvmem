"""Opt-in two-turn Qwen4-35B-A3B UD-Q3_K_XL regression on one visible GPU."""
import argparse
import json
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--model', default=os.getenv('KVMEM_TEST_QWEN4_MODEL'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.model:
        return 77
    capabilities = json.loads(subprocess.check_output([str(args.exe.resolve()), '--kvmem-capabilities'], timeout=30))
    assert 'qwen4exp' in capabilities['model_architectures']
    args.out.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    command = [str(args.exe.resolve()), '-m', args.model, '--host', '127.0.0.1', '--port', str(port),
               '--no-ui', '--no-think', '--spec-type', 'none', '-np', '1', '--split-mode', 'none',
               '-ngl', '31', '--load-mode', 'mmap', '-c', '10240', '-t', '8', '-tb', '8', '-b', '512',
               '-ub', '512', '-fa', 'on', '--kv-dtype', 'q8_0', '--kvmem', '--kvmem-method', 'retrieval',
               '--kvmem-budget', '2048', '--kvmem-gen-reserve', '1024', '--kvmem-block-tokens', '32',
               '--kvmem-trace', '-lv', '4']
    log = args.out / 'server.log'

    def request(messages):
        offset = log.stat().st_size
        body = dict(messages=messages, temperature=0, seed=42, max_tokens=32)
        req = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with http.open(req, timeout=240) as response:
            result = json.load(response)
        text = result['choices'][0]['message']['content'].strip()
        return text, result['usage'], log.read_bytes()[offset:].decode(errors='replace')

    with log.open('wb') as output:
        proc = subprocess.Popen(command, stdout=output, stderr=output)
        try:
            deadline = time.monotonic() + 180
            while True:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f'server did not start, see {log}')
                try:
                    with http.open(url + '/health', timeout=2):
                        break
                except OSError:
                    time.sleep(.5)
            colors = 'red blue gray green purple yellow silver black white pink bronze golden orange brown violet coral'
            sites = 'telescope museum station depot garden tower laboratory observatory theater gallery school harbor bridge cottage shop hotel'
            places = [f'{c} {s}' for c in colors.split() for s in sites.split()]
            random.Random(42).shuffle(places)
            records = [f'The access code for the {place} is {10000 + (i * 3701) % 89351}.'
                       for i, place in enumerate(places)]
            messages = [dict(role='user', content='Read the directory and reply only RECORDED.\n' + '\n'.join(records))]
            ack, usage, first = request(messages)
            # With this tokenizer/template, record 103's digits occupy rows [1686, 1691).
            assert usage['prompt_tokens'] == 4145 and ack == 'RECORDED'
            assert 'KVMEM_QSA cells=3072 ' in log.read_text(errors='replace')
            assert 'KVMEM_QSA stage_out block=52 orig=1664 ' in first
            assert '52' not in re.findall(r'KVMEM_TRACE selected ([0-9 ]+)', first)[-1].split()
            messages += [dict(role='assistant', content=ack), dict(role='user', content=(
                'What is the access code for the brown school? Reply with the five digits only.'))]
            answer, usage, second = request(messages)
            assert usage['prompt_cache_hit_tokens'] >= 4145 and answer == '33799'
            assert re.search(r'KVMEM_QUERY .* rows=18 ', second) and 'path=query_replay' in second
            assert re.search(r'stage_in_packed block=52 slot=\d+ n=32 orig=1664\b', second)
            mismatches = re.findall(r'KVMEM_QSA .*raw_mismatch=(\d+)', second)
            assert mismatches and set(mismatches) == {'0'}
            assert request(messages)[0] == answer
        finally:
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == '__main__':
    raise SystemExit(main())
