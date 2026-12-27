"""Opt-in CUDA regression with a local Qwen3.8-2B GGUF and matching F16 projector.

Example: python tests/llamacpp-sealkv-vision.py --binary build/bin/llama-kvmem-server
    --model /models/Qwen3.8-2B-Q6_K.gguf --mmproj /models/mmproj-F16.gguf --out logs
"""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import time
import urllib.request
import zlib


def image_url(rgb):
    def chunk(name, data):
        return struct.pack('>I', len(data)) + name + data + struct.pack('>I', zlib.crc32(name + data))

    row = b'\0' + bytes(rgb) * 256
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 256, 256, 8, 2, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress(row * 256)) + chunk(b'IEND', b''))
    return 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')


def check(args, mode):
    colors = dict(red=(255, 0, 0), blue=(0, 0, 255), green=(0, 255, 0))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]

    def request(path, body=None):
        req = urllib.request.Request(f'http://127.0.0.1:{port}/{path}',
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with opener.open(req, timeout=60) as response:
            return json.load(response)

    argv = [args.binary, '-m', args.model, '--mmproj', args.mmproj, '--host', '127.0.0.1',
            '--port', str(port), '--no-ui', '--no-kvmem', '--parallel', '1', '-c', '8192',
            '-b', '1024', '-ub', '512', '-ngl', '99', '-fa', 'on', '--verbosity', '5',
            '--kv-dtype' if mode == 'q8_0' else '--sealkv', mode]
    env = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_', 'KVMEM_'))}
    log = args.out / f'{mode}.log'
    with log.open('wb') as output:
        process = subprocess.Popen(argv, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    if request('health'):
                        break
                except OSError:
                    time.sleep(0.15)
            else:
                raise RuntimeError(f'{mode} did not start, see {log}')
            if request('props')['kvmem']['enabled']:
                raise RuntimeError('expected native KV')
            if mode != 'q8_0' and not re.search(rf'SealKV \({mode}\) active on [1-9]',
                                                log.read_text(errors='replace')):
                raise RuntimeError(f'no active {mode} layers, see {log}')
            results = []
            for order in (('green', 'red', 'blue'), ('blue', 'green', 'red'), ('red', 'blue', 'green')):
                messages = []
                for color in order:
                    messages.append(dict(role='user', content=[
                        dict(type='image_url', image_url=dict(url=image_url(colors[color]))),
                        dict(type='text', text='What is the color of the latest image? Answer in one English word.'),
                    ]))
                    response = request('v1/chat/completions', dict(messages=messages, temperature=0, max_tokens=16,
                                       chat_template_kwargs={'enable_thinking': False}))
                    answer = response['choices'][0]['message']['content'].strip().lower().rstrip('.')
                    results.append(dict(expected=color, actual=answer, tokens=response['usage']['prompt_tokens']))
                    # Keep subsequent prompts identical even if a previous answer was wrong.
                    messages.append(dict(role='assistant', content=color.capitalize()))
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    (args.out / f'{mode}.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    score = sum(r['actual'] == r['expected'] for r in results)
    print(f'{mode} {score}/{len(results)}', flush=True)
    return score == len(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'model', 'mmproj', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    passed = [check(args, mode) for mode in ('q8_0', 'sk4v4', 'sk4v2', 'sk2v2')]
    if not all(passed):
        raise SystemExit('Wrong image selected, see per-mode results in ' + str(args.out))
