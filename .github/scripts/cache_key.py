#!/usr/bin/env python3
"""Compute deterministic per-backend CI cache keys without cross-backend invalidation."""
import argparse
import glob
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

BACKEND_SPECS = {
    'llamacpp-track-a': {
        'versions': ('llamacpp',),
        'track_a_only': True,
        'files': (
            'CMakeLists.txt',
            'kvmem/CMakeLists.txt',
        ),
    },
    'llamacpp-cuda': {
        'versions': ('llamacpp',),
        'files': (
            'CMakeLists.txt',
            'kvmem/CMakeLists.txt',
            'backends/patches/llamacpp*.patch',
            'backends/llamacpp/ggml/src/ggml-cuda/**',
        ),
    },
    'polystrata': {
        'versions': ('polystrata',),
        'files': (
            'kvmem/CMakeLists.txt',
            'backends/patches/polystrata*.patch',
        ),
    },
    'host-linux': {
        'versions': ('llamacpp',),
        'files': (
            'CMakeLists.txt',
            'kvmem/CMakeLists.txt',
            'backends/patches/llamacpp*.patch',
        ),
    },
    'ui-npm': {
        'versions': ('llamacpp',),
        'files': (
            'ui/package-lock.json',
            'backends/patches/llamacpp*.patch',
        ),
    },
}


def compute_key(target, root=ROOT):
    if target not in BACKEND_SPECS:
        raise ValueError(f'Unknown cache target: {target}')
    spec = BACKEND_SPECS[target]
    digest = hashlib.sha256()
    digest.update(f'target:{target}\n'.encode('utf-8'))

    versions_path = root / 'backends/versions.json'
    if spec['versions'] and versions_path.is_file():
        versions = json.loads(versions_path.read_text(encoding='utf-8'))
        for name in spec['versions']:
            entry = versions.get(name)
            if spec.get('track_a_only') and isinstance(entry, dict):
                entry = {
                    'base_commit': entry.get('base_commit'),
                    'track_a_tree': entry.get('track_a_tree'),
                    'patches': [p for p in entry.get('patches', []) if p.get('track') == 'A'],
                }
            payload = json.dumps(entry, sort_keys=True, separators=(',', ':'))
            digest.update(f'version:{name}:{payload}\n'.encode('utf-8'))

    seen = set()
    for pattern in spec['files']:
        for match in sorted(glob.glob(str(root / pattern), recursive=True)):
            path = Path(match)
            if not path.is_file():
                continue
            rel = path.resolve().relative_to(root.resolve()).as_posix()
            if rel in seen:
                continue
            seen.add(rel)
            digest.update(f'file:{rel}\n'.encode('utf-8'))
            digest.update(path.read_bytes())
            digest.update(b'\n')
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', required=True, choices=sorted(BACKEND_SPECS))
    args = parser.parse_args()
    key = compute_key(args.target)
    output_path = os.environ.get('GITHUB_OUTPUT')
    if output_path:
        with open(output_path, 'a', encoding='utf-8') as out:
            out.write(f'key={key}\n')
    print(key)


if __name__ == '__main__':
    main()
