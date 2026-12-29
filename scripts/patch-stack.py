#!/usr/bin/env python3
"""Audit KVMem backend patch stacks, Track A/B isolation, and orphan patches."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def _load_prepare():
    spec = importlib.util.spec_from_file_location(
        'prepare_backends', ROOT / 'scripts/prepare-backends.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _collect_patch_names(obj, out):
    if isinstance(obj, str) and obj.endswith('.patch'):
        out.add(Path(obj).name)
    elif isinstance(obj, dict):
        for val in obj.values():
            _collect_patch_names(val, out)
    elif isinstance(obj, list):
        for val in obj:
            _collect_patch_names(val, out)


def audit(root=ROOT):
    prepare = _load_prepare()
    prepare.ROOT = root
    versions = json.loads((root / 'backends/versions.json').read_text(encoding='utf-8'))
    errors = []
    report = {'schema_version': versions.get('schema_version', 1), 'backends': {}, 'orphans': []}

    active_patches = set()
    _collect_patch_names(versions, active_patches)
    radiance_manifest = root / 'backends/radiance/upstream.json'
    if radiance_manifest.is_file():
        _collect_patch_names(json.loads(radiance_manifest.read_text(encoding='utf-8')), active_patches)

    for name, entry in versions.items():
        if not isinstance(entry, dict) or 'patches' not in entry:
            continue
        try:
            patches = prepare.patch_series(name, entry, track='all')
        except RuntimeError as exc:
            errors.append(str(exc))
            patches = entry.get('patches', [])
        track_a = [p for p in patches if p.get('track') == 'A']
        track_b = [p for p in patches if p.get('track') == 'B']
        untracked = [p for p in patches if p.get('track') not in ('A', 'B')]
        total_kb = round(sum((root / p['path']).stat().st_size for p in patches if (root / p['path']).is_file()) / 1024, 1)
        report['backends'][name] = {
            'tier': entry.get('tier', 'unclassified'),
            'total_patches': len(patches),
            'track_a': len(track_a),
            'track_b': len(track_b),
            'untracked': len(untracked),
            'total_kb': total_kb,
            'has_track_a_tree': 'track_a_tree' in entry,
        }

    patch_dir = root / 'backends/patches'
    if patch_dir.is_dir():
        on_disk = {p.name for p in patch_dir.glob('*.patch')}
        orphans = sorted(on_disk - active_patches)
        report['orphans'] = orphans
        if orphans:
            errors.append(f'{len(orphans)} unreferenced orphan patch(es) in backends/patches/: {orphans[:5]}')

    report['errors'] = errors
    report['ok'] = not errors
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true', help='run full Track A/B and orphan patch audit')
    parser.add_argument('--json', action='store_true', help='emit machine-readable JSON report')
    args = parser.parse_args()
    result = audit()
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"KVMem Patch Stack Audit (schema v{result['schema_version']}):")
        for name, info in result['backends'].items():
            print(f"  - {name:12s} [{info['tier']:10s}] total={info['total_patches']:2d} "
                  f"(Track A={info['track_a']:2d}, Track B={info['track_b']:2d}, legacy={info['untracked']:2d}) "
                  f"size={info['total_kb']:.1f} KB")
        print(f"  - Orphan patches in backends/patches/: {len(result['orphans'])}")
        if result['errors']:
            for err in result['errors']:
                print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(0 if result['ok'] else 1)


if __name__ == '__main__':
    main()
