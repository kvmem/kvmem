"""Create an isolated, pinned Radiance source tree and verify its patch series."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen
from patch_series import verified_patches


def unpack_archive(meta, work):
    # Codeberg's Git transport can time out while the same commit's archive
    # remains available. Use only the archive already pinned in upstream.json.
    base = meta['repository'].removesuffix('.git')
    url = f"{base}/archive/{meta['revision']}.tar.gz"
    print(f"Git fetch failed. Checking pinned archive {url}", flush=True)
    with tempfile.TemporaryFile() as data:
        digest = hashlib.sha256()
        with urlopen(url, timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                data.write(chunk)
        if digest.hexdigest() != meta['upstream_archive_sha256']:
            raise ValueError('Radiance source archive checksum differs from upstream.json')
        data.seek(0)
        with tarfile.open(fileobj=data, mode='r:gz') as archive:
            for member in archive:
                path = Path(member.name)
                if (not path.is_relative_to('radiance') or '..' in path.parts or
                        '.git' in path.parts or not (member.isfile() or member.isdir())):
                    raise ValueError(f'unexpected Radiance archive member {member.name}')
            archive.extractall(work, filter='data')


def prepare(dest, meta, specs, patches):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        work = Path(staging)
        source = work/'radiance'
        subprocess.run(['git', 'init', str(source)], check=True)

        def git(*args):
            subprocess.run(['git', '-C', str(source), *args], check=True)

        git('config', 'core.autocrlf', 'false')
        git('remote', 'add', 'origin', meta['repository'])
        # A missing public repository can return a credential challenge. A
        # noninteractive fetch lets the same pinned commit be tried elsewhere.
        remotes = ['origin']
        if meta.get('git_mirror'):
            remotes.append(meta['git_mirror'])
        for remote in remotes:
            result = subprocess.run(
                ['git', '-C', str(source), '-c', 'credential.interactive=false',
                 'fetch', '--no-tags', '--depth=1', remote, meta['revision']],
                env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'})
            if result.returncode == 0:
                # Never let a mirror's default branch or FETCH_HEAD pick the tree.
                git('checkout', '--detach', meta['revision'])
                from_archive = False
                break
        else:
            unpack_archive(meta, work)
            from_archive = True
        for patch in patches:
            git('apply', '--check', str(patch))
            git('apply', str(patch))

        # source_revision checks HEAD for Git trees and the full inventory for
        # both forms. Keep the incomplete Git directory out of an archive tree.
        if from_archive:
            (source/'.git').rename(work/'failed-fetch')
        files = {p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in source.rglob('*') if '.git' not in p.relative_to(source).parts and p.is_file()}
        manifest = {'revision': meta['revision'], 'patches': [s['sha256'] for s in specs], 'files': files}
        (source/'.radiance-source-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        source.rename(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination', type=Path, required=True)
    a = p.parse_args()
    meta, specs, patches = verified_patches()
    dest = a.destination.resolve()
    if dest.exists():
        p.error('destination already exists; choose a new directory to preserve local work')
    prepare(dest, meta, specs, patches)
    print(f"Prepared ABI{meta['abi']} source: {dest}")


if __name__ == '__main__':
    main()
