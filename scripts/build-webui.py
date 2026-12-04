#!/usr/bin/env python3
"""Build the lightweight or full UI from pinned llama.cpp sources."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def node_command(name, platform=None):
    return name + '.cmd' if (platform or os.name) == 'nt' else name


def prepare_workspace(directory, root, full_ui):
    directory, root = directory.resolve(), root.resolve()
    if directory == root or directory in root.parents:
        raise ValueError('--build-dir must not be the repository or one of its parents')
    for name in ('backends', 'kvmem', 'src', 'tools', 'scripts', 'tests', 'ui', '.git'):
        source = root / name
        if directory == source or source in directory.parents:
            raise ValueError('--build-dir must not be inside source directories')
    # Separate modes: a full build never reuses lightweight routes or config.
    work = directory / ('full' if full_ui else 'lightweight')
    if work.is_symlink() or (work.exists() and work.resolve().parent != directory):
        raise ValueError('UI work directory must not be a link outside --build-dir')
    marker = work / '.kvmem-ui-workspace'
    if work.exists() and any(work.iterdir()) and not marker.is_file():
        raise ValueError(f'Refusing to overwrite unowned work directory: {work}')
    work.mkdir(parents=True, exist_ok=True)
    marker.write_text('kvmem-webui-v1\n', encoding='utf-8')
    return work


def remove_generated_directory(path, work):
    target = path.resolve()
    if target == work.resolve() or work.resolve() not in target.parents:
        raise ValueError(f'Refusing to remove directory outside UI workspace: {path}')
    if path.exists():
        shutil.rmtree(path)


def copy_monitor(output):
    """Keep static monitoring assets identical for both serving backends."""
    source = ROOT / 'ui/monitor'
    shutil.copytree(source, output / 'monitor', dirs_exist_ok=True)
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(source.iterdir()) if p.is_file()}
    (output / 'monitor-build.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


def validate_icons(output):
    from urllib.parse import unquote, urlsplit
    class Icons(HTMLParser):
        def handle_starttag(self, tag, attrs):
            attributes = dict(attrs)
            if tag != 'link' or not {'icon', 'apple-touch-icon'}.intersection(attributes.get('rel', '').split()):
                return
            target = urlsplit(attributes.get('href', ''))
            if target.scheme or target.netloc:
                return
            if not (output / unquote(target.path).lstrip('/')).is_file():
                raise ValueError('Built UI references a missing icon: ' + target.path)
    Icons().feed((output / 'index.html').read_text(encoding='utf-8'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build-dir', type=Path, default=ROOT / 'build-ui')
    ap.add_argument('--output', type=Path, default=ROOT / 'build/share/kvmem/ui')
    ap.add_argument('--full-ui', action='store_true',
                    help='build the complete upstream UI instead of the lightweight entry points')
    # 中文：--full-ui 构建完整上游 UI（含 PWA/manifest）；默认仅构建轻量级入口页面
    ap.add_argument('--monitor-only', action='store_true',
                    help='copy the monitor into an existing built UI; no Node.js required')
    args = ap.parse_args()
    if args.monitor_only:
        if args.full_ui:
            ap.error('--monitor-only cannot be combined with --full-ui')
        if not (args.output / 'index.html').is_file():
            ap.error('--monitor-only requires an existing built UI with index.html')
        copy_monitor(args.output)
        print(args.output.resolve() / 'monitor')
        return
    work = prepare_workspace(args.build_dir, ROOT, args.full_ui)
    subprocess.run([sys.executable, str(ROOT / 'scripts/prepare-backends.py'),
                    '--backend', 'llamacpp'], check=True)
    backend = ROOT / 'backends/llamacpp'
    versions = json.loads((ROOT / 'backends/versions.json').read_text(encoding='utf-8'))
    pin = versions['llamacpp']['base_commit']
    # Copy prepared sources: git archive of the parent omits submodules and their patches.
    monorepo_ui = backend / 'ui'
    if (monorepo_ui / 'apps/chat/package.json').is_file():
        shutil.copytree(monorepo_ui, work, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('node_modules', 'dist', '.svelte-kit', '.git'))
        app_dir = work / 'apps/chat'
    else:
        shutil.copytree(backend / 'tools/ui', work, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('node_modules', 'dist', '.svelte-kit', '.git'))
        app_dir = work
    if not args.full_ui:
        remove_generated_directory(app_dir / 'src/routes', work)
        shutil.copytree(ROOT / 'ui/lightweight', app_dir / 'src/routes')
        # The lightweight entry uses upstream components without the full application's lifecycle.
        config = (app_dir / 'vite.config.ts').read_text(encoding='utf-8')
        config = config.replace('\t\t\tSvelteKitPWA(SVELTEKIT_PWA_OPTIONS),', '')
        config = config.replace('\t\t\tpwaManifestPlugin(),', '')
        (app_dir / 'vite.config.ts').write_text(config, encoding='utf-8')
        app_html = app_dir / 'src/app.html'
        if app_html.is_file():
            app_html.write_text(
                '\n'.join(line for line in app_html.read_text(encoding='utf-8').splitlines()
                          if 'rel="manifest"' not in line) + '\n',
                encoding='utf-8',
            )
        for path in (app_dir / 'src/lib/constants').glob('*.ts'):
            text = path.read_text(encoding='utf-8')
            if 'export const STORAGE_APP_NAME =' in text:
                import re
                path.write_text(re.sub(r"export const STORAGE_APP_NAME = .*;", "export const STORAGE_APP_NAME = 'kvmem-chat';", text), encoding='utf-8')
        hook = app_dir / 'src/lib/hooks/use-keyboard-shortcuts.svelte.ts'
        if hook.is_file():
            hook.write_text(hook.read_text(encoding='utf-8').replace("page.route.id === '/(chat)'", "(page.route.id as string | null) === '/(chat)'"), encoding='utf-8')
        # The lightweight entry only generates the `/` route, so full-app route
        # ids no longer exist in SvelteKit's generated RouteId union.
        store = app_dir / 'src/lib/stores/ui.svelte.ts'
        if store.is_file():
            store.write_text(store.read_text(encoding='utf-8').replace(
                'page.route.id === MODELS_ROUTE_ID',
                '(page.route.id as string | null) === MODELS_ROUTE_ID'), encoding='utf-8')
        routes_const = app_dir / 'src/lib/constants/routes.constants.ts'
        if routes_const.is_file():
            rt = routes_const.read_text(encoding='utf-8')
            for old_route in ("'/(chat)/chat/[id]'", "'/models'", "'/search'", "'/settings'", "'/(chat)'"):
                rt = rt.replace(old_route, "'/'")
            routes_const.write_text(rt, encoding='utf-8')
        router_svc = app_dir / 'src/lib/services/router.service.ts'
        if router_svc.is_file():
            router_svc.write_text(
                router_svc.read_text(encoding='utf-8').replace(
                    'return resolve(ROUTES.CHAT, { id });',
                    'void id;\n\t\treturn resolve(ROUTES.START);',
                ),
                encoding='utf-8',
            )
        tsconfig = app_dir / 'tsconfig.json'
        tsconfig.write_text('\n'.join(line for line in tsconfig.read_text(encoding='utf-8').splitlines()
                                      if '"tests/' not in line and '".storybook/' not in line and 'tests/stories/' not in line), encoding='utf-8')
    lock_hash = hashlib.sha256((app_dir / 'package-lock.json').read_bytes()).hexdigest()
    stamp = app_dir / '.installed-lock'
    if not (app_dir / 'node_modules').is_dir() or not stamp.is_file() or stamp.read_text() != lock_hash:
        # npm.cmd / npx.cmd resolves the batch wrapper on Windows (plain 'npm' only works in a shell/POSIX).
        # 中文：Windows 上必须用 npm.cmd/npx.cmd 才能解析批处理包装器（裸 'npm' 仅适用于 POSIX shell）
        subprocess.run([node_command('npm'), 'ci', '--no-audit', '--no-fund'], cwd=app_dir, check=True)
        stamp.write_text(lock_hash)
    subprocess.run([node_command('npx'), 'svelte-kit', 'sync'], cwd=app_dir, check=True)
    subprocess.run([node_command('npx'), 'svelte-check', '--threshold', 'error'], cwd=app_dir, check=True)
    if not args.full_ui:
        # The lightweight build disables the PWA plugin but keeps app.html's
        # favicon/touch-icon links. Generate those pinned upstream static assets.
        subprocess.run([node_command('npm'), 'run', 'build-pwa-assets'], cwd=app_dir, check=True)
    command = [node_command('npm'), 'run', 'build'] if args.full_ui else [node_command('npx'), 'vite', 'build']
    subprocess.run(command, cwd=app_dir, check=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(app_dir / 'dist', output, dirs_exist_ok=True)
    validate_icons(output)
    shutil.copy2(ROOT / 'backends/llamacpp/LICENSE', output / 'llama.cpp-LICENSE')
    copy_monitor(output)
    shutil.copy2(ROOT/'ui/monitor/history-export.html', output/'history-export.html')
    if args.full_ui:
        # Full UI: hash upstream src/lib entry files so the manifest records whether the page is genuinely upstream-built.
        # 中文：full-ui 模式下对上游 src/lib 的 TS 入口文件做哈希，写入 manifest 以证明产物非轻量构建
        entry_files = {p.relative_to(app_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((app_dir / 'src').rglob('*')) if p.is_file()}
        mode = 'full-ui'
    else:
        entry_files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((ROOT / 'ui/lightweight').iterdir()) if p.is_file()}
        mode = 'lightweight'
    manifest = {'llama_commit': pin, 'backend_sources': versions['llamacpp'],
                'mode': mode, 'console_chat_protocol': None if args.full_ui else 1, 'entry_files': entry_files}
    (output / 'ui-build.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(output)

if __name__ == '__main__':
    main()
