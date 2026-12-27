import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('builder', Path(__file__).resolve().parents[1] / 'scripts/build-webui.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

class BuilderTest(unittest.TestCase):
    def test_built_icons_must_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / 'index.html').write_text('<link rel="icon" href="./favicon.svg"><link rel="apple-touch-icon" href="touch.png">')
            with self.assertRaisesRegex(ValueError, 'missing icon'): builder.validate_icons(output)
            (output / 'favicon.svg').write_text('<svg/>')
            with self.assertRaisesRegex(ValueError, 'touch.png'): builder.validate_icons(output)
            (output / 'touch.png').write_bytes(b'fixture')
            builder.validate_icons(output)

    def test_monitor_packaging_preserves_chat_and_includes_licenses(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / 'index.html').write_text('existing chat')
            builder.copy_monitor(output)
            self.assertEqual((output / 'index.html').read_text(), 'existing chat')
            for name in ('index.html', 'monitor.js', 'monitor.css', 'launcher.js', 'launcher.css', 'i18n.js', 'Strata-LICENSE.txt',
                         'Outfit-OFL.txt', 'outfit-latin-wght.woff2', 'logs.js', 'logs.css', 'skydive.js', 'skydive.css'):
                self.assertTrue((output / 'monitor' / name).is_file())
            self.assertTrue((output / 'monitor-build.json').is_file())

    def test_platform_commands(self):
        self.assertEqual(builder.node_command('npm', 'posix'), 'npm')
        self.assertEqual(builder.node_command('npx', 'posix'), 'npx')
        self.assertEqual(builder.node_command('npm', 'nt'), 'npm.cmd')
        self.assertEqual(builder.node_command('npx', 'nt'), 'npx.cmd')

    def test_protect_sources_and_unowned_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            root.mkdir()
            sentinel = root / 'keep.txt'
            sentinel.write_text('keep')
            for path in [root, root.parent, root / 'backends/llamacpp/tools/ui',
                         root / 'backends/ninfer', root / 'kvmem/include', root / 'scripts/cache']:
                with self.assertRaises(ValueError):
                    builder.prepare_workspace(path, root, True)
            unowned = root / 'build-ui/full'
            unowned.mkdir(parents=True)
            (unowned / 'keep.txt').write_text('keep')
            with self.assertRaises(ValueError):
                builder.prepare_workspace(unowned.parent, root, True)
            self.assertEqual(sentinel.read_text(), 'keep')
            self.assertEqual((unowned / 'keep.txt').read_text(), 'keep')

    def test_modes_do_not_share_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            root.mkdir()
            a = builder.prepare_workspace(root / 'build-ui', root, False)
            b = builder.prepare_workspace(root / 'build-ui', root, True)
            self.assertNotEqual(a, b)
            (a / 'light-only.txt').write_text('keep')
            self.assertFalse((b / 'light-only.txt').exists())
            self.assertEqual(builder.prepare_workspace(root / 'build-ui', root, False), a)
            with self.assertRaises(ValueError):
                builder.remove_generated_directory(root, a)
            with self.assertRaises(ValueError):
                builder.remove_generated_directory(a, a)

if __name__ == '__main__':
    unittest.main()
