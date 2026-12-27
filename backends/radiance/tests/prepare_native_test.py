import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import prepare_native


class PrepareNativeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root/'source'
        self.origin = self.root/'origin'
        self.meta = {'repository': str(self.origin), 'revision': '0' * 40}
        self.diff = self.root/'test.patch'
        self.diff.write_bytes(b'--- a/unit.cpp\n+++ b/unit.cpp\n@@ -1 +1 @@\n-before\n+after\n')
        self.specs = [{'sha256': hashlib.sha256(self.diff.read_bytes()).hexdigest()}]

    def prepare(self):
        prepare_native.prepare(self.dest, self.meta, self.specs, [self.diff])
        self.assertEqual((self.dest/'unit.cpp').read_bytes(), b'after\n')
        manifest = json.loads((self.dest/'.radiance-source-manifest.json').read_text())
        self.assertEqual(manifest['files'], {'unit.cpp': hashlib.sha256(b'after\n').hexdigest()})
        self.assertEqual(manifest['revision'], self.meta['revision'])
        self.assertEqual(manifest['patches'], [self.specs[0]['sha256']])

    def make_origin(self):
        def git(*args):
            return subprocess.check_output(['git', '-C', str(self.origin), *args], text=True).strip()

        self.origin.mkdir()
        git('init', '-q')
        git('config', 'core.autocrlf', 'false')
        (self.origin/'unit.cpp').write_bytes(b'before\n')
        git('add', 'unit.cpp')
        git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
            '-c', 'commit.gpgsign=false', 'commit', '-qm', 'fixture')
        self.meta['revision'] = git('rev-parse', 'HEAD')

    def test_git_checkout_preserves_head_without_downloading_archive(self):
        self.make_origin()
        self.meta['git_mirror'] = str(self.root/'unused')
        with patch.object(prepare_native, 'urlopen') as download:
            self.prepare()
            download.assert_not_called()
        self.assertTrue((self.dest/'.git').is_dir())

    def test_unavailable_origin_uses_pinned_commit_not_mirror_tip(self):
        self.make_origin()
        (self.origin/'unit.cpp').write_bytes(b'unrelated later change\n')
        subprocess.run(['git', '-C', str(self.origin), '-c', 'user.name=Test',
                        '-c', 'user.email=test@example.invalid', '-c', 'commit.gpgsign=false',
                        'commit', '-qam', 'later'], check=True)
        self.meta.update(repository=str(self.root/'missing'), git_mirror=str(self.origin))
        with patch.object(prepare_native, 'urlopen') as download:
            self.prepare()
            download.assert_not_called()
        head = subprocess.check_output(['git', '-C', str(self.dest), 'rev-parse', 'HEAD'],
                                       text=True).strip()
        self.assertEqual(head, self.meta['revision'])

    def archive(self, name='radiance/unit.cpp'):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode='w:gz') as data:
            info = tarfile.TarInfo(name)
            info.size = len(b'before\n')
            data.addfile(info, io.BytesIO(b'before\n'))
        self.meta['upstream_archive_sha256'] = hashlib.sha256(buf.getvalue()).hexdigest()
        buf.seek(0)
        return buf

    def test_failed_fetch_uses_verified_archive_and_applies_patch(self):
        self.meta['git_mirror'] = str(self.root/'missing-mirror')
        with patch.object(prepare_native, 'urlopen', return_value=self.archive()):
            self.prepare()
        self.assertFalse((self.dest/'.git').exists())

    def test_bad_patch_still_fails_after_download(self):
        self.diff.write_bytes(b'not a patch')
        with patch.object(prepare_native, 'urlopen', return_value=self.archive()):
            with self.assertRaises(subprocess.CalledProcessError):
                self.prepare()
        self.assertFalse(self.dest.exists())

    def test_wrong_digest_or_unsafe_path_never_publishes_source(self):
        for name in ('radiance/unit.cpp', 'radiance/../unexpected', 'radiance/.git/config'):
            with self.subTest(name=name):
                data = self.archive(name)
                if name == 'radiance/unit.cpp':
                    self.meta['upstream_archive_sha256'] = '0' * 64
                with patch.object(prepare_native, 'urlopen', return_value=data):
                    with self.assertRaises(ValueError):
                        self.prepare()
                self.assertFalse(self.dest.exists())


if __name__ == '__main__':
    unittest.main()
