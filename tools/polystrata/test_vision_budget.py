"""Unit tests for Layer 1 GGUF vision VRAM estimation wired into tools/polystrata/server.py."""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

WRAPPER_DIR = Path(__file__).resolve().parent
if str(WRAPPER_DIR) not in sys.path:
    sys.path.insert(0, str(WRAPPER_DIR))

import server as wrapper  # noqa: E402


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_qwen_gguf(path: Path, matrix_type: int, *, layers: int = 12, width: int = 1024,
                     heads: int = 16, ffn: int = 4096, patch: int = 16, merge: int = 2,
                     out_dim: int = 2048, merger_hidden: int = 4096) -> Path:
    kv = [
        ("general.architecture", 8, "clip"),
        ("clip.has_vision_encoder", 7, True),
        ("clip.projector_type", 8, "qwen3vl_merger"),
        ("clip.vision.block_count", 4, layers),
        ("clip.vision.embedding_length", 4, width),
        ("clip.vision.attention.head_count", 4, heads),
        ("clip.vision.feed_forward_length", 4, ffn),
        ("clip.vision.patch_size", 4, patch),
        ("clip.vision.spatial_merge_size", 4, merge),
        ("clip.vision.projection_dim", 4, out_dim),
    ]
    tensors = [
        ("v.patch_embd.weight", (patch, patch, 3, width), matrix_type),
        ("v.patch_embd.weight.1", (patch, patch, 3, width), matrix_type),
        ("v.patch_embd.bias", (width,), 0),
        ("v.position_embd.weight", (width, 1024), 0),
        ("v.post_ln.weight", (width,), 0),
        ("v.post_ln.bias", (width,), 0),
        ("mm.0.weight", (width * merge * merge, merger_hidden), matrix_type),
        ("mm.0.bias", (merger_hidden,), 0),
        ("mm.2.weight", (merger_hidden, out_dim), matrix_type),
        ("mm.2.bias", (out_dim,), 0),
    ]
    for il in range(layers):
        p = f"v.blk.{il}."
        tensors += [
            (p + "ln1.weight", (width,), 0),
            (p + "ln1.bias", (width,), 0),
            (p + "ln2.weight", (width,), 0),
            (p + "ln2.bias", (width,), 0),
            (p + "attn_qkv.weight", (width, 3 * width), matrix_type),
            (p + "attn_qkv.bias", (3 * width,), 0),
            (p + "attn_out.weight", (width, width), matrix_type),
            (p + "attn_out.bias", (width,), 0),
            (p + "ffn_up.weight", (width, ffn), matrix_type),
            (p + "ffn_up.bias", (ffn,), 0),
            (p + "ffn_down.weight", (ffn, width), matrix_type),
            (p + "ffn_down.bias", (width,), 0),
        ]
    buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv)))
    for k, vt, val in kv:
        buf += _pack_str(k) + struct.pack("<I", vt)
        if vt == 8:
            buf += _pack_str(val)
        elif vt == 7:
            buf += struct.pack("<?", val)
        elif vt == 4:
            buf += struct.pack("<I", val)
    for idx, (name, ne, tt) in enumerate(tensors):
        buf += _pack_str(name) + struct.pack("<I", len(ne))
        buf += struct.pack("<" + "Q" * len(ne), *ne)
        buf += struct.pack("<IQ", tt, idx * 64)
    path.write_bytes(bytes(buf))
    return path


class WrapperVisionBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_default_vision_elastic_mib_uses_gguf_header_and_handles_quants(self):
        f16 = _write_qwen_gguf(self.root / "qwen_f16.gguf", 1)
        q4_0 = _write_qwen_gguf(self.root / "qwen_q4_0.gguf", 2)
        f32 = _write_qwen_gguf(self.root / "qwen_f32.gguf", 0)
        q8_0 = _write_qwen_gguf(self.root / "qwen_q8_0.gguf", 8)

        mib_f16 = wrapper.default_vision_elastic_mib(f16, 1024)
        mib_q4 = wrapper.default_vision_elastic_mib(q4_0, 1024)
        mib_f32 = wrapper.default_vision_elastic_mib(f32, 1024)
        mib_q8 = wrapper.default_vision_elastic_mib(q8_0, 1024)

        self.assertEqual(mib_f16 % 64, 0)
        # Q4_0 and F32 expand/shrink to 16-bit in VitGpu -> identical estimate to F16
        self.assertEqual(mib_q4, mib_f16)
        self.assertEqual(mib_f32, mib_f16)
        # Compact Q8_0 saves VRAM vs F16
        self.assertLess(mib_q8, mib_f16)
        # Distinct from tiny-file fallback (1536) because synthetic header describes ~180M params
        self.assertNotEqual(mib_f16, 1536)

        # Fallback on non-GGUF fixture returns exact legacy curve value (1536)
        fixture = self.root / "fixture.gguf"
        fixture.write_bytes(b"fixture")
        self.assertEqual(wrapper.default_vision_elastic_mib(fixture, 1024), 1536)

    def test_dry_run_sets_elastic_mib_auto_unless_explicit_override(self):
        source = self.root / "source"
        (source / "serve").mkdir(parents=True)
        tok = self.root / "tok"
        tok.mkdir()
        for p in (
            self.root / "worker.exe", self.root / "model.gguf", self.root / "vision.exe",
            source / "serve/server.py", source / "serve/kvmem.py",
            *(tok / n for n in ("vocab.json", "merges.txt", "tokenizer.json", "token_type.json", "chat_template.jinja")),
        ):
            p.touch()
        mmproj = _write_qwen_gguf(self.root / "mmproj.gguf", 1)
        expected = wrapper.default_vision_elastic_mib(mmproj, 1024)

        cmd = [
            sys.executable, str(WRAPPER_DIR / "server.py"), "--dry-run",
            "--source", str(source), "--worker", str(self.root / "worker.exe"),
            "--model", str(self.root / "model.gguf"), "--tokenizer", str(tok),
            "--gpu", "GPU-12345678", "--context", "16384", "--budget", "4096", "--reserve", "8192",
            "--vision-worker", str(self.root / "vision.exe"), "--mmproj", str(mmproj),
            "--vision-device", "gpu", "--vision-elastic",
        ]
        env = dict(os.environ)
        env.pop("STRATA_API_KEY", None)
        kwargs = {"capture_output": True, "text": True, "env": env}
        if os.name == "nt":
            kwargs["creationflags"] = 0x08000000

        auto_run = subprocess.run(cmd, **kwargs)
        self.assertEqual(auto_run.returncode, 0, auto_run.stderr)
        auto_cfg = json.loads(auto_run.stdout)["vision"]
        self.assertEqual(auto_cfg["elastic_mib"], expected)
        self.assertIs(auto_cfg.get("elastic_mib_auto"), True)

        exp_run = subprocess.run(cmd + ["--vision-elastic-mib", "2560"], **kwargs)
        self.assertEqual(exp_run.returncode, 0, exp_run.stderr)
        exp_cfg = json.loads(exp_run.stdout)["vision"]
        self.assertEqual(exp_cfg["elastic_mib"], 2560)
        self.assertNotIn("elastic_mib_auto", exp_cfg)

    def test_exact_production_geometries_and_packaged_reader_room_discovery(self):
        # Exact Qwen4-35B-A3B mmproj-F16 geometry -> 1600 / 1792 / 3648 MiB
        qwen4 = _write_qwen_gguf(
            self.root / "qwen4_exact_f16.gguf", 1,
            layers=27, width=1152, heads=16, ffn=4304, patch=16, merge=2,
            out_dim=2048, merger_hidden=4608,
        )
        self.assertEqual(wrapper.default_vision_elastic_mib(qwen4, 1024), 1600)
        self.assertEqual(wrapper.default_vision_elastic_mib(qwen4, 4096), 1792)
        self.assertEqual(wrapper.default_vision_elastic_mib(qwen4, 16384), 3648)

        # Packaged bundle layout: backends/polystrata/strata_control/reader_room.py (no terminal/ subdir)
        # must resolve cleanly when default_vision_elastic_mib is called WITHOUT source=.
        repo_reader_room = (
            Path(__file__).resolve().parents[2]
            / "backends" / "polystrata" / "terminal" / "strata_control" / "reader_room.py"
        )
        pkg_root = self.root / "packaged_bundle"
        pkg_rr = pkg_root / "backends" / "polystrata" / "strata_control" / "reader_room.py"
        pkg_rr.parent.mkdir(parents=True)
        shutil.copy2(repo_reader_room, pkg_rr)
        fake_wrapper_file = pkg_root / "tools" / "polystrata" / "server.py"
        fake_wrapper_file.parent.mkdir(parents=True)
        fake_wrapper_file.touch()

        saved_cache = dict(wrapper._READER_ROOM_CACHE)
        try:
            wrapper._READER_ROOM_CACHE.clear()
            with mock.patch.object(wrapper, "__file__", str(fake_wrapper_file)):
                self.assertEqual(wrapper.default_vision_elastic_mib(qwen4, 1024), 1600)

            # Also verify source=<repo>/backends/polystrata (having terminal/strata_control/reader_room.py)
            wrapper._READER_ROOM_CACHE.clear()
            src_with_terminal = self.root / "src_terminal_layout"
            src_rr = src_with_terminal / "terminal" / "strata_control" / "reader_room.py"
            src_rr.parent.mkdir(parents=True)
            shutil.copy2(repo_reader_room, src_rr)
            self.assertEqual(wrapper.default_vision_elastic_mib(qwen4, 1024, source=src_with_terminal), 1600)
        finally:
            wrapper._READER_ROOM_CACHE.clear()
            wrapper._READER_ROOM_CACHE.update(saved_cache)

        # Optional caller-supplied real mmproj smoke check (never hardcoded local paths)
        env_mmproj = os.environ.get("KVMEM_TEST_MMPROJ")
        if env_mmproj and os.path.isfile(env_mmproj):
            got = wrapper.default_vision_elastic_mib(Path(env_mmproj), 1024)
            self.assertIsInstance(got, int)
            self.assertEqual(got % 64, 0)


if __name__ == "__main__":
    unittest.main()
