"""Exercise the EXL3 converter's tokenizer and DFlash/DFlash2 paths without model weights."""
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
script = ROOT / "tools" / "convert-exl3-to-gguf.py"
spec = importlib.util.spec_from_file_location("convert_exl3", script)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)

sys.path.insert(0, str(ROOT / "scripts"))
import model_health as health

EOM = "tokenizer.ggml.eom_token_id"


def write_safetensors(path: Path, tensors: dict):
    """Write a minimal valid safetensors file from {name: (dtype, shape, raw_bytes)}."""
    header = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(body)]}
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))


def read_gguf_summary(path: Path):
    """Parse GGUF header KVs and tensor directory without external dependencies."""
    scalar_fmts = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def read_str(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8")

    def read_val(f, vt):
        if vt in scalar_fmts:
            fmt = "<" + scalar_fmts[vt]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        if vt == 8:
            return read_str(f)
        if vt == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et == 8:
                return [read_str(f) for _ in range(cnt)]
            fmt = "<" + scalar_fmts[et]
            sz = struct.calcsize(fmt)
            return [struct.unpack(fmt, f.read(sz))[0] for _ in range(cnt)]
        raise ValueError(f"Unexpected GGUF value type {vt}")

    with path.open("rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3
        kvs = {}
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            kvs[k] = read_val(f, vt)
        tensors = {}
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            gtype, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, gtype, off)
        pos = f.tell()
        rem = pos % 32
        data_start = pos + ((32 - rem) if rem else 0)
        return kvs, tensors, data_start


def add_synthetic_exl3_linear(tensors: dict, prefix: str, k_dim: int, n_dim: int, hb: int, *, fill_seq: bool = False):
    kt, nt = k_dim // 16, n_dim // 16
    tile_bytes = 16 * hb
    if fill_seq:
        # Distinct byte per tile (i, j) so tile transpose can be asserted exactly
        raw = bytearray()
        for i in range(kt):
            for j in range(nt):
                raw.extend(bytes([(i * 17 + j * 31) & 0xFF]) * tile_bytes)
        trellis_bytes = bytes(raw)
    else:
        trellis_bytes = b"\x00" * (kt * nt * tile_bytes)
    tensors[f"{prefix}.trellis"] = ("I16", [kt, nt, 8 * hb], trellis_bytes)
    tensors[f"{prefix}.suh"] = ("F16", [k_dim], struct.pack("<H", 0x3C00) * k_dim)
    tensors[f"{prefix}.svh"] = ("F16", [n_dim], struct.pack("<H", 0x3C00) * n_dim)
    tensors[f"{prefix}.mul1"] = ("U8", [1], b"\x01")


class Exl3TokenizerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def reference(self, arch, eom, *, id_first=False):
        ref = converter.SimpleGGUFWriter(str(self.root / "ref.gguf"))
        if eom is not None and id_first:
            ref.add_uint32(EOM, eom)
        ref.add_array("tokenizer.ggml.tokens", converter.GGUF_TYPE_STRING,
                      ["a", "<|eom|>", "<|eot|>", "<|eom_id|>"])
        ref.add_uint32("tokenizer.ggml.eos_token_id", 0)
        ref.add_uint32("tokenizer.ggml.eot_token_id", 2)
        ref.add_string("tokenizer.chat_template", "{{ messages }}")
        if eom is not None and not id_first:
            ref.add_uint32(EOM, eom)
        ref.write()
        out = converter.SimpleGGUFWriter(str(self.root / "out.gguf"))
        converter.copy_tokenizer_kvs_from_ref_gguf(ref.path, out, arch=arch)
        return ref.kvs, out.kvs

    def test_muse_reference_omits_only_thought_separator_in_either_order(self):
        for first in (True, False):
            with self.subTest(id_first=first):
                original, actual = self.reference("muse-glimmer", 1, id_first=first)
                self.assertEqual(actual, [entry for entry in original if entry[0] != EOM])

    def test_other_references_remain_byte_identical(self):
        for arch, eom in [("llama", 1), ("muse-glimmer", 3), ("muse-glimmer", None)]:
            with self.subTest(arch=arch, eom=eom):
                original, actual = self.reference(arch, eom)
                self.assertEqual(actual, original)

    def test_direct_muse_tokenizer_keeps_end_of_turn(self):
        tokenizer = {"model": {"vocab": {"a": 0}},
                     "added_tokens": [{"id": 1, "content": "<|eom|>", "special": True},
                                      {"id": 2, "content": "<|eot|>", "special": True}]}
        (self.root / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
        out = converter.SimpleGGUFWriter(str(self.root / "direct.gguf"))
        converter.load_tokenizer_from_hf(str(self.root), {"model_type": "muse_glimmer_text"}, out)
        keys = {key for key, _, _ in out.kvs}
        self.assertIn("tokenizer.ggml.eot_token_id", keys)
        self.assertNotIn(EOM, keys)


class Exl3DFlashConverterTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _write_ref_target_gguf(self) -> Path:
        ref_path = self.root / "target-ref.gguf"
        ref = converter.SimpleGGUFWriter(str(ref_path))
        ref.add_string("general.architecture", "muse-glimmer")
        ref.add_array("tokenizer.ggml.tokens", converter.GGUF_TYPE_STRING, ["<bos>", "hi", "<|mask|>"])
        ref.add_uint32("tokenizer.ggml.bos_token_id", 0)
        ref.add_uint32("tokenizer.ggml.eos_token_id", 1)
        ref.write()
        return ref_path

    def _build_dflash2_dir(self, *, prefix_layers: bool = False, extra_plain: dict | None = None) -> Path:
        model_dir = self.root / "dflash2-exl3"
        model_dir.mkdir(exist_ok=True)
        h, ff, head_dim, n_heads, n_kv = 128, 256, 64, 2, 2
        rank, kernel, groups, vocab = 16, 2, 8, 3
        proj_out = 2 * kernel * groups
        cfg = {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": h,
            "intermediate_size": ff,
            "num_hidden_layers": 1,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0},
            "max_position_embeddings": 8192,
            "hidden_act": "silu",
            "is_causal": False,
            "use_sliding_window": True,
            "sliding_window": 2048,
            "layer_types": ["sliding_attention"],
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 2,
                "target_layer_ids": [1, 13],
                "conv_kernel_size": kernel,
                "conv_group_size": h // groups,
                "selector_rank": rank,
                "selector_top_k": 4,
            },
        }
        (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        lp = "model.layers.0" if prefix_layers else "layers.0"
        tensors = {}
        add_synthetic_exl3_linear(tensors, "fc", h * 2, h, hb=5, fill_seq=True)  # 2.5 bpw (TRL2_5)
        add_synthetic_exl3_linear(tensors, f"{lp}.self_attn.q_proj", h, n_heads * head_dim, hb=6)  # 3 bpw
        add_synthetic_exl3_linear(tensors, f"{lp}.self_attn.k_proj", h, n_kv * head_dim, hb=10)    # 5 bpw
        add_synthetic_exl3_linear(tensors, f"{lp}.self_attn.v_proj", h, n_kv * head_dim, hb=10)
        add_synthetic_exl3_linear(tensors, f"{lp}.self_attn.o_proj", n_heads * head_dim, h, hb=5)
        add_synthetic_exl3_linear(tensors, f"{lp}.mlp.gate_proj", h, ff, hb=5)
        add_synthetic_exl3_linear(tensors, f"{lp}.mlp.up_proj", h, ff, hb=5)
        add_synthetic_exl3_linear(tensors, f"{lp}.mlp.down_proj", ff, h, hb=5)

        bf16_one = struct.pack("<H", 0x3F80)
        f16_one = struct.pack("<H", 0x3C00)
        f32_one = struct.pack("<f", 1.0)
        tensors["hidden_norm.weight"] = ("BF16", [h], bf16_one * h)
        tensors["norm.weight"] = ("BF16", [h], bf16_one * h)
        tensors["candidate_selector.hidden_projection.weight"] = ("F16", [rank, h], f16_one * (rank * h))
        tensors["candidate_selector.predecessor_codebook"] = ("BF16", [vocab, rank], bf16_one * (vocab * rank))
        tensors["candidate_selector.successor_codebook"] = ("BF16", [vocab, rank], bf16_one * (vocab * rank))
        tensors[f"{lp}.input_layernorm.weight"] = ("BF16", [h], bf16_one * h)
        tensors[f"{lp}.post_attention_layernorm.weight"] = ("BF16", [h], bf16_one * h)
        tensors[f"{lp}.self_attn.q_norm.weight"] = ("BF16", [head_dim], bf16_one * head_dim)
        tensors[f"{lp}.self_attn.k_norm.weight"] = ("BF16", [head_dim], bf16_one * head_dim)
        tensors[f"{lp}.attention_conv.base_kernel"] = ("F32", [2, kernel, h], f32_one * (2 * kernel * h))
        tensors[f"{lp}.attention_conv.kernel_projection.weight"] = ("F16", [proj_out, h], f16_one * (proj_out * h))
        tensors[f"{lp}.mlp_conv.base_kernel"] = ("F32", [2, kernel, h], f32_one * (2 * kernel * h))
        tensors[f"{lp}.mlp_conv.kernel_projection.weight"] = ("F16", [proj_out, h], f16_one * (proj_out * h))
        if extra_plain:
            tensors.update(extra_plain)
        write_safetensors(model_dir / "model.safetensors", tensors)
        return model_dir

    def test_dflash2_exl3_conversion_metadata_tensors_and_health(self):
        model_dir = self._build_dflash2_dir()
        ref_gguf = self._write_ref_target_gguf()
        out_path = self.root / "out" / "dflash2-exl3.gguf"

        converter.convert(str(model_dir), str(out_path), ref_gguf=str(ref_gguf), name="Test-DFlash2-EXL3")

        kvs, tensors, data_start = read_gguf_summary(out_path)
        self.assertEqual(kvs["general.architecture"], "dflash")
        self.assertEqual(kvs["general.name"], "Test-DFlash2-EXL3")
        self.assertEqual(kvs["dflash.block_count"], 1)
        self.assertEqual(kvs["dflash.attention.causal"], False)
        self.assertEqual(kvs["dflash.hidden_activation"], "silu")
        self.assertEqual(kvs["dflash.block_size"], 16)
        self.assertEqual(kvs["dflash.conv_kernel_size"], 2)
        self.assertEqual(kvs["dflash.conv_group_size"], 16)
        self.assertEqual(kvs["dflash.selector_rank"], 16)
        self.assertEqual(kvs["dflash.selector_top_k"], 4)
        self.assertEqual(kvs["dflash.target_layers"], [2, 14])
        self.assertEqual(kvs["dflash.attention.sliding_window"], 2048)
        self.assertEqual(kvs["dflash.attention.sliding_window_pattern"], [True])
        self.assertEqual(kvs["tokenizer.ggml.mask_token_id"], 2)
        self.assertEqual(kvs["trellis.version"], 2)
        self.assertEqual(kvs["trellis.codebook"], converter.CB_EXL3_MUL1)
        self.assertEqual(kvs["trellis.desc.fc"], [1, 128, 1, 1, 128, 1, 0])

        # DFlash uses NeoX RoPE, so no trellis_pout tensors should be emitted
        self.assertFalse(any(name.endswith(".trellis_pout") for name in tensors))
        self.assertEqual(tensors["fc.weight"][:2], ([256, 128], converter.GGML_TYPE_TRL2_5))
        self.assertEqual(tensors["blk.0.attn_q.weight"][:2], ([128, 128], converter.GGML_TYPE_TRL1 + 2))
        self.assertEqual(tensors["blk.0.attn_k.weight"][:2], ([128, 128], converter.GGML_TYPE_TRL1 + 4))
        self.assertIn("enc.output_norm.weight", tensors)
        self.assertIn("output_norm.weight", tensors)
        self.assertIn("selector_hidden.weight", tensors)
        self.assertIn("selector_predecessor.weight", tensors)
        self.assertIn("selector_successor.weight", tensors)
        self.assertIn("blk.0.attn_conv_base", tensors)
        self.assertIn("blk.0.attn_conv_proj.weight", tensors)
        self.assertIn("blk.0.ffn_conv_base", tensors)
        self.assertIn("blk.0.ffn_conv_proj.weight", tensors)

        # Verify output-tile-major transpose on fc.weight (K=256 -> kt=16, N=128 -> nt=8, tile_bytes=80)
        kt, nt, tile_bytes = 16, 8, 16 * 5
        _, _, fc_off = tensors["fc.weight"]
        with out_path.open("rb") as f:
            f.seek(data_start + fc_off)
            fc_data = f.read(kt * nt * tile_bytes)
        for j in range(nt):
            for i in range(kt):
                off = (j * kt + i) * tile_bytes
                expected_byte = (i * 17 + j * 31) & 0xFF
                self.assertEqual(fc_data[off], expected_byte)

        # Verify model_health parses all converted DFlash2 EXL3 tensors cleanly as a DraftModel,
        # and blocks selecting a dflash draft GGUF directly as the main Model.
        as_main = health.Inspection(dict(Backend="llamacpp", Model=str(out_path)), self.root).run()
        self.assertEqual(as_main["status"], "blocked")
        self.assertFalse(as_main["can_start"])
        self.assertIn("gguf_directory", {c["code"] for c in as_main["checks"] if c["status"] == "pass"})
        self.assertIn("model_is_draft", {c["code"] for c in as_main["checks"] if c["status"] == "error"})
        target_gguf = self.root / "target-main.gguf"
        raw = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 1, 2))
        def _s(text):
            b = text.encode("utf-8")
            return struct.pack("<Q", len(b)) + b
        raw.extend(_s("general.architecture") + struct.pack("<I", 8) + _s("muse-glimmer"))
        raw.extend(_s("muse-glimmer.embedding_length") + struct.pack("<IQ", 10, 128))
        raw.extend(_s("blk.0.attn_q.weight") + struct.pack("<IQIQ", 1, 4, 0, 0))
        raw.extend(b"\0" * (-len(raw) % 32) + b"\0" * 16)
        target_gguf.write_bytes(bytes(raw))
        as_draft = health.Inspection(
            dict(Backend="llamacpp", Model=str(target_gguf), SpeculativeMode="dflash2", DraftModel=str(out_path)),
            self.root,
        ).run()
        self.assertEqual(as_draft["status"], "ready", as_draft)
        self.assertTrue(as_draft["can_start"])

    def test_dflash_v1_with_model_prefix_and_local_tokenizer(self):
        model_dir = self.root / "dflash1-exl3"
        model_dir.mkdir()
        h, ff, head_dim = 128, 256, 64
        cfg = {
            "architectures": ["DFlashDraftModel"],
            "model_type": "qwen3",
            "hidden_size": h,
            "intermediate_size": ff,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "dflash_config": {"block_size": 16, "mask_token_id": 1, "target_layer_ids": [0, 7]},
        }
        (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        tokenizer = {
            "model": {"vocab": {"a": 0, "<|mask|>": 1}},
            "added_tokens": [{"id": 1, "content": "<|mask|>", "special": True}],
        }
        (model_dir / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")

        tensors = {}
        add_synthetic_exl3_linear(tensors, "model.fc", h * 2, h, hb=6)
        for sub, k, n in (
            ("self_attn.q_proj", h, h), ("self_attn.k_proj", h, h),
            ("self_attn.v_proj", h, h), ("self_attn.o_proj", h, h),
            ("mlp.gate_proj", h, ff), ("mlp.up_proj", h, ff), ("mlp.down_proj", ff, h),
        ):
            add_synthetic_exl3_linear(tensors, f"model.layers.0.{sub}", k, n, hb=6)
        bf16_one = struct.pack("<H", 0x3F80)
        tensors["model.hidden_norm.weight"] = ("BF16", [h], bf16_one * h)
        tensors["model.norm.weight"] = ("BF16", [h], bf16_one * h)
        tensors["model.layers.0.input_layernorm.weight"] = ("BF16", [h], bf16_one * h)
        tensors["model.layers.0.post_attention_layernorm.weight"] = ("BF16", [h], bf16_one * h)
        write_safetensors(model_dir / "model.safetensors", tensors)

        out_path = self.root / "dflash1.gguf"
        converter.convert(str(model_dir), str(out_path))
        kvs, tensors_out, _ = read_gguf_summary(out_path)
        self.assertEqual(kvs["general.architecture"], "dflash")
        self.assertEqual(kvs["dflash.target_layers"], [1, 8])
        self.assertEqual(kvs["tokenizer.ggml.mask_token_id"], 1)
        self.assertNotIn("dflash.selector_rank", kvs)
        self.assertNotIn("selector_hidden.weight", tensors_out)

    def test_dflash_missing_tokenizer_requires_ref_gguf(self):
        model_dir = self._build_dflash2_dir()
        with self.assertRaises(FileNotFoundError):
            converter.convert(str(model_dir), str(self.root / "fail.gguf"))

    def test_dflash_rejects_unmapped_plain_tensor(self):
        model_dir = self._build_dflash2_dir(extra_plain={"unexpected.weight": ("F32", [4], b"\x00" * 16)})
        ref_gguf = self._write_ref_target_gguf()
        with self.assertRaises(ValueError):
            converter.convert(str(model_dir), str(self.root / "fail2.gguf"), ref_gguf=str(ref_gguf))


if __name__ == "__main__":
    unittest.main()
