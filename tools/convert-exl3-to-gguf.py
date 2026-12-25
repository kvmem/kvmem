#!/usr/bin/env python3
"""
Zero-recompute ExLlamaV3 (EXL3) safetensors -> GGUF (GGML_TYPE_TRL1..8, incl. 1.5/2.5/3.5) converter
for kvmem's llama.cpp backend.

No re-quantization is performed for linear layers: EXL3 trellis tiles (K/16, N/16, 8*hb) int16 are
tile-transposed directly into output-tile-major (N/16, K/16, 8*hb) int16 tiles
with fused 128-point Hadamard descriptors and EXL3 codebook metadata.

Supports:
  - MuseGlimmerForConditionalGeneration (muse-glimmer)
  - LlamaForCausalLM / Qwen2ForCausalLM / Qwen3ForCausalLM (llama / qwen2 / qwen3)
  - DFlashDraftModel / DFlash2DraftModel (dflash)
  - Bitrates: 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8 bpw (TRL1..TRL8 + TRL1_5/2_5/3_5)
  - Codebooks: mul1 (1), mcg (2), 3inst (3)
  - Quantized token embeddings (-eb / ngram_codec) decoded to BF16 token_embd.weight
  - Zero external dependencies (uses numpy when available for faster tile transpose).
"""

import argparse
import json
import mmap
import os
import struct
import sys
from collections import Counter

try:
    import numpy as np
except ImportError:
    np = None

# GGUF constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_I32 = 26
GGML_TYPE_BF16 = 30
GGML_TYPE_TRL1 = 44  # TRL1..TRL6 = 44..49
GGML_TYPE_TRL1_5 = 150
GGML_TYPE_TRL2_5 = 151
GGML_TYPE_TRL3_5 = 152
GGML_TYPE_TRL7 = 153
GGML_TYPE_TRL8 = 154

# half-bits (2 * bpw) -> GGML_TYPE_TRL*
HB_TO_GGML_TYPE = {
    2: 44,   # 1.0 bpw (TRL1)
    3: 150,  # 1.5 bpw (TRL1_5)
    4: 45,   # 2.0 bpw (TRL2)
    5: 151,  # 2.5 bpw (TRL2_5)
    6: 46,   # 3.0 bpw (TRL3)
    7: 152,  # 3.5 bpw (TRL3_5)
    8: 47,   # 4.0 bpw (TRL4)
    10: 48,  # 5.0 bpw (TRL5)
    12: 49,  # 6.0 bpw (TRL6)
    14: 153, # 7.0 bpw (TRL7)
    16: 154, # 8.0 bpw (TRL8)
}

# Trellis codebook IDs (must match ggml.h / libtrellis.h)
CB_NARIQ = 0
CB_EXL3_MUL1 = 1
CB_EXL3_MCG = 2
CB_EXL3_3INST = 3

SCALAR_FMTS = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}
SCALAR_SIZES = {k: struct.calcsize(v) for k, v in SCALAR_FMTS.items()}


def f16_bytes_to_f32_bytes(raw: bytes, add_bias: float = 0.0, scale: float = 1.0) -> bytes:
    if np is not None:
        arr = np.frombuffer(raw, dtype="<f2").astype("<f4")
        if scale != 1.0:
            arr = arr * np.float32(scale)
        if add_bias != 0.0:
            arr = arr + np.float32(add_bias)
        return arr.astype("<f4").tobytes()
    n = len(raw) // 2
    vals = struct.unpack(f"<{n}e", raw)
    if scale != 1.0 or add_bias != 0.0:
        vals = [v * scale + add_bias for v in vals]
    return struct.pack(f"<{n}f", *vals)


def bf16_bytes_to_f32_bytes(raw: bytes, add_bias: float = 0.0) -> bytes:
    if np is not None:
        u32 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        f32 = u32.view("<f4")
        if add_bias != 0.0:
            f32 = f32 + np.float32(add_bias)
        return f32.astype("<f4").tobytes()
    n = len(raw) // 2
    u16 = struct.unpack(f"<{n}H", raw)
    if add_bias == 0.0:
        out = bytearray(n * 4)
        for i, v in enumerate(u16):
            struct.pack_into("<I", out, i * 4, v << 16)
        return bytes(out)
    out = bytearray(n * 4)
    for i, v in enumerate(u16):
        val = struct.unpack("<f", struct.pack("<I", v << 16))[0] + add_bias
        struct.pack_into("<f", out, i * 4, val)
    return bytes(out)


def f32_bytes_add_bias(raw: bytes, add_bias: float) -> bytes:
    if add_bias == 0.0:
        return raw
    if np is not None:
        return (np.frombuffer(raw, dtype="<f4") + np.float32(add_bias)).astype("<f4").tobytes()
    n = len(raw) // 4
    vals = [v + add_bias for v in struct.unpack(f"<{n}f", raw)]
    return struct.pack(f"<{n}f", *vals)


def unpack_exl3_bitfield_to_f32_bytes(raw: bytes, scale: float = 1.0) -> bytes:
    """Unpack legacy EXL3 int16 bitfield su/sv -> float32 {-scale, +scale}."""
    if np is not None:
        bf = np.frombuffer(raw, dtype="<u2").astype(np.uint32)[:, None]
        masks = (1 << np.arange(16, dtype=np.uint32))[None, :]
        bits = ((bf & masks) > 0).reshape(-1)
        arr = 1.0 - bits.astype(np.float32) * 2.0
        if scale != 1.0:
            arr = arr * np.float32(scale)
        return arr.astype("<f4").tobytes()
    n = len(raw) // 2
    words = struct.unpack(f"<{n}H", raw)
    out = bytearray(n * 16 * 4)
    pos = 0
    for w in words:
        for b in range(16):
            struct.pack_into("<f", out, pos, -scale if (w & (1 << b)) else scale)
            pos += 4
    return bytes(out)


def make_neox_to_norm_pout_bytes(n_heads: int, head_dim: int) -> bytes:
    """Build I32 trellis_pout gather indices mapping HF split-half (NEOX) RoPE layout
    to llama.cpp interleaved (NORM) RoPE layout:
      out[h*D + 2*j]     = raw[h*D + j]
      out[h*D + 2*j + 1] = raw[h*D + D/2 + j]
    """
    half = head_dim // 2
    idx = []
    for h in range(n_heads):
        base = h * head_dim
        for j in range(half):
            idx.append(base + j)
            idx.append(base + half + j)
    return struct.pack(f"<{len(idx)}i", *idx)


def transpose_trellis_tiles(raw: bytes, kt: int, nt: int, tile_bytes: int) -> bytes:
    """Transpose EXL3 trellis (K/16, N/16, tile_bytes) -> output-tile-major (N/16, K/16, tile_bytes)."""
    if np is not None:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(kt, nt, tile_bytes)
        return np.ascontiguousarray(arr.transpose(1, 0, 2)).tobytes()
    mv = memoryview(raw)
    out = bytearray(len(raw))
    dst_mv = memoryview(out)
    for j in range(nt):
        for i in range(kt):
            src_off = (i * nt + j) * tile_bytes
            dst_off = (j * kt + i) * tile_bytes
            dst_mv[dst_off : dst_off + tile_bytes] = mv[src_off : src_off + tile_bytes]
    return bytes(out)


class SafetensorsIndex:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.files = {}
        self.headers = {}
        self.data_offsets = {}
        self.tensor_to_file = {}

        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            wmap = json.load(open(idx_path, "r", encoding="utf-8"))["weight_map"]
            shard_names = sorted(set(wmap.values()))
        else:
            shard_names = ["model.safetensors"]

        for fn in shard_names:
            path = os.path.join(model_dir, fn)
            f = open(path, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            hlen = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hlen].decode("utf-8"))
            self.files[fn] = (f, mm)
            self.headers[fn] = hdr
            self.data_offsets[fn] = 8 + hlen
            for k in hdr:
                if k != "__metadata__":
                    self.tensor_to_file[k] = fn

    def has(self, name: str) -> bool:
        return name in self.tensor_to_file

    def meta(self, name: str) -> dict:
        fn = self.tensor_to_file[name]
        return self.headers[fn][name]

    def read_bytes(self, name: str) -> bytes:
        fn = self.tensor_to_file[name]
        _, mm = self.files[fn]
        base = self.data_offsets[fn]
        s, e = self.headers[fn][name]["data_offsets"]
        return mm[base + s : base + e]

    def close(self):
        for f, mm in self.files.values():
            mm.close()
            f.close()


class SimpleGGUFWriter:
    def __init__(self, path: str, alignment: int = GGUF_DEFAULT_ALIGNMENT):
        self.path = path
        self.alignment = alignment
        self.kvs = []      # list of (key, vtype, encoded_val_bytes)
        self.tensors = []  # list of (name, ne_list_ggml, ggml_type, nbytes, producer_fn)

    @staticmethod
    def _enc_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def add_kv_raw(self, key: str, vtype: int, encoded_val: bytes):
        self.kvs.append((key, vtype, encoded_val))

    def add_string(self, key: str, val: str):
        self.add_kv_raw(key, GGUF_TYPE_STRING, self._enc_str(val))

    def add_uint32(self, key: str, val: int):
        self.add_kv_raw(key, GGUF_TYPE_UINT32, struct.pack("<I", int(val)))

    def add_int32(self, key: str, val: int):
        self.add_kv_raw(key, GGUF_TYPE_INT32, struct.pack("<i", int(val)))

    def add_float32(self, key: str, val: float):
        self.add_kv_raw(key, GGUF_TYPE_FLOAT32, struct.pack("<f", float(val)))

    def add_bool(self, key: str, val: bool):
        self.add_kv_raw(key, GGUF_TYPE_BOOL, struct.pack("<?", bool(val)))

    def add_array(self, key: str, elem_type: int, vals):
        buf = bytearray(struct.pack("<IQ", elem_type, len(vals)))
        if elem_type == GGUF_TYPE_STRING:
            for v in vals:
                buf.extend(self._enc_str(v))
        else:
            fmt = SCALAR_FMTS[elem_type]
            for v in vals:
                buf.extend(struct.pack(fmt, v))
        self.add_kv_raw(key, GGUF_TYPE_ARRAY, bytes(buf))

    def add_tensor(self, name: str, ne_ggml: list, ggml_type: int, nbytes: int, producer):
        self.tensors.append((name, ne_ggml, ggml_type, nbytes, producer))

    def write(self):
        # Compute aligned offsets for all tensors
        offsets = []
        cur = 0
        for _, _, _, nbytes, _ in self.tensors:
            offsets.append(cur)
            cur += nbytes
            rem = cur % self.alignment
            if rem:
                cur += self.alignment - rem

        with open(self.path, "wb") as f:
            f.write(struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(self.tensors), len(self.kvs)))
            for key, vtype, val_bytes in self.kvs:
                f.write(self._enc_str(key))
                f.write(struct.pack("<I", vtype))
                f.write(val_bytes)
            for (name, ne_ggml, ggml_type, _, _), off in zip(self.tensors, offsets):
                f.write(self._enc_str(name))
                f.write(struct.pack("<I", len(ne_ggml)))
                for d in ne_ggml:
                    f.write(struct.pack("<Q", int(d)))
                f.write(struct.pack("<IQ", ggml_type, off))
            # Pad header to alignment
            pos = f.tell()
            rem = pos % self.alignment
            if rem:
                f.write(b"\x00" * (self.alignment - rem))
            data_start = f.tell()
            for idx, (name, _, _, nbytes, producer) in enumerate(self.tensors):
                assert f.tell() - data_start == offsets[idx], f"offset mismatch for {name}"
                data = producer()
                assert len(data) == nbytes, f"size mismatch for {name}: got {len(data)}, expected {nbytes}"
                f.write(data)
                rem = nbytes % self.alignment
                if rem:
                    f.write(b"\x00" * (self.alignment - rem))
                if (idx + 1) % 200 == 0 or (idx + 1) == len(self.tensors):
                    print(f"  wrote {idx + 1}/{len(self.tensors)} tensors ({f.tell() / 1e9:.2f} GB)", flush=True)


def copy_tokenizer_kvs_from_ref_gguf(ref_path: str, writer: SimpleGGUFWriter, *, arch: str):
    """Copy tokenizer metadata, excluding Muse's thought separator from stop tokens."""
    muse_separators = set()

    def read_str(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def read_raw_val(f, t, key):
        if t == GGUF_TYPE_STRING:
            raw_len = f.read(8)
            n = struct.unpack("<Q", raw_len)[0]
            return raw_len + f.read(n)
        if t == GGUF_TYPE_ARRAY:
            hdr = f.read(12)
            et, ln = struct.unpack("<IQ", hdr)
            chunks = [hdr]
            if et == GGUF_TYPE_STRING:
                scan_tokens = arch == "muse-glimmer" and key == "tokenizer.ggml.tokens"
                for idx in range(ln):
                    rl = f.read(8)
                    n = struct.unpack("<Q", rl)[0]
                    value = f.read(n)
                    if scan_tokens and value == b"<|eom|>":
                        muse_separators.add(idx)
                    chunks.extend((rl, value))
            else:
                chunks.append(f.read(SCALAR_SIZES[et] * ln))
            return b"".join(chunks)
        return f.read(SCALAR_SIZES[t])

    entries = []
    with open(ref_path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == GGUF_MAGIC
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            raw = read_raw_val(f, vt, k)
            if k.startswith("tokenizer."):
                entries.append((k, vt, raw))

    # GGUF metadata is unordered. An old reference may declare its EOM before
    # the vocabulary, and a different tokenizer may use a genuine EOM token.
    copied = 0
    for key, vt, raw in entries:
        if (key == "tokenizer.ggml.eom_token_id" and vt in (GGUF_TYPE_UINT32, GGUF_TYPE_INT32)
                and struct.unpack("<I", raw)[0] in muse_separators):
            print("Omitting Muse Glimmer <|eom|> as a generation stop token", file=sys.stderr)
            continue
        writer.add_kv_raw(key, vt, raw)
        copied += 1
    print(f"Copied {copied} tokenizer.* KV entries from {ref_path}", flush=True)


def load_tokenizer_from_hf(model_dir: str, tc: dict, writer: SimpleGGUFWriter):
    """Pure-stdlib HuggingFace tokenizer.json -> GGUF tokenizer.* KV writer (BPE / GPT2)."""
    tok_json_path = os.path.join(model_dir, "tokenizer.json")
    tok_cfg_path = os.path.join(model_dir, "tokenizer_config.json")
    tmpl_path = os.path.join(model_dir, "chat_template.jinja")

    with open(tok_json_path, encoding="utf-8") as f:
        tj = json.load(f)
    tcfg = {}
    if os.path.exists(tok_cfg_path):
        with open(tok_cfg_path, encoding="utf-8") as f:
            tcfg = json.load(f)

    vocab = tj["model"]["vocab"]
    added = {a["id"]: a for a in tj.get("added_tokens", [])}
    vocab_size = max(tc.get("vocab_size", 0), max(vocab.values()) + 1, (max(added.keys()) + 1) if added else 0)

    tokens = [""] * vocab_size
    tok_types = [1] * vocab_size  # 1 = NORMAL, 3 = CONTROL
    for tok, idx in vocab.items():
        tokens[idx] = tok
    for idx, a in added.items():
        if idx < vocab_size:
            tokens[idx] = a["content"]
            tok_types[idx] = 3 if a.get("special", False) else 4

    merges_raw = tj["model"].get("merges", [])
    merges = [" ".join(m) if isinstance(m, list) else m for m in merges_raw]

    # Muse Glimmer uses llama4 pre-tokenizer (NOT inkling2, which clears BOS to NULL in llama-vocab.cpp)
    pre_tok = "llama4" if tc.get("model_type") == "muse_glimmer_text" else ("qwen2" if tc.get("model_type") in ("qwen2", "qwen3") else "default")
    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_string("tokenizer.ggml.pre", pre_tok)
    writer.add_array("tokenizer.ggml.tokens", GGUF_TYPE_STRING, tokens)
    writer.add_array("tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types)
    if merges:
        writer.add_array("tokenizer.ggml.merges", GGUF_TYPE_STRING, merges)

    if tc.get("bos_token_id") is not None:
        writer.add_uint32("tokenizer.ggml.bos_token_id", tc["bos_token_id"])
    if tc.get("eos_token_id") is not None:
        eos = tc["eos_token_id"]
        if isinstance(eos, list):
            eos = eos[0]
        writer.add_uint32("tokenizer.ggml.eos_token_id", eos)
    if tc.get("pad_token_id") is not None:
        writer.add_uint32("tokenizer.ggml.padding_token_id", tc["pad_token_id"])
    added_by_content = {a["content"]: idx for idx, a in added.items() if idx < vocab_size}
    for eot_str in ("<|eot|>", "<|eot_id|>", "<|im_end|>"):
        if eot_str in added_by_content:
            writer.add_uint32("tokenizer.ggml.eot_token_id", added_by_content[eot_str])
            break
    # Note: do NOT emit tokenizer.ggml.eom_token_id for <|eom|>, because llama.cpp marks
    # eom_token_id as EOG (End-of-Generation), which prematurely terminates Muse Glimmer 1.5
    # right after its thinking block (<|eom|> transitions from thought to content/tool_calls).
    writer.add_bool("tokenizer.ggml.add_bos_token", bool(tcfg.get("add_bos_token", True)))
    writer.add_bool("tokenizer.ggml.add_sep_token", False)

    chat_template = None
    if os.path.exists(tmpl_path):
        with open(tmpl_path, encoding="utf-8") as f:
            chat_template = f.read()
    elif isinstance(tcfg.get("chat_template"), str):
        chat_template = tcfg["chat_template"]
    if chat_template:
        writer.add_string("tokenizer.chat_template", chat_template)
    print(f"Loaded HF tokenizer: vocab={vocab_size}, merges={len(merges)}", flush=True)


def detect_arch_and_map(cfg: dict):
    archs = cfg.get("architectures", [])
    arch0 = archs[0] if archs else ""
    if arch0 in ("DFlashDraftModel", "DFlash2DraftModel") or "dflash_config" in cfg:
        return "dflash", cfg, "model"
    if arch0 == "MuseGlimmerForConditionalGeneration" or cfg.get("model_type") == "muse_glimmer":
        tc = cfg.get("text_config", cfg)
        return "muse-glimmer", tc, "model.language_model"
    mt = cfg.get("model_type", "")
    if mt in ("qwen2", "qwen3"):
        return mt, cfg, "model"
    return "llama", cfg, "model"


def map_hf_linear_name(arch: str, hf_prefix: str, key_prefix: str):
    """Map HF linear prefix (without .trellis) -> GGUF base name (without .weight)."""
    if hf_prefix == "lm_head":
        return "output"
    if arch == "dflash":
        kp = f"{key_prefix}."
        name = hf_prefix[len(kp):] if hf_prefix.startswith(kp) else hf_prefix
        if name == "fc":
            return "fc"
        if not name.startswith("layers."):
            return None
        rest = name[len("layers."):]
    else:
        lp = f"{key_prefix}.layers."
        if not hf_prefix.startswith(lp):
            return None
        rest = hf_prefix[len(lp):]
    dot = rest.find(".")
    if dot < 0:
        return None
    bid = rest[:dot]
    sub = rest[dot + 1:]
    table = {
        "self_attn.q_proj": f"blk.{bid}.attn_q",
        "self_attn.k_proj": f"blk.{bid}.attn_k",
        "self_attn.v_proj": f"blk.{bid}.attn_v",
        "self_attn.o_proj": f"blk.{bid}.attn_output",
        "self_attn.gate_proj": f"blk.{bid}.attn_gate",
        "mlp.gate_proj": f"blk.{bid}.ffn_gate",
        "mlp.up_proj": f"blk.{bid}.ffn_up",
        "mlp.down_proj": f"blk.{bid}.ffn_down",
    }
    return table.get(sub)


def map_hf_plain_tensor(arch: str, hf_name: str, key_prefix: str):
    """Map non-EXL3 HF tensor -> (gguf_name, target_ggml_type, add_bias)."""
    if arch == "dflash":
        kp = f"{key_prefix}."
        name = hf_name[len(kp):] if hf_name.startswith(kp) else hf_name
        top_map = {
            "embed_tokens.weight": ("token_embd.weight", GGML_TYPE_BF16, 0.0),
            "lm_head.weight": ("output.weight", GGML_TYPE_BF16, 0.0),
            "d2t": ("d2t", GGML_TYPE_I32, 0.0),
            "fc.weight": ("fc.weight", GGML_TYPE_BF16, 0.0),
            "hidden_norm.weight": ("enc.output_norm.weight", GGML_TYPE_F32, 0.0),
            "norm.weight": ("output_norm.weight", GGML_TYPE_F32, 0.0),
            "candidate_selector.hidden_projection.weight": ("selector_hidden.weight", GGML_TYPE_F16, 0.0),
            "candidate_selector.predecessor_codebook": ("selector_predecessor.weight", GGML_TYPE_BF16, 0.0),
            "candidate_selector.successor_codebook": ("selector_successor.weight", GGML_TYPE_BF16, 0.0),
        }
        if name in top_map:
            return top_map[name]
        if not name.startswith("layers."):
            return None
        rest = name[len("layers."):]
        dot = rest.find(".")
        if dot < 0:
            return None
        bid = rest[:dot]
        sub = rest[dot + 1:]
        layer_map = {
            "input_layernorm.weight": (f"blk.{bid}.attn_norm.weight", GGML_TYPE_F32, 0.0),
            "post_attention_layernorm.weight": (f"blk.{bid}.ffn_norm.weight", GGML_TYPE_F32, 0.0),
            "self_attn.q_norm.weight": (f"blk.{bid}.attn_q_norm.weight", GGML_TYPE_F32, 0.0),
            "self_attn.k_norm.weight": (f"blk.{bid}.attn_k_norm.weight", GGML_TYPE_F32, 0.0),
            "self_attn.q_proj.bias": (f"blk.{bid}.attn_q.bias", GGML_TYPE_F32, 0.0),
            "self_attn.k_proj.bias": (f"blk.{bid}.attn_k.bias", GGML_TYPE_F32, 0.0),
            "self_attn.v_proj.bias": (f"blk.{bid}.attn_v.bias", GGML_TYPE_F32, 0.0),
            "attention_conv.base_kernel": (f"blk.{bid}.attn_conv_base", GGML_TYPE_F32, 0.0),
            "attention_conv.kernel_projection.weight": (f"blk.{bid}.attn_conv_proj.weight", GGML_TYPE_F16, 0.0),
            "mlp_conv.base_kernel": (f"blk.{bid}.ffn_conv_base", GGML_TYPE_F32, 0.0),
            "mlp_conv.kernel_projection.weight": (f"blk.{bid}.ffn_conv_proj.weight", GGML_TYPE_F16, 0.0),
        }
        return layer_map.get(sub)
    if hf_name == f"{key_prefix}.embed_tokens.weight":
        return ("token_embd.weight", GGML_TYPE_BF16, 0.0)
    if hf_name == "lm_head.weight":
        return ("output.weight", GGML_TYPE_BF16, 0.0)
    if hf_name == f"{key_prefix}.norm.weight":
        return ("output_norm.weight", GGML_TYPE_F32, 0.0)
    lp = f"{key_prefix}.layers."
    if not hf_name.startswith(lp):
        return None
    rest = hf_name[len(lp):]
    dot = rest.find(".")
    if dot < 0:
        return None
    bid = rest[:dot]
    sub = rest[dot + 1:]
    if arch == "muse-glimmer":
        # Muse Glimmer uses (weight + 1.0) for the 4 per-layer RMSNorms
        norm_map = {
            "input_layernorm.weight": (f"blk.{bid}.attn_norm.weight", GGML_TYPE_F32, 1.0),
            "post_attention_layernorm.weight": (f"blk.{bid}.post_attention_norm.weight", GGML_TYPE_F32, 1.0),
            "pre_feedforward_layernorm.weight": (f"blk.{bid}.ffn_norm.weight", GGML_TYPE_F32, 1.0),
            "post_feedforward_layernorm.weight": (f"blk.{bid}.post_ffw_norm.weight", GGML_TYPE_F32, 1.0),
        }
        return norm_map.get(sub)
    norm_map = {
        "input_layernorm.weight": (f"blk.{bid}.attn_norm.weight", GGML_TYPE_F32, 0.0),
        "post_attention_layernorm.weight": (f"blk.{bid}.ffn_norm.weight", GGML_TYPE_F32, 0.0),
        "self_attn.q_norm.weight": (f"blk.{bid}.attn_q_norm.weight", GGML_TYPE_F32, 0.0),
        "self_attn.k_norm.weight": (f"blk.{bid}.attn_k_norm.weight", GGML_TYPE_F32, 0.0),
        "self_attn.q_proj.bias": (f"blk.{bid}.attn_q.bias", GGML_TYPE_F32, 0.0),
        "self_attn.k_proj.bias": (f"blk.{bid}.attn_k.bias", GGML_TYPE_F32, 0.0),
        "self_attn.v_proj.bias": (f"blk.{bid}.attn_v.bias", GGML_TYPE_F32, 0.0),
    }
    return norm_map.get(sub)


def dequant_exl3_ngram_embed_to_bf16(st: SafetensorsIndex, pref: str, hidden_size: int) -> bytes:
    """Dequantize ExLlamaV3 -eb ngram_codec token embeddings (<pref>.trellis + <pref>.signs) to BF16 bytes."""
    if np is None:
        raise RuntimeError("numpy is required to dequantize EXL3 -eb quantized embeddings")
    tmeta = st.meta(f"{pref}.trellis")
    smeta = st.meta(f"{pref}.signs")
    vocab_size, total_words = tmeta["shape"]
    groups = (hidden_size + 255) // 256
    assert total_words % groups == 0, f"unexpected embed trellis shape {tmeta['shape']} for hidden_size={hidden_size}"
    wpg = total_words // groups
    assert ((wpg - 1) * 16) % 256 == 0, f"unexpected words_per_group={wpg} for {pref}.trellis"
    K = (wpg - 1) * 16 // 256

    # Build 65536-entry mul1 fp16 codebook (exact match to exl3_lib/ngram_codec.py)
    s_idx = np.arange(65536, dtype=np.uint64)
    prod = (s_idx * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    bsum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
    cb_f16 = ((1024.0 + bsum.astype(np.float32)) * np.float32(0.00676727294921875) + np.float32(-10.3828125)).astype(np.float16).astype(np.float32)

    # Load signs: shape (groups, 256)
    sraw = st.read_bytes(f"{pref}.signs")
    sdtype = smeta["dtype"]
    if sdtype == "F16":
        signs = np.frombuffer(sraw, dtype="<f2").astype(np.float32)
    elif sdtype == "BF16":
        u16 = np.frombuffer(sraw, dtype="<u2").astype(np.uint32)
        signs = (u16 << 16).view("<f4")
    elif sdtype == "F32":
        signs = np.frombuffer(sraw, dtype="<f4")
    else:
        raise ValueError(f"Unsupported embed signs dtype {sdtype} for {pref}.signs")
    signs = signs.reshape(groups, 256)

    raw = np.frombuffer(st.read_bytes(f"{pref}.trellis"), dtype="<u2").reshape(vocab_size, groups, wpg)
    bit = np.arange(256, dtype=np.int64) * K
    w_idx = bit >> 4
    w_next = (w_idx + 1) % (wpg - 1)
    b_shift = (bit & 15).astype(np.uint32)
    sym_mask = np.uint32((1 << K) - 1)
    n_steps = (15 + K) // K
    inv_sqrt_256 = np.float32(1.0 / 16.0)

    out_bf16 = np.empty((vocab_size, hidden_size), dtype="<u2")
    chunk = 2048
    for r0 in range(0, vocab_size, chunk):
        r1 = min(r0 + chunk, vocab_size)
        blk = raw[r0:r1].reshape(-1, wpg)  # (U*groups, wpg)
        scales = blk[:, 0].view("<f2").astype(np.float32)
        stream = blk[:, 1:].astype(np.uint32)
        window = stream[:, w_idx] | (stream[:, w_next] << 16)
        symbols = (window >> b_shift) & sym_mask
        states = np.zeros_like(symbols)
        for j in range(n_steps):
            states |= np.roll(symbols, j, axis=1) << (j * K)
        states &= 0xFFFF
        x = cb_f16[states] * scales[:, None]  # (U*groups, 256)
        # 256-point orthonormal Walsh-Hadamard transform
        h = 1
        while h < 256:
            xv = x.reshape(-1, 256 // (2 * h), 2, h)
            a = xv[:, :, 0, :]
            b = xv[:, :, 1, :]
            x = np.stack((a + b, a - b), axis=2).reshape(-1, 256)
            h *= 2
        x = (x * inv_sqrt_256).reshape(r1 - r0, groups, 256) * signs[None, :, :]
        x = x.reshape(r1 - r0, groups * 256)[:, :hidden_size]
        u32 = np.ascontiguousarray(x, dtype="<f4").view("<u4")
        out_bf16[r0:r1] = ((u32 + np.uint32(0x7FFF) + ((u32 >> 16) & np.uint32(1))) >> 16).astype("<u2")
    return out_bf16.tobytes()


def convert(model_dir: str, out_path: str, ref_gguf: str | None = None, name: str | None = None):
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    arch, tc, key_prefix = detect_arch_and_map(cfg)
    print(f"Detected arch={arch}, key_prefix={key_prefix}, layers={tc['num_hidden_layers']}", flush=True)

    st = SafetensorsIndex(model_dir)
    try:
        _convert_loaded(model_dir, arch, tc, key_prefix, st, out_path, ref_gguf=ref_gguf, name=name)
    finally:
        st.close()


def _convert_loaded(model_dir: str, arch: str, tc: dict, key_prefix: str, st: SafetensorsIndex, out_path: str, ref_gguf: str | None = None, name: str | None = None):
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    writer = SimpleGGUFWriter(out_path)

    # 1. Architecture metadata
    writer.add_string("general.architecture", arch)
    writer.add_string("general.type", "model")
    writer.add_string("general.name", name or os.path.basename(os.path.abspath(model_dir)))
    writer.add_uint32("general.quantization_version", 2)

    n_layer = int(tc["num_hidden_layers"])
    n_embd = int(tc["hidden_size"])
    n_ff = int(tc["intermediate_size"])
    n_head = int(tc["num_attention_heads"])
    n_head_kv = int(tc.get("num_key_value_heads", n_head))
    head_dim = int(tc.get("head_dim", n_embd // n_head))
    rms_eps = float(tc.get("rms_norm_eps", 1e-5))
    rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", tc.get("rope_theta", 500000.0)))

    writer.add_uint32(f"{arch}.block_count", n_layer)
    writer.add_uint32(f"{arch}.context_length", int(tc.get("max_position_embeddings", 131072)))
    writer.add_uint32(f"{arch}.embedding_length", n_embd)
    writer.add_uint32(f"{arch}.feed_forward_length", n_ff)
    writer.add_uint32(f"{arch}.attention.head_count", n_head)
    writer.add_uint32(f"{arch}.attention.head_count_kv", n_head_kv)
    writer.add_float32(f"{arch}.rope.freq_base", rope_theta)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", rms_eps)
    writer.add_uint32(f"{arch}.attention.key_length", head_dim)
    writer.add_uint32(f"{arch}.attention.value_length", head_dim)

    if arch == "muse-glimmer":
        writer.add_float32(f"{arch}.final_logit_softcapping", float(tc.get("final_logit_softcapping", 20.0)))
        writer.add_float32(f"{arch}.logit_scale", float(tc.get("output_multiplier", 0.19611613513818404)))
        writer.add_uint32(f"{arch}.attention.sliding_window", int(tc.get("sliding_window", 2048)))
        layer_types = tc.get("layer_types", [])
        if len(layer_types) == n_layer:
            swa_pat = [lt == "sliding_attention" for lt in layer_types]
        else:
            swa_pat = [(i % 4) != 3 for i in range(n_layer)]
        writer.add_array(f"{arch}.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa_pat)
    elif arch == "dflash":
        dc = tc.get("dflash_config")
        if not isinstance(dc, dict) or not dc.get("target_layer_ids"):
            raise ValueError("DFlash config.json requires dflash_config.target_layer_ids")
        writer.add_bool(f"{arch}.attention.causal", bool(tc.get("is_causal", False)))
        if tc.get("hidden_act") is not None:
            writer.add_string(f"{arch}.hidden_activation", str(tc["hidden_act"]))
        if tc.get("final_logit_softcapping") is not None:
            writer.add_float32(f"{arch}.final_logit_softcapping", float(tc["final_logit_softcapping"]))
        if tc.get("output_multiplier") is not None:
            writer.add_float32(f"{arch}.logit_scale", float(tc["output_multiplier"]))
        if dc.get("block_size") is not None:
            writer.add_uint32(f"{arch}.block_size", int(dc["block_size"]))
        for cfg_key, kv_key in (
            ("conv_kernel_size", f"{arch}.conv_kernel_size"),
            ("conv_group_size", f"{arch}.conv_group_size"),
            ("selector_rank", f"{arch}.selector_rank"),
            ("selector_top_k", f"{arch}.selector_top_k"),
        ):
            if dc.get(cfg_key) is not None:
                writer.add_uint32(kv_key, int(dc[cfg_key]))
        # llama.cpp DFlashModel adds +1 to HuggingFace 0-based target_layer_ids
        extract_layers = [int(i) + 1 for i in dc["target_layer_ids"]]
        writer.add_array(f"{arch}.target_layers", GGUF_TYPE_UINT32, extract_layers)
        if tc.get("use_sliding_window") and tc.get("sliding_window"):
            writer.add_uint32(f"{arch}.attention.sliding_window", int(tc["sliding_window"]))
            layer_types = tc.get("layer_types") or ["sliding_attention"] * n_layer
            writer.add_array(
                f"{arch}.attention.sliding_window_pattern",
                GGUF_TYPE_BOOL,
                [lt == "sliding_attention" for lt in layer_types],
            )

    # 2. Tokenizer metadata
    if ref_gguf:
        copy_tokenizer_kvs_from_ref_gguf(ref_gguf, writer, arch=arch)
    elif arch == "dflash" and not os.path.exists(os.path.join(model_dir, "tokenizer.json")):
        raise FileNotFoundError(
            "DFlash checkpoint has no tokenizer.json; pass --ref-gguf pointing to the target or reference draft GGUF"
        )
    else:
        load_tokenizer_from_hf(model_dir, tc, writer)

    if arch == "dflash":
        mask_id = tc.get("dflash_config", {}).get("mask_token_id")
        if mask_id is not None and not any(k == "tokenizer.ggml.mask_token_id" for k, _, _ in writer.kvs):
            writer.add_uint32("tokenizer.ggml.mask_token_id", int(mask_id))

    # 3. Discover EXL3 trellis tensors
    trellis_prefixes = sorted(
        k[: -len(".trellis")] for k in st.tensor_to_file if k.endswith(".trellis")
    )
    exl3_entries = []
    ngram_embed_pref = None
    cb_counts = Counter()
    bits_counts = Counter()

    for pref in trellis_prefixes:
        if any(pref.startswith(vp) for vp in (
            "vision_", "visual.", "model.vision_", "model.visual.",
            "multi_modal_projector.", "mm_projector.", "model.multi_modal_projector.",
        )):
            continue
        if pref == f"{key_prefix}.embed_tokens" and st.has(f"{pref}.signs"):
            ngram_embed_pref = pref
            continue
        gguf_base = map_hf_linear_name(arch, pref, key_prefix)
        if gguf_base is None:
            raise ValueError(f"Unsupported EXL3 trellis tensor '{pref}.trellis'")
        tmeta = st.meta(f"{pref}.trellis")
        shape = tmeta["shape"]
        assert len(shape) == 3, f"unexpected trellis shape for {pref}: {shape}"
        kt, nt, packed_w = shape
        assert packed_w % 8 == 0, f"unsupported EXL3 packed width {packed_w} for {pref}"
        hb = packed_w // 8
        assert hb in HB_TO_GGML_TYPE, f"unsupported EXL3 bitrate {hb / 2:.1f} bpw for {pref}"
        if st.has(f"{pref}.mul1"):
            cb = CB_EXL3_MUL1
        elif st.has(f"{pref}.mcg"):
            cb = CB_EXL3_MCG
        else:
            cb = CB_EXL3_3INST
        if (hb & 1) and cb != CB_EXL3_MUL1:
            raise ValueError(f"Half-integer bitrate {hb / 2:.1f} bpw requires mul1 codebook, got cb={cb} for {pref}")
        cb_counts[cb] += 1
        bits_label = f"{hb // 2}" if (hb & 1) == 0 else f"{hb / 2:.1f}"
        bits_counts[bits_label] += 1
        exl3_entries.append((pref, gguf_base, kt, nt, hb, cb))

    assert exl3_entries, "No EXL3 trellis tensors found!"
    global_cb = cb_counts.most_common(1)[0][0]
    # Write trellis.version = 2 for EXL3 codebooks so pre-EXL3 NariQ binaries reject instead of silently mis-decoding
    writer.add_uint32("trellis.version", 2 if any(cb != CB_NARIQ for cb in cb_counts) else 1)
    writer.add_uint32("trellis.codebook", global_cb)
    print(f"Found {len(exl3_entries)} EXL3 linears, global_codebook={global_cb}, bits_dist={dict(sorted(bits_counts.items()))}", flush=True)

    # Add trellis.desc.<base> (and per-tensor codebook override only if different)
    for pref, gguf_base, kt, nt, hb, cb in exl3_entries:
        K, N = kt * 16, nt * 16
        assert K % 128 == 0 and N % 128 == 0, f"EXL3 Hadamard-128 requires K,N % 128 == 0, got {K}x{N} for {pref}"
        # desc: rows_kind=1, rows_block=128, rows_shards=1, cols_kind=1, cols_block=128, cols_shards=1, nparts=0
        writer.add_array(f"trellis.desc.{gguf_base}", GGUF_TYPE_INT32, [1, 128, 1, 1, 128, 1, 0])
        if cb != global_cb:
            writer.add_uint32(f"trellis.codebook.{gguf_base}", cb)

    # 4. Register EXL3 tensors (weight + trellis_s16 + trellis_pre + trellis_post [+ optional trellis_pout])
    # Architectures whose llama.cpp RoPE type is LLAMA_ROPE_TYPE_NORM (interleaved pairs)
    # require permuting HF split-half (NEOX) q_proj/k_proj outputs via trellis_pout.
    pout_q_bytes = make_neox_to_norm_pout_bytes(n_head, head_dim)
    pout_k_bytes = make_neox_to_norm_pout_bytes(n_head_kv, head_dim)
    pout_count = 0

    for pref, gguf_base, kt, nt, hb, cb in exl3_entries:
        K, N = kt * 16, nt * 16
        tile_bytes = 16 * hb
        w_nbytes = kt * nt * tile_bytes
        ggml_t = HB_TO_GGML_TYPE[hb]

        def make_w_prod(p=pref, _kt=kt, _nt=nt, _tb=tile_bytes):
            return lambda: transpose_trellis_tiles(st.read_bytes(f"{p}.trellis"), _kt, _nt, _tb)

        def make_s16_prod(_kt=kt):
            ones = struct.pack("<H", 0x3C00) * _kt
            return lambda: ones

        def make_side_prod(p=pref, key_h="suh", key_bf="su", apply_legacy_scale=False):
            legacy_scale = 1.0
            if apply_legacy_scale and st.has(f"{p}.scale"):
                sm = st.meta(f"{p}.scale")
                sraw = st.read_bytes(f"{p}.scale")
                if sm["dtype"] == "F32":
                    legacy_scale = struct.unpack("<f", sraw[:4])[0]
                elif sm["dtype"] == "F16":
                    legacy_scale = struct.unpack("<e", sraw[:2])[0]
                elif sm["dtype"] == "BF16":
                    u16 = struct.unpack("<H", sraw[:2])[0]
                    legacy_scale = struct.unpack("<f", struct.pack("<I", u16 << 16))[0]
            if st.has(f"{p}.{key_h}"):
                return lambda ls=legacy_scale: f16_bytes_to_f32_bytes(st.read_bytes(f"{p}.{key_h}"), scale=ls)
            return lambda ls=legacy_scale: unpack_exl3_bitfield_to_f32_bytes(st.read_bytes(f"{p}.{key_bf}"), scale=ls)

        writer.add_tensor(f"{gguf_base}.weight", [K, N], ggml_t, w_nbytes, make_w_prod())
        writer.add_tensor(f"{gguf_base}.trellis_s16", [kt], GGML_TYPE_F16, kt * 2, make_s16_prod())
        writer.add_tensor(f"{gguf_base}.trellis_pre", [K], GGML_TYPE_F32, K * 4, make_side_prod(pref, "suh", "su", True))
        writer.add_tensor(f"{gguf_base}.trellis_post", [N], GGML_TYPE_F32, N * 4, make_side_prod(pref, "svh", "sv", False))

        need_pout = False
        if gguf_base.endswith(".attn_q") or gguf_base.endswith(".attn_k"):
            if arch == "llama":
                need_pout = True
            elif arch == "muse-glimmer":
                bid = int(gguf_base.split(".")[1])
                need_pout = bool(swa_pat[bid])
        if need_pout:
            pb = pout_q_bytes if gguf_base.endswith(".attn_q") else pout_k_bytes
            assert len(pb) == N * 4, f"pout size mismatch for {gguf_base}: {len(pb)} vs {N * 4}"
            writer.add_tensor(f"{gguf_base}.trellis_pout", [N], GGML_TYPE_I32, N * 4, lambda b=pb: b)
            pout_count += 1
    if pout_count:
        print(f"Added {pout_count} NEOX->NORM RoPE trellis_pout tensors", flush=True)

    # 5. Register plain (non-EXL3) tensors
    plain_count = 0
    if ngram_embed_pref is not None:
        vocab_rows = st.meta(f"{ngram_embed_pref}.trellis")["shape"][0]
        print(f"Decoding EXL3 -eb ngram_codec embedding '{ngram_embed_pref}' ({vocab_rows}x{n_embd}) -> BF16 token_embd.weight", flush=True)
        writer.add_tensor(
            "token_embd.weight",
            [n_embd, vocab_rows],
            GGML_TYPE_BF16,
            vocab_rows * n_embd * 2,
            lambda p=ngram_embed_pref, h=n_embd: dequant_exl3_ngram_embed_to_bf16(st, p, h),
        )
        plain_count += 1
    exl3_prefix_set = {p for p, *_ in exl3_entries}
    for hf_name in sorted(st.tensor_to_file.keys()):
        if hf_name.endswith((".trellis", ".signs", ".suh", ".svh", ".su", ".sv", ".mul1", ".mcg")):
            continue
        if hf_name.endswith(".scale") and hf_name[:-len(".scale")] in exl3_prefix_set:
            continue
        mapped = map_hf_plain_tensor(arch, hf_name, key_prefix)
        if mapped is None:
            if arch == "dflash":
                raise ValueError(f"Unsupported plain tensor '{hf_name}' in DFlash checkpoint")
            continue
        gguf_name, target_type, add_bias = mapped
        meta = st.meta(hf_name)
        shape_hf = meta["shape"]  # row-major [outer, inner]
        dtype_hf = meta["dtype"]
        ne_ggml = list(reversed(shape_hf))
        numel = 1
        for d in shape_hf:
            numel *= d

        if target_type in (GGML_TYPE_BF16, GGML_TYPE_F16) and add_bias == 0.0:
            if dtype_hf == "BF16":
                writer.add_tensor(gguf_name, ne_ggml, GGML_TYPE_BF16, numel * 2, (lambda n=hf_name: st.read_bytes(n)))
            elif dtype_hf == "F16":
                writer.add_tensor(gguf_name, ne_ggml, GGML_TYPE_F16, numel * 2, (lambda n=hf_name: st.read_bytes(n)))
            elif dtype_hf == "F32":
                writer.add_tensor(gguf_name, ne_ggml, GGML_TYPE_F32, numel * 4, (lambda n=hf_name: st.read_bytes(n)))
            else:
                raise ValueError(f"Unsupported plain dtype {dtype_hf} for {hf_name}")
        elif target_type == GGML_TYPE_I32 and dtype_hf == "I32" and add_bias == 0.0:
            writer.add_tensor(gguf_name, ne_ggml, GGML_TYPE_I32, numel * 4, (lambda n=hf_name: st.read_bytes(n)))
        elif target_type == GGML_TYPE_F32:
            if dtype_hf == "BF16":
                writer.add_tensor(gguf_name, ne_ggml, GGML_TYPE_F32, numel * 4,
                                  (lambda n=hf_name, b=add_bias: bf16_bytes_to_f32_bytes(st.read_bytes(n), b)))
            elif dtype_hf == "F16":
                writer.add_tensor(gguf_name, ne_ggml, GGML_TYPE_F32, numel * 4,
                                  (lambda n=hf_name, b=add_bias: f16_bytes_to_f32_bytes(st.read_bytes(n), add_bias=b)))
            elif dtype_hf == "F32":
                writer.add_tensor(gguf_name, ne_ggml, GGML_TYPE_F32, numel * 4,
                                  (lambda n=hf_name, b=add_bias: f32_bytes_add_bias(st.read_bytes(n), b)))
            else:
                raise ValueError(f"Unsupported plain dtype {dtype_hf} for {hf_name}")
        else:
            raise ValueError(f"Unsupported conversion {dtype_hf} -> {target_type} for {hf_name}")
        plain_count += 1

    # Sanity check: ensure required tensors are present
    written_names = {t[0] for t in writer.tensors}
    if arch == "dflash":
        for req in ("fc.weight", "enc.output_norm.weight", "output_norm.weight"):
            assert req in written_names, f"Missing required DFlash tensor '{req}' in converted GGUF"
    else:
        assert "token_embd.weight" in written_names, "Missing required tensor 'token_embd.weight' in converted GGUF"
        if not tc.get("tie_word_embeddings", False):
            assert "output.weight" in written_names, "Missing required tensor 'output.weight' in converted GGUF"

    # 6. Synthesize Muse Glimmer QK-norm weights (absorb qk_scale_factor)
    if arch == "muse-glimmer":
        qk_scale = float(tc.get("qk_scale_factor", 3.87))
        q_norm_bytes = struct.pack(f"<{head_dim}f", *([qk_scale] * head_dim))
        k_norm_bytes = struct.pack(f"<{head_dim}f", *([1.0] * head_dim))
        for i in range(n_layer):
            writer.add_tensor(f"blk.{i}.attn_q_norm.weight", [head_dim], GGML_TYPE_F32, head_dim * 4, lambda b=q_norm_bytes: b)
            writer.add_tensor(f"blk.{i}.attn_k_norm.weight", [head_dim], GGML_TYPE_F32, head_dim * 4, lambda b=k_norm_bytes: b)
        print(f"Synthesized {n_layer * 2} Muse Glimmer QK-norm tensors (qk_scale_factor={qk_scale})", flush=True)

    print(f"Writing GGUF to {out_path} ({len(writer.tensors)} tensors, {len(writer.kvs)} KVs)...", flush=True)
    writer.write()
    print(f"DONE: {out_path} ({os.path.getsize(out_path) / 1e9:.2f} GB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Convert ExLlamaV3 safetensors to llama.cpp GGUF (GGML_TYPE_TRL1..8)")
    ap.add_argument("model_dir", help="Path to EXL3 HuggingFace checkpoint directory")
    ap.add_argument("-o", "--output", required=True, help="Output .gguf file path")
    ap.add_argument("--ref-gguf", default=None,
                    help="Copy tokenizer metadata from this GGUF, excluding the Muse thought separator as a stop token")
    ap.add_argument("--name", default=None, help="Optional general.name metadata override")
    args = ap.parse_args()
    convert(args.model_dir, args.output, ref_gguf=args.ref_gguf, name=args.name)


if __name__ == "__main__":
    main()
