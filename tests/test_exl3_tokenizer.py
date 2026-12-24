"""Exercise the EXL3 converter's tokenizer paths without model weights."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


script = Path(__file__).resolve().parents[1] / "tools" / "convert-exl3-to-gguf.py"
spec = importlib.util.spec_from_file_location("convert_exl3", script)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)

EOM = "tokenizer.ggml.eom_token_id"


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


if __name__ == "__main__":
    unittest.main()
