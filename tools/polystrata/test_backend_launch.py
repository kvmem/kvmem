"""Backend selection without a GPU: exercise dry runs and the real launch handoff."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


CAPTURE = "KVMEM_ASYNC_CAPTURE"
RETAIN = "KVMEM_POLY_RETAIN_VIEW"
DIRECT = "KVMEM_POLY_DIRECT_SLOTS"
COMPACT = "KVMEM_POLY_COMPACT_STEP"
FAST = "KVMEM_POLY_QWEN4_FAST_BATCH"
BATCH_KEYS = {CAPTURE, RETAIN, DIRECT, COMPACT, FAST}


def batch_env(config):
    return {k: v for k, v in config["env"].items() if k in BATCH_KEYS}


class BackendLaunch(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="poly backend ")
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        source = root / "source"
        (source / "serve").mkdir(parents=True)
        tokenizer = root / "tokenizer"
        tokenizer.mkdir()
        for path in (root/"worker.exe", root/"model.gguf", source/"serve/server.py", source/"serve/kvmem.py",
                     *(tokenizer/name for name in ("vocab.json", "merges.txt", "tokenizer.json", "token_type.json", "chat_template.jinja"))):
            path.touch()
        spec = importlib.util.spec_from_file_location("poly_launcher", Path(__file__).with_name("server.py"))
        self.launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.launcher)
        self.args = ["server.py", "--source", str(source), "--worker", str(root/"worker.exe"),
                     "--model", str(root/"model.gguf"), "--tokenizer", str(tokenizer)]

    def invoke(self, extra, dry=True, devices=None):
        captured = {}
        def frontend():
            self.frontend_argv = list(sys.argv)
            captured.update(json.loads(Path(sys.argv[sys.argv.index("--config")+1]).read_text(encoding="utf-8")))
            return 0
        query = mock.Mock(return_value=devices) if devices else mock.Mock(side_effect=AssertionError("unexpected NVIDIA query"))
        with mock.patch.object(sys, "argv", self.args + extra + (["--dry-run"] if dry else [])), \
             mock.patch.object(sys, "path", list(sys.path)), \
             mock.patch.dict(sys.modules, {"serve": SimpleNamespace(server=SimpleNamespace(main=frontend))}), \
             mock.patch.object(self.launcher.subprocess, "check_output", query), \
             contextlib.redirect_stdout(io.StringIO()) as out, \
             contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.launcher.main(), 0)
        self.last_stderr = err.getvalue()
        return json.loads(out.getvalue()) if dry else captured

    def test_split_model_keeps_sibling_links_in_worker_args(self):
        root = Path(self.directory.name).resolve()
        links = root / "linked model"
        links.mkdir()
        first = links / "model-00001-of-00002.gguf"
        second = links / "model-00002-of-00002.gguf"
        shared = root / "shared.gguf"
        shared.touch()
        try:
            first.symlink_to(root / "model.gguf")
            second.symlink_to(shared)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Creating symlinks requires Windows Developer Mode")
            raise

        with contextlib.chdir(root):
            self.args[self.args.index("--model") + 1] = str(first.relative_to(root))
            argv = self.invoke(["--gpu", "GPU-12345678"])["args"]
        model = Path(argv[argv.index("--model") + 1])
        self.assertEqual(model, first)
        sibling = model.with_name(model.name.replace("00001", "00002"))
        self.assertTrue(sibling.samefile(shared))

    def test_query_peak_percent_handoff(self):
        base = ["--gpu", "GPU-00000000-0000-0000-0000-000000000001",
                "--draft-method", "none", "--kv-type", "q8_0"]
        layer = base + ["--recall-strategy", "layerwise"]
        qsa = layer + ["--layerwise-query-scorer", "qsa_indexer", "--layerwise-prefill-scorer", "indexer_raw"]
        flag = "--kvmem-query-peak-percent"
        for args in (base, qsa):
            for pct in (None, 0, 25, 50, 75, 100):
                argv = self.invoke(args + ([] if pct is None else ["--query-peak-percent", str(pct)]))["args"]
                self.assertEqual(argv.count(flag), 1)
                self.assertEqual(argv[argv.index(flag) + 1], str(50 if pct is None else pct))
            for invalid in ("-1", "101", "0.5"):
                with self.assertRaises(SystemExit):
                    self.invoke(args + ["--query-peak-percent", invalid])
        for args in (layer, base + ["--query-scorer", "meanq-cosine"],
                     base + ["--score-agg", "max"], base + ["--lrfu"]):
            argv = self.invoke(args)["args"]
            self.assertEqual(argv[argv.index(flag) + 1], "0")
            with self.assertRaises(SystemExit):
                self.invoke(args + ["--query-peak-percent", "25"])

        # Live launch omits --kvmem-query-peak-percent with warning on older workers lacking it in --help,
        # rejects explicit non-default custom percentages on older workers, and preserves it on modern workers.
        hip_base = ["--backend", "hip", "--gpu", "0", "--draft-method", "none", "--kv-type", "q8_0"]
        with mock.patch.object(self.launcher, "_worker_supports_query_peak_percent", return_value=False):
            old_default = self.invoke(hip_base + ["--query-peak-percent", "50"], dry=False)["args"]
            self.assertNotIn(flag, old_default)
            self.assertIn("--kvmem-query-peak-percent", self.last_stderr)
            old_zero = self.invoke(hip_base + ["--query-peak-percent", "0"], dry=False)["args"]
            self.assertNotIn(flag, old_zero)
            with self.assertRaises(SystemExit):
                self.invoke(hip_base + ["--query-peak-percent", "25"], dry=False)
        with mock.patch.object(self.launcher, "_worker_supports_query_peak_percent", return_value=True):
            modern = self.invoke(hip_base + ["--query-peak-percent", "25"], dry=False)["args"]
            self.assertEqual(modern[modern.index(flag) + 1], "25")

    def test_legacy_tool_replay_override(self):
        base = ["--backend", "hip", "--gpu", "0"]
        flag = "--kvmem-legacy-tool-replay"
        for dry in (True, False):
            self.assertNotIn(flag, self.invoke(base, dry=dry)["args"])
            for value, expected in (([], "96"), (["0"], "0"), (["32"], "32"), (["2048"], "2048")):
                argv = self.invoke(base + ["--legacy-tool-replay"] + value, dry=dry)["args"]
                self.assertEqual(argv.count(flag), 1)
                self.assertEqual(argv[argv.index(flag) + 1], expected)
        for extra in (["-1"], ["2049"], ["--no-history-reuse"], ["--recall-strategy", "layerwise"]):
            with self.assertRaises(SystemExit):
                self.invoke(base + ["--legacy-tool-replay"] + extra)

    def test_reasoning_history_default_and_overrides_reach_frontend(self):
        for arch in ('qwen4exp', 'qwen35moe'):
            self.write_arch(arch)
            for flags, expected in (([], arch != 'qwen4exp'), (['--preserve-thinking'], True),
                                    (['--no-preserve-thinking'], False)):
                for dry in (True, False):
                    caps = {'model_architectures': [arch]}
                    with self.subTest(arch=arch, flags=flags, dry=dry), \
                         mock.patch.object(self.launcher, 'probe_worker', return_value=caps):
                        cfg = self.invoke(['--backend', 'hip', '--gpu', '0', *flags], dry=dry)
                        self.assertIs(cfg['preserve_thinking'], expected)
                        self.assertTrue(cfg['client_reasoning_history'])

    def test_mcp_file_reaches_frontend_only(self):
        path = Path(self.directory.name) / 'mcp config.json'
        path.write_text('{"mcpServers": {}}', encoding='utf-8')
        cfg = self.invoke(["--backend", "hip", "--gpu", "0", "--", "--elastic-experts-headroom",
                           "--mcp-config", str(path), "--threads", "4"], dry=False)
        self.assertEqual(self.frontend_argv[-2:], ["--mcp-config", str(path.resolve())])
        self.assertNotIn("--mcp-config", cfg["args"])
        self.assertNotIn(str(path), cfg["args"])
        index = cfg["args"].index("--elastic-experts-headroom")
        self.assertEqual(cfg["args"][index:index + 3], ["--elastic-experts-headroom", "--threads", "4"])

    def test_qwen4_dflash2_requires_verified_worker(self):
        self.write_arch("qwen4exp", tensor="blk.0.attn_q.weight")
        draft = Path(self.directory.name) / 'model.safetensors'
        header = json.dumps({'fc.weight': {'shape': [2048, 10240], 'data_offsets': [0, 2]}}).encode()
        draft.write_bytes(len(header).to_bytes(8, 'little') + header + bytes(2))
        draft.with_name('config.json').write_text(json.dumps({
            'architectures': ['DFlash2DraftModel'], 'block_size': 8, 'hidden_size': 2048,
            'dflash_config': {'target_layer_ids': [19, 23, 27, 31, 35]},
        }), encoding='utf-8')
        args = ['--gpu', 'GPU-12345678', '--kv-type', 'q8_0', '--draft-method', 'dflash2',
                '--draft-model', str(draft)]
        with mock.patch.dict(os.environ, {'STRATA_POLY_DMTP_DIR': ''}):
            for extra, window in [([], 6), (['--mtp-drafts', '7'], 8), (['--mtp-drafts', '1'], 2)]:
                native = self.invoke(args + extra)['args']
                self.assertEqual(native[native.index('--dflash2') + 1], str(draft.resolve()))
                self.assertIn('--kvmem-mtp', native)
                self.assertNotIn('--draft-model', native)
                self.assertEqual(native[native.index('--window') + 1], str(window))
            for extra in (['--concurrency', '9'], ['--backend', 'hip'], ['--mtp-drafts', '0'],
                          ['--kv-type', 'f16'], ['--dmtp-dir', 'auto'], ['--recall-strategy', 'layerwise'],
                          ['--batch-mtp'], ['--', '--dflash2', 'override']):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    self.invoke(args + extra)
            with self.assertRaises(SystemExit):
                self.invoke(args[:-2])
            caps = {'model_architectures': ['qwen4exp'], 'qwen4_dmtp': True}
            with mock.patch.object(self.launcher, 'probe_worker', return_value=caps):
                with self.assertRaises(SystemExit):
                    self.invoke(args, dry=False, devices='0, GPU-12345678\n')
                caps.update(qwen4_dflash2=True, qwen4_dflash2_max_drafts=7,
                            qwen4_dflash2_max_concurrency=1, qwen4_dflash2_kv_formats=['q8_0'])
                cfg = self.invoke(args, dry=False, devices='0, GPU-12345678\n')
                self.assertTrue(cfg['kvmem_dflash2'])
                self.assertFalse(cfg['kvmem_batch_dflash2'])
                self.assertFalse(cfg['kvmem_dmtp'])
                batch = args + ['--concurrency','8']
                with self.assertRaises(SystemExit):
                    self.invoke(batch, dry=False, devices='0, GPU-12345678\n')
                caps.update(qwen4_dflash2_max_concurrency=8)
                cfg = self.invoke(batch, dry=False, devices='0, GPU-12345678\n')
                self.assertEqual(cfg['args'][cfg['args'].index('--batch') + 1], '8')
                self.assertIn('--dflash2', cfg['args'])
                self.assertTrue(cfg['kvmem_batch_dflash2'])
                self.assertNotIn('--batch-mtp', cfg['args'])
                with self.assertRaises(SystemExit):
                    self.invoke(batch + ['--prefill', '1'])
                buckets = 'STRATA_POLY_BATCH_DF2_BUCKETS'
                probe = 'KVMEM_POLY_DF2_BUSY_PROBE'
                with mock.patch.dict(os.environ, {buckets:'', probe:'0', 'KVMEM_POLY_DF2_SCHEDULE':'adaptive'}):
                    self.assertEqual(self.invoke(batch)['env'][buckets], 'default')
                    self.assertNotIn(buckets, self.invoke(args + ['--concurrency','6'])['env'])
                    with mock.patch.dict(os.environ, {probe:'1'}):
                        self.assertNotIn(buckets, self.invoke(batch)['env'])
                    with mock.patch.dict(os.environ, {buckets:'3,3,2,2,1,1,1,1'}):
                        self.assertNotIn(buckets, self.invoke(batch)['env'])
                    with mock.patch.dict(os.environ, {'KVMEM_POLY_DF2_SCHEDULE':'fixed'}):
                        self.assertNotIn(buckets, self.invoke(batch)['env'])
                for key, value in [('KVMEM_POLY_DF2_SCHEDULE','mtp'),('KVMEM_POLY_DF2_GRAPH','yes'),
                                   (probe, 'yes')]:
                    with mock.patch.dict(os.environ, {key:value}), self.assertRaises(SystemExit):
                        self.invoke(batch)
                with mock.patch.dict(os.environ, {'KVMEM_POLY_DF2_SCHEDULE':'adaptive', 'KVMEM_POLY_DF2_GRAPH':'1'}):
                    with self.assertRaises(SystemExit):
                        self.invoke(batch, dry=False, devices='0, GPU-12345678\n')
                    caps['qwen4_dflash2_schedule'] = True
                    with self.assertRaises(SystemExit):
                        self.invoke(batch, dry=False, devices='0, GPU-12345678\n')
                    caps['qwen4_dflash2_slot_graph'] = True
                    configured = self.invoke(batch, dry=False, devices='0, GPU-12345678\n')
                    self.assertTrue(configured['kvmem_batch_dflash2'])
                    self.assertNotIn('--batch-mtp', configured['args'])
                for forbidden in ('STRATA_POLY_BATCH_DF2', 'STRATA_POLY_MULTI_SEG_ATTN'):
                    with mock.patch.dict(os.environ, {forbidden:'0'}), self.assertRaises(SystemExit):
                        self.invoke(batch)
            self.write_arch('qwen35moe')
            with self.assertRaises(SystemExit):
                self.invoke(args)

    def test_nvfp4_kv_requires_qwen4_cuda_and_worker_support(self):
        args = ["--gpu", "GPU-12345678", "--kv-type", "nvfp4", "--draft-method", "none"]
        self.write_arch("qwen35moe", tensor="blk.0.attn_q.weight")
        with self.assertRaises(SystemExit):
            self.invoke(args)
        self.write_arch("qwen4exp", tensor="blk.0.attn_q.weight")
        with self.assertRaises(SystemExit):
            self.invoke(["--backend", "hip", "--gpu", "0", "--kv-type", "nvfp4"])
        with self.assertRaises(SystemExit):
            self.invoke(["--gpu", "GPU-12345678", "--kv-type", "k8v4"])
        caps = {"model_architectures": ["qwen4exp"], "qwen4_dmtp": True}
        devices = "0, GPU-12345678\n"
        with mock.patch.object(self.launcher, "probe_worker", return_value=caps):
            for formats in (None, ["f16", "q8_0"]):
                caps["model_kv_formats"] = {"qwen4exp": formats}
                with self.assertRaises(SystemExit):
                    self.invoke(args, dry=False, devices=devices)
            caps["model_kv_formats"]["qwen4exp"].append("nvfp4")
            for dry in (True, False):
                cfg = self.invoke(args, dry=dry, devices=devices)
                self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "nvfp4")
                self.assertNotIn("--dmtp-weights", cfg["args"])

    def test_layerwise_is_opt_in_even_for_supported_qwen4(self):
        self.write_arch("qwen4exp", tensor="blk.0.attn_q.weight")
        base = ["--gpu", "GPU-12345678", "--kv-type", "q8_0", "--draft-method", "none"]
        profile = {
            "available": True, "current_layer_q": True, "query_replay": False, "position_policy": "original",
            "model_architectures": ["qwen4exp"], "max_devices": 1, "max_concurrency": 1,
            "minimum_reserve_blocks": 3, "parallel_modes": ["single"], "kv_formats": ["f16", "q8_0"],
            "speculative": {"none": {"available": True}},
        }
        caps = {"model_architectures": ["qwen4exp"], "recall_strategy_revision": 1,
                "recall_strategies": {"legacy": {"available": True}, "layerwise": profile}}
        with mock.patch.object(self.launcher, "probe_worker", return_value=caps):
            for dry in (True, False):
                with self.subTest(dry=dry):
                    implicit = self.invoke(base, dry=dry, devices="0, GPU-12345678\n")
                    legacy = self.invoke(base + ["--recall-strategy", "legacy"], dry=dry,
                                         devices="0, GPU-12345678\n")
                    argv = implicit["args"]
                    self.assertEqual(argv, legacy["args"])
                    self.assertEqual(implicit["env"], legacy["env"])
                    self.assertNotIn("--kvmem-recall-strategy", argv)
                    self.assertFalse(any("layerwise" in arg for arg in argv if arg.startswith("--")))
                    for flag, value in (("--kvmem-score-agg", "mean"), ("--kvmem-query-scorer", "page-softmax"),
                                        ("--kvmem-graph-alpha", "0.2")):
                        self.assertEqual(argv[argv.index(flag) + 1], value)
                    enabled = self.invoke(base + ["--recall-strategy", "layerwise"], dry=dry,
                                          devices="0, GPU-12345678\n")["args"]
                    self.assertEqual(enabled[enabled.index("--kvmem-recall-strategy") + 1], "layerwise")
                    self.assertNotIn("--kvmem-query-scorer", enabled)
                    self.assertNotIn("--kvmem-graph-alpha", enabled)

            nvfp4 = ["--gpu", "GPU-12345678", "--kv-type", "nvfp4", "--draft-method", "none",
                     "--recall-strategy", "layerwise"]
            caps["model_kv_formats"] = {"qwen4exp": ["f16", "q8_0", "nvfp4"]}
            with self.assertRaises(SystemExit):
                self.invoke(nvfp4, dry=False, devices="0, GPU-12345678\n")
            profile["kv_formats"].append("nvfp4")
            argv = self.invoke(nvfp4, dry=False, devices="0, GPU-12345678\n")["args"]
            self.assertEqual(argv[argv.index("--kv") + 1], "nvfp4")

            opts = base + ["--recall-strategy", "layerwise", "--layerwise-query-scorer", "qsa_indexer",
                           "--layerwise-prefill-scorer", "indexer_raw", "--layerwise-indexer-half-life", "4096"]
            for caps_update in ({}, {"qsa_indexer": True}):
                profile.update(caps_update)
                with self.assertRaises(SystemExit):
                    self.invoke(opts, dry=False, devices="0, GPU-12345678\n")
            profile["indexer_half_life"] = True
            argv = self.invoke(opts, dry=False, devices="0, GPU-12345678\n")["args"]
            for key, value in (("query-scorer", "qsa_indexer"), ("prefill-scorer", "indexer_raw"),
                               ("indexer-half-life", "4096")):
                name = "--kvmem-layerwise-" + key
                self.assertEqual(argv.count(name), 1)
                self.assertEqual(argv[argv.index(name) + 1], value)

    def test_layerwise_embedded_mtp_uses_verified_window(self):
        self.write_arch("qwen4exp", tensor="blk.0.attn_q.weight")
        options = ["--gpu", "GPU-12345678", "--kv-type", "q8_0", "--recall-strategy", "layerwise",
                   "--draft-method", "mtp", "--mtp-drafts", "3", "--history-reuse",
                   "--layerwise-query-scorer", "qsa_indexer", "--layerwise-prefill-scorer", "indexer_raw",
                   "--layerwise-indexer-half-life", "4096"]
        mtp = {"available": True, "max_draft_tokens": 3, "adaptive": True, "state_modes": ["native"],
               "history_policies": ["first-layer"], "default_history_policy": "first-layer"}
        profile = {
            "available": True, "current_layer_q": True, "query_replay": False, "position_policy": "original",
            "model_architectures": ["qwen4exp"], "max_devices": 1, "max_concurrency": 1,
            "minimum_reserve_blocks": 3, "parallel_modes": ["single"], "kv_formats": ["f16", "q8_0"],
            "qsa_indexer": True, "indexer_half_life": True, "speculative": {"mtp": mtp},
        }
        caps = {"model_architectures": ["qwen4exp"], "recall_strategy_revision": 1,
                "recall_strategies": {"legacy": {"available": True}, "layerwise": profile}}
        with mock.patch.object(self.launcher, "probe_worker", return_value=caps):
            def launch(extra):
                return self.invoke(options + extra, dry=False, devices="0, GPU-12345678\n")
            for extra in ([], ["--layerwise-mtp-history", "first-layer"]):
                config = launch(extra)
                argv = config["args"]
                self.assertEqual(argv[argv.index("--window") + 1], "4")
                self.assertIn("--kvmem-mtp", argv)
                self.assertNotIn("--no-draft", argv)
                self.assertEqual(config["kvmem_mtp_drafts_max"], 3)
                if extra:
                    self.assertEqual(argv[argv.index("--kvmem-layerwise-mtp-history") + 1], "first-layer")
            for extra in (["--layerwise-mtp-history", "upstream-global"],
                          ["--draft-model", str(Path(self.directory.name) / "model.gguf")]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    launch(extra)
            self.assertNotIn("kvmem_working_set", config)
            pins = ["--pin-read-steps", "20", "--pin-reread-steps", "40", "--pin-edit-steps", "20", "--pin-cap", "8192"]
            with self.assertRaises(SystemExit):
                launch(pins)
            profile["working_set_pins"] = True
            with self.assertRaises(SystemExit):
                launch(pins)
            profile["dynamic_pin_budget"] = True
            cfg = launch(pins)
            self.assertEqual(cfg["kvmem_working_set"], {"read_steps": 20, "reread_steps": 40,
                             "edit_steps": 20, "cap_tokens": 8192, "block_tokens": 32, "ratio_ppm": 200000})
            custom = launch(pins[:-2] + ["--pin-ratio", "0.125"])["kvmem_working_set"]
            self.assertEqual(custom["ratio_ppm"], 125000)
            self.assertIsNone(custom["cap_tokens"])
            self.assertNotIn("kvmem_working_set", launch(pins + ["--pin-ratio", "0"]))
            self.assertNotIn("--pin-read-steps", cfg["args"])
            with self.assertRaises(SystemExit):
                launch(["--pin-read-steps", "-1"])
            profile["speculative"].pop("mtp")
            with self.assertRaises(SystemExit):
                launch([])

    def test_layerwise_indexer_options(self):
        base = ["--gpu", "GPU-00000000-0000-0000-0000-000000000001", "--draft-method", "none", "--kv-type", "q8_0"]
        opts = base + ["--recall-strategy", "layerwise"]
        raw = ["--layerwise-prefill-scorer", "indexer_raw"]
        flag = "--layerwise-indexer-half-life"
        for argv in (base + raw, opts + [flag, "32"], opts + raw + [flag, "-1"],
                     opts + raw + [flag, "4294967296"], opts + ["--layerwise-decode-query-rows", "8"]):
            with self.assertRaises(SystemExit):
                self.invoke(argv)
        self.assertNotIn("--kvmem-layerwise-indexer-half-life", self.invoke(opts + raw)["args"])
        for life in ("0", "4096"):
            argv = self.invoke(opts + raw + [flag, life])["args"]
            self.assertEqual(argv[argv.index("--kvmem-layerwise-indexer-half-life") + 1], life)

    def test_layerwise_single_cuda_options(self):
        base = ["--gpu", "GPU-00000000-0000-0000-0000-000000000001",
                "--recall-strategy", "layerwise", "--draft-method", "none", "--kv-type", "q8_0",
                "--kvmem-block-tokens", "64", "--reserve", "1024", "--prefill", "2048",
                "--layerwise-staging-mib", "8", "--layerwise-metadata-mib", "128"]
        for enabled in (True, False):
            flag = "--layerwise-sample-thinking" if enabled else "--no-layerwise-sample-thinking"
            native = "--kvmem-layerwise-sample-thinking" if enabled else "--no-kvmem-layerwise-sample-thinking"
            argv = self.invoke(base + [flag])["args"]
            self.assertIn(native, argv)
            self.assertIn("--no-draft", argv)
            for key, value in (("recall-strategy", "layerwise"), ("layerwise-staging-mib", "8"),
                               ("layerwise-metadata-mib", "128"), ("block-tokens", "64")):
                self.assertEqual(argv[argv.index("--kvmem-" + key) + 1], value)
            for key in ("query-max-tokens", "query-replay-max-tokens", "graph-alpha", "sample-thinking",
                        "score-agg", "lrfu", "query-scorer"):
                self.assertNotIn("--kvmem-" + key, argv)
                self.assertNotIn("--no-kvmem-" + key, argv)
        for extra in (["--concurrency", "2"], ["--kv-type", "int8"], ["--reserve", "128"],
                      ["--layerwise-activation-disk-mib", "1"], ["--backend", "hip", "--gpu", "0"],
                      ["--draft-method", "mtp", "--mtp-drafts", "4"],
                      ["--", "--no-kvmem-layerwise-sample-thinking"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit) as err:
                self.invoke(base + extra, dry=False)
            self.assertEqual(err.exception.code, 2)

    def test_hip_handoff_skips_nvidia_and_keeps_ordinal(self):
        for dry in (True, False):
            for gpu in ("0", "1"):
                with self.subTest(dry=dry, gpu=gpu):
                    cfg = self.invoke(["--backend", "hip", "--gpu", gpu], dry)
                    self.assertEqual((cfg["backend"], cfg["gpu"]), ("hip", int(gpu)))
                    self.assertIn("KVMEM_EXPERIMENTAL", self.last_stderr)
                    self.assertNotIn("CUDA_DEVICE_ORDER", cfg["env"])
                    self.assertNotIn("kvmem_monitor_gpu_uuid", cfg)
                    argv = cfg["args"]
                    self.assertEqual(argv[argv.index("--kvmem-block-tokens")+1], "32")

    def test_default_cuda_and_uuid_mapping_are_preserved(self):
        uuid = "GPU-12345678"
        for backend in ([], ["--backend", "cuda"]):
            cfg = self.invoke(backend + ["--gpu", uuid], False, "7, " + uuid + "\n")
            self.assertEqual((cfg["backend"], cfg["gpu"]), ("cuda", 7))
            self.assertNotIn("KVMEM_EXPERIMENTAL", self.last_stderr)
            self.assertEqual(cfg["env"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
            self.assertEqual(cfg["kvmem_monitor_gpu_uuid"], uuid)

    def test_invalid_device_syntax_is_an_admission_error(self):
        for backend, gpu in (("hip", "-1"), ("hip", "0,1"), ("hip", "GPU-12345678"),
                             ("hip", "2147483648"), ("hip", "9"*100), ("cuda", "0")):
            with self.subTest(backend=backend, gpu=gpu), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.invoke(["--backend", backend, "--gpu", gpu])
                self.assertEqual(error.exception.code, 2)

    def test_gemma_formats_and_external_assistant_reach_worker(self):
        assistant=Path(self.directory.name)/'assistant.gguf'
        assistant.write_bytes(b'GGUF fixture')
        for kv in ('f16','int8','int8k'):
            cfg=self.invoke(['--gpu','GPU-12345678','--kv-type',kv,'--mtp-drafts','3','--draft-model',str(assistant)])
            argv=cfg['args']
            self.assertEqual(argv[argv.index('--kv')+1], 'fp16' if kv=='f16' else kv)
            self.assertEqual(argv[argv.index('--draft-model')+1],str(assistant.resolve()))
            self.assertIn('--kvmem-mtp',argv)

    def test_inkling_fp8_requires_the_worker_contract_and_keeps_kvmem(self):
        uuid = 'GPU-12345678'
        args = ['--gpu', uuid, '--kv-type', 'fp8', '--prefill', '4096', '--reserve', '4096']
        devices = '0, ' + uuid + '\n'
        for supported in (False, True):
            formats = ['f16', 'fp8'] if supported else ['f16']
            capabilities = {'model_kv_formats': {'inkling2_loop': formats}}
            with mock.patch.object(self.launcher, 'probe_worker', return_value=capabilities):
                if not supported:
                    with self.assertRaises(SystemExit):
                        self.invoke(args, dry=False, devices=devices)
                    continue
                cfg = self.invoke(args, dry=False, devices=devices)
                worker_args = cfg['args']
                self.assertEqual(worker_args[worker_args.index('--kv') + 1], 'fp8')
                self.assertEqual(worker_args[worker_args.index('--prompt-batch') + 1], '4096')
                self.assertIn('--kvmem-budget', worker_args)

    def test_inkling_q4_requires_native_single_sequence_cuda_support(self):
        args = ["--gpu", "GPU-12345678", "--kv-type", "q4_0", "--mtp-drafts", "0"]
        devices = "0, GPU-12345678\n"
        for arch in ("inkling2_loop", "inkling2"):
            self.write_arch(arch)
            caps = {"model_kv_formats": {"inkling2_loop": ["f16", "q8_0"]}}
            with mock.patch.object(self.launcher, "probe_worker", return_value=caps):
                with self.assertRaises(SystemExit):
                    self.invoke(args, dry=False, devices=devices)
                caps["model_kv_formats"]["inkling2_loop"].append("q4_0")
                cfg = self.invoke(args, dry=False, devices=devices)
                self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q4_0")
                self.assertIn("--kvmem-budget", cfg["args"])
                self.assertNotIn("--batch", cfg["args"])
            for extra in (["--backend", "hip", "--gpu", "0"], ["--concurrency", "2"]):
                with self.assertRaises(SystemExit):
                    self.invoke(args + extra)
            with mock.patch.dict(os.environ, STRATA_INK_FLASH="0"), self.assertRaises(SystemExit):
                self.invoke(args)
        for arch in ("qwen4exp", "qwen35moe", "gemma4"):
            self.write_arch(arch)
            with self.assertRaises(SystemExit):
                self.invoke(args)

    def test_inkling_q8_requires_the_worker_contract_when_gguf_is_inkling(self):
        import struct
        uuid = 'GPU-12345678'
        devices = '0, ' + uuid + '\n'
        model = Path(self.directory.name) / 'model.gguf'
        key = b'general.architecture'
        val = b'inkling2_loop'
        raw = (struct.pack('<4sIQQ', b'GGUF', 3, 0, 1)
               + struct.pack('<Q', len(key)) + key
               + struct.pack('<IQ', 8, len(val)) + val)
        model.write_bytes(raw)
        args = ['--gpu', uuid, '--kv-type', 'q8_0']
        for supported in (False, True):
            formats = ['f16', 'q8_0'] if supported else ['f16']
            capabilities = {'model_kv_formats': {'inkling2_loop': formats}}
            with mock.patch.object(self.launcher, 'probe_worker', return_value=capabilities):
                if not supported:
                    with self.assertRaises(SystemExit):
                        self.invoke(args, dry=False, devices=devices)
                    continue
                cfg = self.invoke(args, dry=False, devices=devices)
                self.assertEqual(cfg['args'][cfg['args'].index('--kv') + 1], 'q8_0')

    def test_hip_gpu_vision_auto_selects_hip_reader_with_cpu_fallback(self):
        root = Path(self.directory.name)
        cpu_reader = root / 'strata-vision.exe'
        hip_reader = root / 'strata-vision-hip.exe'
        mmproj = root / 'mmproj.gguf'
        for path in (cpu_reader, hip_reader, mmproj):
            path.write_bytes(b'fixture')
        cfg = self.invoke(['--backend', 'hip', '--gpu', '0', '--vision-worker', str(cpu_reader),
                           '--mmproj', str(mmproj), '--vision-device', 'gpu'])
        self.assertEqual(cfg['vision']['exe'], str(hip_reader.resolve()))
        self.assertEqual(cfg['vision']['cpu_exe'], str(cpu_reader.resolve()))
        self.assertTrue(cfg['vision']['gpu'])
        self.assertEqual(cfg['vision']['cuda_device'], 0)
        cfg_cpu = self.invoke(['--backend', 'hip', '--gpu', '0', '--vision-worker', str(cpu_reader),
                               '--mmproj', str(mmproj), '--vision-device', 'cpu'])
        self.assertEqual(cfg_cpu['vision']['exe'], str(cpu_reader.resolve()))
        self.assertNotIn('cpu_exe', cfg_cpu['vision'])
        self.assertFalse(cfg_cpu['vision']['gpu'])
        # Passing strata-vision-hip.exe directly preserves cpu_exe on GPU and switches to strata-vision.exe on CPU.
        cfg_hip_explicit = self.invoke(['--backend', 'hip', '--gpu', '0', '--vision-worker', str(hip_reader),
                                        '--mmproj', str(mmproj), '--vision-device', 'gpu'])
        self.assertEqual(cfg_hip_explicit['vision']['exe'], str(hip_reader.resolve()))
        self.assertEqual(cfg_hip_explicit['vision']['cpu_exe'], str(cpu_reader.resolve()))
        cfg_hip_to_cpu = self.invoke(['--backend', 'hip', '--gpu', '0', '--vision-worker', str(hip_reader),
                                      '--mmproj', str(mmproj), '--vision-device', 'cpu'])
        self.assertEqual(cfg_hip_to_cpu['vision']['exe'], str(cpu_reader.resolve()))
        self.assertNotIn('cpu_exe', cfg_hip_to_cpu['vision'])
        self.assertFalse(cfg_hip_to_cpu['vision']['gpu'])
        # HIP-only layout (no sibling strata-vision.exe) works without cpu_exe.
        cpu_reader.unlink()
        cfg_hip_only = self.invoke(['--backend', 'hip', '--gpu', '0', '--vision-worker', str(hip_reader),
                                    '--mmproj', str(mmproj), '--vision-device', 'gpu'])
        self.assertEqual(cfg_hip_only['vision']['exe'], str(hip_reader.resolve()))
        self.assertNotIn('cpu_exe', cfg_hip_only['vision'])
        self.assertTrue(cfg_hip_only['vision']['gpu'])

    def test_vision_elastic_overlay_flags_and_boundaries(self):
        root = Path(self.directory.name)
        vision_exe = root / 'strata-vision.exe'
        mmproj = root / 'mmproj.gguf'
        for path in (vision_exe, mmproj):
            path.write_bytes(b'fixture')
        uuid = 'GPU-12345678'
        base = ['--gpu', uuid, '--vision-worker', str(vision_exe), '--mmproj', str(mmproj)]

        # Overlay default: GPU + --vision-elastic auto-tunes elastic_mib (1536 MiB at 1024 tokens)
        cfg_overlay_default = self.invoke(base + ['--vision-device', 'gpu', '--vision-elastic'])
        self.assertTrue(cfg_overlay_default['vision']['gpu'])
        self.assertEqual(cfg_overlay_default['vision']['cuda_device'], 0)
        self.assertIs(cfg_overlay_default['vision']['elastic'], True)
        self.assertEqual(cfg_overlay_default['vision']['elastic_mib'], 1536)
        self.assertNotIn('elastic_idle_s', cfg_overlay_default['vision'])

        # Higher --vision-tokens scales default elastic_mib smoothly
        cfg_overlay_4k = self.invoke(base + ['--vision-device', 'gpu', '--vision-elastic', '--vision-tokens', '4096'])
        self.assertEqual(cfg_overlay_4k['vision']['elastic_mib'], 1984)

        # Larger mmproj file scales default elastic_mib cleanly above file size + 640 MiB
        class _FakeStat:
            st_size = 1200 * 1024 * 1024
        with mock.patch.object(Path, 'stat', return_value=_FakeStat()):
            self.assertEqual(self.launcher.default_vision_elastic_mib(mmproj, 1024), 1856)

        # Overlay explicit overrides: --vision-idle-s and --vision-elastic-mib
        cfg_overlay = self.invoke(base + ['--vision-device', 'gpu', '--vision-elastic',
                                          '--vision-idle-s', '15', '--vision-elastic-mib', '2048'])
        self.assertTrue(cfg_overlay['vision']['gpu'])
        self.assertEqual(cfg_overlay['vision']['cuda_device'], 0)
        self.assertIs(cfg_overlay['vision']['elastic'], True)
        self.assertEqual(cfg_overlay['vision']['elastic_idle_s'], 15.0)
        self.assertEqual(cfg_overlay['vision']['elastic_mib'], 2048)

        # Resident: GPU without --vision-elastic explicitly pins elastic=False
        cfg_resident = self.invoke(base + ['--vision-device', 'gpu'])
        self.assertTrue(cfg_resident['vision']['gpu'])
        self.assertEqual(cfg_resident['vision']['cuda_device'], 0)
        self.assertIs(cfg_resident['vision']['elastic'], False)
        self.assertNotIn('elastic_mib', cfg_resident['vision'])

        # CPU: supports --vision-idle-s without --vision-elastic
        cfg_cpu = self.invoke(base + ['--vision-device', 'cpu', '--vision-idle-s', '30'])
        self.assertFalse(cfg_cpu['vision']['gpu'])
        self.assertEqual(cfg_cpu['vision']['elastic_idle_s'], 30.0)
        self.assertNotIn('elastic_mib', cfg_cpu['vision'])

        for placement, flags in [('overlay', ['--vision-device', 'gpu', '--vision-elastic']),
                                 ('resident', ['--vision-device', 'gpu']), ('cpu', ['--vision-device', 'cpu'])]:
            cfg = self.invoke(base + flags + ['--recall-strategy', 'layerwise'])
            self.assertEqual(cfg['vision']['gpu'], placement != 'cpu')
            self.assertEqual(cfg['vision'].get('elastic', False), placement == 'overlay')
            self.assertIn('--kvmem-recall-strategy', cfg['args'])

        # Rejected combinations
        rejected_cases = [
            ['--backend', 'hip', '--gpu', '0', '--vision-worker', str(vision_exe), '--mmproj', str(mmproj),
             '--vision-device', 'gpu', '--vision-elastic'],
            base + ['--vision-device', 'cpu', '--vision-elastic'],
            ['--gpu', uuid, '--vision-device', 'gpu', '--vision-elastic'],
            base + ['--vision-device', 'gpu', '--vision-elastic-mib', '1536'],
            base + ['--vision-device', 'gpu', '--vision-elastic', '--vision-elastic-mib', '128'],
            base + ['--vision-device', 'gpu', '--vision-idle-s', '15'],
            base + ['--vision-device', 'gpu', '--vision-elastic', '--vision-idle-s', '0'],
        ]
        for bad in rejected_cases:
            with self.subTest(bad=bad), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as err:
                    self.invoke(bad)
                self.assertEqual(err.exception.code, 2)

    def write_arch(self, arch, *, tensor=None):
        model = Path(self.directory.name) / 'model.gguf'
        key = b'general.architecture'
        val = arch.encode('utf-8')
        raw = (struct.pack('<4sIQQ', b'GGUF', 3, int(tensor is not None), 1)
               + struct.pack('<Q', len(key)) + key
               + struct.pack('<IQ', 8, len(val)) + val)
        if tensor is not None:
            # Layerwise checks the model through Inspection, including the tensor table.
            name = tensor.encode('utf-8')
            raw += struct.pack('<Q', len(name)) + name + struct.pack('<IQIQ', 1, 1, 0, 0)
            raw += b'\0' * (-len(raw) % 32 + 4)
        model.write_bytes(raw)

    def test_async_capture_follows_worker_capacity_and_preserves_drafting(self):
        self.write_arch("qwen4exp")
        uuid = "GPU-12345678"
        options = ["--gpu", uuid, "--kv-type", "q8_0", "--mtp-drafts", "3"]
        caps = {"model_architectures": ["qwen4exp"]}
        with mock.patch.dict(os.environ), mock.patch.object(self.launcher, "probe_worker", return_value=caps):
            for key in BATCH_KEYS:
                os.environ.pop(key, None)
            for n in (1, 2, 4, 8, 1):
                with self.subTest(concurrency=n):
                    argv = options + ["--concurrency", str(n)]
                    preview = self.invoke(argv)
                    live = self.invoke(argv, dry=False, devices="0, " + uuid + "\n")
                    expected = {}
                    if n > 1:
                        expected = {CAPTURE: "1", RETAIN: "1"}
                        if os.name == "nt":
                            expected.update({FAST: "1", COMPACT: "1"})
                    for cfg in (preview, live):
                        self.assertEqual(batch_env(cfg), expected)
                        self.assertIn("--kvmem-mtp", cfg["args"])
                        self.assertNotIn("--batch-mtp", cfg["args"])
                        i = cfg["args"].index("--kvmem-sessions")
                        self.assertEqual(int(cfg["args"][i+1]), max(4, n+1))
                    self.assertTrue(BATCH_KEYS.isdisjoint(os.environ))

    def test_qwen4_batch_mtp_launch(self):
        self.write_arch("qwen4exp")
        base = ["--gpu", "GPU-12345678", "--kv-type", "q8_0"]
        caps = {"model_architectures": ["qwen4exp"]}
        with mock.patch.object(self.launcher, "probe_worker", return_value=caps):
            for n in (2, 4, 8):
                options = base + ["--concurrency", str(n), "--mtp-drafts", "3"]
                preview = self.invoke(options + ["--batch-mtp"])
                self.assertIs(preview["kvmem_batch_mtp"], True)
                self.assertEqual(preview["args"].count("--batch-mtp"), 1)
                self.assertIn("--kvmem-mtp", preview["args"])
                self.assertEqual(preview["args"][preview["args"].index("--window") + 1], "4")
            with self.assertRaises(SystemExit):
                self.invoke(options + ["--batch-mtp"], dry=False)
            caps["qwen4_batch_mtp"] = True
            for extra in (["--batch-mtp"], ["--", "--batch-mtp", "--batch-mtp-cap", "4"]):
                live = self.invoke(options + extra, dry=False, devices="0, GPU-12345678\n")
                self.assertEqual(live["args"].count("--batch-mtp"), 1)
                self.assertIn("--kvmem-mtp", live["args"])
            self.assertIn("--batch-mtp-cap", live["args"])

    def test_nvfp4_batch_mtp_requires_combined_worker_capability(self):
        self.write_arch("qwen4exp")
        args = ["--gpu", "GPU-12345678", "--kv-type", "nvfp4", "--concurrency", "2", "--mtp-drafts", "3"]
        caps = {"model_architectures": ["qwen4exp"], "model_kv_formats": {"qwen4exp": ["nvfp4"]},
                "qwen4_batch_mtp": True}
        devices = "0, GPU-12345678\n"
        with mock.patch.object(self.launcher, "probe_worker", return_value=caps):
            for formats in (None, ["q8_0"], "nvfp4"):
                if formats is not None:
                    caps["qwen4_batch_mtp_kv_formats"] = formats
                with self.assertRaises(SystemExit):
                    self.invoke(args + ["--batch-mtp"], dry=False, devices=devices)
            caps["qwen4_batch_mtp_kv_formats"] = ["q8_0", "nvfp4"]
            for flags in (["--batch-mtp"], ["--", "--batch-mtp"]):
                live = self.invoke(args + flags, dry=False, devices=devices)
                self.assertIn("--kvmem-mtp", live["args"])
                self.assertEqual(live["args"].count("--batch-mtp"), 1)
                self.assertEqual(live["args"][live["args"].index("--kv") + 1], "nvfp4")
            with mock.patch.dict(os.environ, STRATA_BATCH_MTP="1"):
                self.assertIn("--batch-mtp", self.invoke(args, dry=False, devices=devices)["args"])
            self.assertNotIn("--batch-mtp", self.invoke(args, dry=False, devices=devices)["args"])

    def test_inkling_quantized_dspark_requires_capability(self):
        root = Path(self.directory.name)
        draft = root / 'dspark.gguf'
        self.write_arch('dflash', tensor='markov_w1.weight')
        data = (root / 'model.gguf').read_bytes()
        info = struct.pack('<IQIQ', 1, 1, 0, 0)
        offset = data.index(info, data.index(b'markov_w1.weight'))
        draft.write_bytes(data[:offset] + struct.pack('<IQIQ', 1, 32, 8, 0) + data[offset+len(info):] + bytes(34))
        self.write_arch('inkling2')
        args = ['--gpu', 'GPU-12345678', '--mtp-drafts', '3', '--draft-model', str(draft)]
        caps = {'inkling2_dspark': True, 'inkling2_dspark_batch': True}
        with mock.patch.object(self.launcher, 'probe_worker', return_value=caps):
            with self.assertRaises(SystemExit):
                self.invoke(args, dry=False, devices='0, GPU-12345678\n')
            caps['inkling2_dspark_q8'] = True
            cfg = self.invoke(args, dry=False, devices='0, GPU-12345678\n')
            self.assertIn(str(draft.resolve()), cfg['args'])

    def test_batch_mtp_limit_and_curated_vocab(self):
        self.write_arch("qwen4exp")
        root = Path(self.directory.name)
        preset = root / "source/data/draft_vocab.bin"
        preset.parent.mkdir()
        preset.write_bytes(struct.pack("<iii", 2, 0, 7))
        base = ["--gpu", "GPU-12345678", "--concurrency", "4", "--kv-type", "q8_0", "--mtp-drafts", "2"]
        options = ["--batch-mtp", "--batch-mtp-cap", "2", "--draft-vocab-file", "en-cjk"]
        caps = {"model_architectures": ["qwen4exp"], "qwen4_batch_mtp": True}
        with mock.patch.object(self.launcher, "probe_worker", return_value=caps):
            for feature in ("qwen4_batch_mtp_cap", "qwen4_draft_vocab_file"):
                with self.assertRaises(SystemExit):
                    self.invoke(base + options, dry=False, devices="0, GPU-12345678\n")
                caps[feature] = True
            for flags in (options, ["--", *options]):
                argv = self.invoke(base + flags, dry=False, devices="0, GPU-12345678\n")["args"]
                for key, value in (("--batch-mtp-cap", "2"), ("--draft-vocab-file", str(preset.resolve()))):
                    self.assertEqual(argv.count(key), 1)
                    self.assertEqual(argv[argv.index(key) + 1], value)
        default = self.invoke(base)["args"]
        self.assertNotIn("--batch-mtp-cap", default)
        self.assertNotIn("--draft-vocab-file", default)
        auto = self.invoke(base + ["--batch-mtp", "--batch-mtp-cap", "0"])["args"]
        self.assertEqual(auto[auto.index("--batch-mtp-cap")+1], "0")
        for flags in (["--batch-mtp-cap", "1"], ["--batch-mtp", "--batch-mtp-cap", "5"],
                      ["--batch-mtp", "--batch-mtp-cap", "-1"], ["--batch-mtp", "--batch-mtp-cap", "9"],
                      [*options, "--", "--batch-mtp-cap", "1"], [*options, "--", "--draft-vocab", "8"],
                      ["--draft-vocab-file", "en-cjk", "--mtp-drafts", "0"]):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.invoke(base + flags)
        for contents in (b"", b"x", struct.pack("<i", -1), struct.pack("<ii", 2, 2)):
            preset.write_bytes(contents)
            with self.assertRaises(SystemExit):
                self.invoke(base + options)
        preset.write_bytes(struct.pack("<i", 5))
        with self.assertRaises(ValueError):
            self.launcher.draft_vocab_path(str(preset), root, {"tokenizer.ggml.tokens": {"count": 5}})
        self.write_arch("qwen35moe")
        with self.assertRaises(SystemExit):
            self.invoke(base + ["--draft-vocab-file", str(preset)])

    def test_batch_mtp_console_contract(self):
        from launcher.config import normalize
        from launcher.worker import require_launch_features

        def validate(backend, args):
            payload = {"schema_version": 1, "parameters": {"Backend": backend, "WorkerArgs": args}}
            return normalize(payload, ["polystrata", "llamacpp", "ninfer"])["parameters"]

        flags = ["--elastic-experts-headroom", "--batch-mtp"]
        params = validate("polystrata", flags)
        self.assertEqual(params["WorkerArgs"], flags)
        with self.assertRaisesRegex(ValueError, "batch-mtp"):
            require_launch_features({}, params)
        require_launch_features({"qwen4_batch_mtp": True}, params)
        for backend in ("llamacpp", "ninfer"):
            with self.assertRaises(ValueError):
                validate(backend, ["--batch-mtp"])
        with self.assertRaises(ValueError):
            validate("polystrata", flags + ["--batch-mtp"])

    def test_batch_mtp_requires_compatible_model_and_options(self):
        gpu = ["--gpu", "GPU-12345678"]
        base = gpu + ["--batch-mtp", "--concurrency", "2", "--kv-type", "q8_0", "--mtp-drafts", "1"]
        self.write_arch("qwen35moe")
        with self.assertRaises(SystemExit):
            self.invoke(base)
        self.write_arch("qwen4exp")
        for extra in (["--concurrency", "1"], ["--kv-type", "f16"], ["--kv-type", "q4_0"], ["--mtp-drafts", "0"],
                      ["--backend", "hip", "--gpu", "0"], ["--prefill", "2"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.invoke(base + extra)
        with mock.patch.dict(os.environ, STRATA_BATCH_MTP="1"):
            with self.assertRaises(SystemExit):
                self.invoke(gpu)
            self.assertIn("--batch-mtp", self.invoke(base)["args"])

    def test_async_capture_exclusions_and_overrides(self):
        gpu = ["--gpu", "GPU-12345678"]
        batch = ["--concurrency", "4", "--kv-type", "q8_0"]
        with mock.patch.dict(os.environ):
            for key in BATCH_KEYS:
                os.environ.pop(key, None)
            for arch in (None, "gemma4", "qwen35moe"):
                if arch:
                    self.write_arch(arch)
                self.assertEqual(batch_env(self.invoke(gpu + batch)), {})
            self.write_arch("qwen4exp")
            for argv in (gpu + ["--concurrency", "2", "--kv-type", "f16"],
                         ["--backend", "hip", "--gpu", "0"] + batch,
                         gpu + batch + ["--disk-path", self.directory.name, "--disk-mib", "512"]):
                with self.subTest(args=argv):
                    self.assertEqual(batch_env(self.invoke(argv)), {})
            expected = {CAPTURE: "1", COMPACT: "1"}
            if os.name == "nt":
                expected[FAST] = "1"
            self.assertEqual(batch_env(self.invoke(gpu + batch + ["--retained-sessions", "1"])), expected)
            expected.update({DIRECT: "1", RETAIN: "1"})
            self.assertEqual(batch_env(self.invoke(gpu + batch)), expected)
            os.environ.update({RETAIN: "0", DIRECT: "0", COMPACT: "0", FAST: "0"})
            self.assertEqual(batch_env(self.invoke(gpu + batch)),
                             {k: "1" if k == CAPTURE else "0" for k in BATCH_KEYS})
            for key in BATCH_KEYS:
                os.environ.pop(key, None)
            os.environ[CAPTURE] = "0"
            self.assertEqual(batch_env(self.invoke(gpu + batch)), {CAPTURE: "0"})
            os.environ[FAST] = "1"
            self.assertEqual(batch_env(self.invoke(gpu + batch)), {CAPTURE: "0", FAST: "1"})
            os.environ[CAPTURE] = "1"
            self.assertEqual(batch_env(self.invoke(gpu)), {CAPTURE: "1", FAST: "1"})

    def test_compact_mtp_replay_requires_windows_fast_batch(self):
        args = SimpleNamespace(concurrency=2, backend="cuda", kv_type="q8_0", disk_mib=0,
                               recall_strategy="legacy", draft_model=None, mtp_drafts=3,
                               history_reuse=True, retained_sessions=4)
        resolve = self.launcher.batch_optimization_env
        with mock.patch.dict(os.environ, {}, clear=True):
            common = {CAPTURE: "1", RETAIN: "1"}
            self.assertEqual(resolve(args, "qwen4exp", windows=False), common)
            self.assertEqual(resolve(args, "qwen4exp", windows=True), {**common, FAST: "1", COMPACT: "1"})
            os.environ[FAST] = "0"
            self.assertEqual(resolve(args, "qwen4exp", windows=True), {**common, FAST: "0"})
            os.environ[COMPACT] = "1"
            self.assertEqual(resolve(args, "qwen4exp", windows=True), {**common, FAST: "0", COMPACT: "1"})

    def test_qwen4_preserves_xhigh_sets_arch_and_enforces_guards(self):
        for arch, expected_alias in (('qwen4exp', 'kvmem-polystrata-qwen4'),
                                     ('gemma4', 'kvmem-polystrata-gemma4'),
                                     ('inkling2_loop', 'kvmem-polystrata-inkling2'),
                                     ('qwen35moe', 'kvmem-polystrata-qwen35')):
            self.write_arch(arch)
            cfg_alias = self.invoke(['--backend', 'hip', '--gpu', '0'])
            self.assertEqual(cfg_alias['model_name'], expected_alias)
        self.write_arch('qwen4exp')
        self.assertEqual(self.invoke(['--backend', 'hip', '--gpu', '0', '--model-alias', 'custom-q4'])['model_name'], 'custom-q4')
        for requested, expected in (('xhigh', 'xhigh'), ('max', 'xhigh'), ('medium', 'high'), ('minimal', 'low')):
            cfg = self.invoke(['--backend', 'hip', '--gpu', '0', '--reasoning-effort', requested])
            self.assertEqual(cfg['arch'], 'qwen4exp')
            self.assertEqual(cfg['model_name'], 'kvmem-polystrata-qwen4')
            self.assertEqual(cfg['reasoning_effort'], expected)
        cfg_on = self.invoke(['--backend', 'hip', '--gpu', '0', '--thinking-mode', 'on'])
        self.assertEqual(cfg_on['arch'], 'qwen4exp')
        self.assertEqual(cfg_on['reasoning_effort'], 'high')
        draft = Path(self.directory.name) / 'draft.gguf'
        draft.write_bytes(b'GGUF')
        with self.assertRaises(SystemExit):
            self.invoke(['--backend', 'hip', '--gpu', '0', '--mtp-drafts', '2', '--draft-model', str(draft)])

        # Valid external homogeneous MTP GGUF (both blk.<n_layer> and blk.0 sidecar) is accepted and forwarded
        def write_mtp_gguf(path, arch, tensor_name):
            key = b'general.architecture'
            val = arch.encode('utf-8')
            tname = tensor_name.encode('utf-8')
            raw = (struct.pack('<4sIQQ', b'GGUF', 3, 1, 1)
                   + struct.pack('<Q', len(key)) + key + struct.pack('<IQ', 8, len(val)) + val
                   + struct.pack('<Q', len(tname)) + tname + struct.pack('<IQIQ', 1, 4, 0, 0))
            raw += b'\0' * (-len(raw) % 32) + b'\0' * 16
            path.write_bytes(raw)

        ext_mtp = Path(self.directory.name) / 'qwen4-mtp-blk0.gguf'
        write_mtp_gguf(ext_mtp, 'qwen4exp', 'blk.0.nextn.eh_proj.weight')
        cfg_ext = self.invoke(['--backend', 'hip', '--gpu', '0', '--mtp-drafts', '2', '--draft-model', str(ext_mtp)])
        self.assertIn('--draft-model', cfg_ext['args'])
        self.assertEqual(cfg_ext['args'][cfg_ext['args'].index('--draft-model') + 1], str(ext_mtp.resolve()))

        bad_arch_mtp = Path(self.directory.name) / 'dflash-draft.gguf'
        write_mtp_gguf(bad_arch_mtp, 'dflash', 'blk.0.nextn.eh_proj.weight')
        with self.assertRaises(SystemExit):
            self.invoke(['--backend', 'hip', '--gpu', '0', '--mtp-drafts', '2', '--draft-model', str(bad_arch_mtp)])

        for forbidden in ('--dflash2', '--basinkv', '--kv-sparse', '--kv-resident'):
            with self.assertRaises(SystemExit):
                self.invoke(['--backend', 'hip', '--gpu', '0', '--', forbidden])
        uuid = 'GPU-12345678'
        devices = '0, ' + uuid + '\n'
        for supported in (False, True):
            caps = {'model_architectures': ['qwen35moe', 'gemma4', 'qwen4exp'] if supported else ['qwen35moe', 'gemma4']}
            with mock.patch.object(self.launcher, 'probe_worker', return_value=caps):
                if not supported:
                    with self.assertRaises(SystemExit):
                        self.invoke(['--gpu', uuid, '--kv-type', 'q8_0'], dry=False, devices=devices)
                    continue
                cfg = self.invoke(['--gpu', uuid, '--kv-type', 'q8_0'], dry=False, devices=devices)
                self.assertEqual(cfg['arch'], 'qwen4exp')
        for ext_ok in (False, True):
            caps = {'model_architectures': ['qwen35moe', 'gemma4', 'qwen4exp'], 'external_mtp_gguf': ext_ok}
            with mock.patch.object(self.launcher, 'probe_worker', return_value=caps):
                if not ext_ok:
                    with self.assertRaises(SystemExit):
                        self.invoke(['--gpu', uuid, '--kv-type', 'q8_0', '--mtp-drafts', '2', '--draft-model', str(ext_mtp)],
                                    dry=False, devices=devices)
                    continue
                cfg = self.invoke(['--gpu', uuid, '--kv-type', 'q8_0', '--mtp-drafts', '2', '--draft-model', str(ext_mtp)],
                                  dry=False, devices=devices)
                self.assertIn('--draft-model', cfg['args'])


if __name__ == "__main__":
    unittest.main()
