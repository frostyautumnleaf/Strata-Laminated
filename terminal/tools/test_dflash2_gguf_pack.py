"""A DFlash2 drafter given as a GGUF (architecture `dflash`, Unsloth's dflash-Qwen4-35B-A3B-Q4_K_M.gguf) becomes the engine's DF2P pack: the names the engine reads, the taps one layer
before the GGUF's, the storage the engine accepts, and a run config that names the GGUF gets the pack made at the start.  A synthetic file of the real file's shape (small sizes): no model is read.

    python -m pytest tools/test_dflash2_gguf_pack.py
"""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import dflash2_gguf_pack as G  # noqa: E402
from strata_control import drafting  # noqa: E402

N, L, I, HEADS, KV, HD, RANK, VOCAB, GROUP, LAYERS = 64, 2, 96, 4, 2, 32, 32, 128, 16, [2, 3, 4]


def make_gguf(path: Path, arch="dflash"):
    w = G.gguf.GGUFWriter(str(path), arch)
    p = "dflash."
    w.add_uint32(p + "block_count", L)
    w.add_uint32(p + "embedding_length", N)
    w.add_uint32(p + "feed_forward_length", I)
    w.add_uint32(p + "attention.head_count", HEADS)
    w.add_uint32(p + "attention.head_count_kv", KV)
    w.add_uint32(p + "attention.key_length", HD)
    w.add_float32(p + "rope.freq_base", 1e7)
    w.add_float32(p + "attention.layer_norm_rms_epsilon", 1e-6)
    w.add_uint32(p + "block_size", 8)
    w.add_uint32(p + "conv_kernel_size", 2)
    w.add_uint32(p + "conv_group_size", GROUP)
    w.add_uint32(p + "selector_rank", RANK)
    w.add_uint32(p + "selector_top_k", 4)
    w.add_array(p + "target_layers", LAYERS)
    w.add_uint32(p + "attention.sliding_window", 128)
    w.add_uint32("tokenizer.ggml.mask_token_id", 7)
    rng = np.random.default_rng(3)
    r = lambda *shape: (rng.standard_normal(shape) * 0.1).astype(np.float32)
    tens = {"fc.weight": r(N, len(LAYERS) * N), "enc.output_norm.weight": r(N), "output_norm.weight": r(N),
            "selector_hidden.weight": r(RANK, N), "selector_predecessor.weight": r(VOCAB, RANK), "selector_successor.weight": r(VOCAB, RANK)}
    conv = 4 * (N // GROUP)
    for l in range(L):
        b = "blk.%d." % l
        for n, shape in (("attn_q", (HEADS * HD, N)), ("attn_k", (KV * HD, N)), ("attn_v", (KV * HD, N)), ("attn_output", (N, HEADS * HD)), ("ffn_gate", (I, N)), ("ffn_up", (I, N)),
                         ("ffn_down", (N, I)), ("attn_conv_proj", (conv, N)), ("ffn_conv_proj", (conv, N))):
            tens[b + n + ".weight"] = r(*shape)
        for n, shape in (("attn_norm", (N,)), ("ffn_norm", (N,)), ("attn_q_norm", (HD,)), ("attn_k_norm", (HD,))):
            tens[b + n + ".weight"] = r(*shape)
        tens[b + "attn_conv_base"] = r(2, 2, N)
        tens[b + "ffn_conv_base"] = r(2, 2, N)
    for name, a in tens.items():
        w.add_tensor(name, a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return tens


def read_pack(path: Path):
    raw = path.read_bytes()
    assert raw[:4] == b"DF2P"
    version, n = struct.unpack_from("<II", raw, 4)
    cfg, tensors = {}, {}
    for line in raw[12:12 + n].decode().splitlines():
        w = line.split()
        if w and w[0] == "cfg":
            cfg[w[1]] = w[2]
        elif w and w[0] == "t":
            tensors[w[1]] = (w[2], int(w[3]), int(w[4]), int(w[5]), int(w[6]))
    return version, cfg, tensors, raw[12 + n:]


class Convert(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.src = self.dir / "dflash-test.gguf"
        self.tens = make_gguf(self.src)

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_pack_has_the_engines_names_shapes_and_the_taps_one_layer_before(self):
        out = self.dir / "o.pack"
        G.convert(self.src, out, say=lambda *_: None)
        version, cfg, t, data = read_pack(out)
        self.assertEqual(version, 1)
        self.assertEqual((cfg["hidden"], cfg["layers"], cfg["heads"], cfg["kv_heads"], cfg["head_dim"], cfg["inter"], cfg["vocab"], cfg["mask_token"]), (str(N), str(L), str(HEADS), str(KV), str(HD), str(I), str(VOCAB), "7"))
        self.assertEqual(cfg["taps"], "1,2,3")                     # the GGUF's target_layers 2,3,4: llama.cpp counts the layer whose input is read
        self.assertEqual(t["fc.weight"][:3], ("q8_0", N, len(LAYERS) * N))
        self.assertEqual(t["hidden_norm.weight"][:3], ("f32", N, 1))
        self.assertEqual(t["layers.1.attention_conv.base_kernel"][:3], ("f32", 4, N))      # [2, 2, N] folded as the checkpoint's: 4 rows of N
        self.assertEqual(t["layers.0.attention_conv.kernel_projection.weight"][:3], ("q8_0", 4 * (N // GROUP), N))
        self.assertEqual(t["layers.0.self_attn.k_proj.weight"][:3], ("q8_0", KV * HD, N))
        self.assertEqual(t["candidate_selector.predecessor_codebook"][:3], ("bf16", VOCAB, RANK))
        want = {"fc.weight", "hidden_norm.weight", "norm.weight", "candidate_selector.hidden_projection.weight", "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}
        for l in range(L):
            p = "layers.%d." % l
            want |= {p + n for n in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
                                     "mlp.down_proj.weight", "attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight", "attention_conv.base_kernel", "mlp_conv.base_kernel",
                                     "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight")}
        self.assertEqual(set(t), want)

    def test_the_values_are_the_files_values_in_the_same_order(self):
        out = self.dir / "o.pack"
        G.convert(self.src, out, say=lambda *_: None)
        _v, _c, t, data = read_pack(out)
        dtype, rows, cols, off, nbytes = t["layers.1.attention_conv.base_kernel"]
        got = np.frombuffer(data[off:off + nbytes], dtype="<f4").reshape(2, 2, N)
        np.testing.assert_array_equal(got, self.tens["blk.1.attn_conv_base"])
        dtype, rows, cols, off, nbytes = t["norm.weight"]
        np.testing.assert_array_equal(np.frombuffer(data[off:off + nbytes], dtype="<f4"), self.tens["output_norm.weight"])
        dtype, rows, cols, off, nbytes = t["layers.0.mlp.down_proj.weight"]       # Q8_0: 34 bytes a block of 32
        blk = np.frombuffer(data[off:off + nbytes], dtype=np.uint8).reshape(rows, cols // 32, 34)
        d = blk[..., :2].copy().view(np.float16).astype(np.float32)
        q = blk[..., 2:].view(np.int8).astype(np.float32)
        back = (d * q).reshape(rows, cols)
        self.assertLess(np.abs(back - self.tens["blk.0.ffn_down.weight"]).max(), 0.01)
        dtype, rows, cols, off, nbytes = t["candidate_selector.successor_codebook"]       # bfloat16 of the same values
        bits = np.frombuffer(data[off:off + nbytes], dtype=np.uint16).astype(np.uint32) << 16
        np.testing.assert_allclose(bits.view(np.float32).reshape(rows, cols), self.tens["selector_successor.weight"], rtol=1 / 128, atol=1e-8)

    def test_q4_options_change_only_the_storage(self):
        out = self.dir / "q.pack"
        G.convert(self.src, out, say=lambda *_: None, q4=True, q4_selector=True)
        _v, _c, t, _d = read_pack(out)
        self.assertEqual(t["fc.weight"][0], "q4_0")
        self.assertEqual(t["candidate_selector.predecessor_codebook"][0], "q4_0")
        self.assertEqual(t["norm.weight"][0], "f32")

    def test_a_file_of_another_architecture_is_refused_and_no_pack_is_left(self):
        other = self.dir / "other.gguf"
        make_gguf(other, arch="llama")
        with self.assertRaises(G.NotADflashGguf):
            G.convert(other, self.dir / "x.pack", say=lambda *_: None)
        self.assertFalse((self.dir / "x.pack").exists())
        self.assertFalse(G.is_dflash_gguf(other))
        self.assertTrue(G.is_dflash_gguf(self.src))


class RunConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.src = self.dir / "dflash-test.gguf"
        make_gguf(self.src)
        # a real pack is hundreds of MB; custom_pack_ok refuses anything under 1 MiB, which this synthetic one is (its index is checked by the tests above)
        patch = mock.patch.object(drafting, "custom_pack_ok", lambda p: bool(p) and Path(p).is_file())
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_config_that_names_the_gguf_gets_the_pack_and_the_block_input_tap(self):
        for cfg in ({"dflash2": {"pack": str(self.src), "family": "qwen4"}}, {"draft_model": str(self.src)}, {"args": ["--draft-model", str(self.src)]},
                    {"user_args": ["--draft-model", str(self.src)], "args": []}):
            self.assertTrue(drafting.is_dflash_gguf(self.src))
            self.assertTrue(drafting.convert_gguf_drafters(cfg, None), cfg)
            pack = drafting.custom_pack(cfg) or Path(drafting._flag_value(cfg.get("args") or cfg.get("user_args"), "--draft-model"))
            self.assertTrue(str(pack).endswith(".q8_0.pack"), cfg)
            self.assertTrue(drafting.custom_pack_ok(pack))
            self.assertEqual(drafting.custom_tap(cfg), "block-input")
            self.assertEqual(drafting._pack_target(Path(pack))["taps"], (1, 2, 3))

    def test_a_tap_the_person_named_stays_and_a_second_start_reuses_the_pack(self):
        cfg = {"dflash2": {"pack": str(self.src), "tap": "output"}}
        drafting.convert_gguf_drafters(cfg, None)
        self.assertEqual(drafting.custom_tap(cfg), "output")
        pack = Path(cfg["dflash2"]["pack"])
        mtime = pack.stat().st_mtime_ns
        again = {"draft_model": str(self.src)}
        drafting.convert_gguf_drafters(again, None)
        self.assertEqual(Path(again["draft_model"]), pack)
        self.assertEqual(pack.stat().st_mtime_ns, mtime)

    def test_a_pack_or_another_file_is_left_alone(self):
        pack = self.dir / "x.pack"
        pack.write_bytes(b"DF2P" + b"\0" * 100)
        plain = self.dir / "model.gguf"
        plain.write_bytes(b"GGUF" + b"\0" * 100)
        for name in (pack, plain, self.dir / "missing.gguf"):
            cfg = {"draft_model": str(name)}
            self.assertFalse(drafting.convert_gguf_drafters(cfg, None))
            self.assertEqual(cfg, {"draft_model": str(name)})


if __name__ == "__main__":
    unittest.main()
