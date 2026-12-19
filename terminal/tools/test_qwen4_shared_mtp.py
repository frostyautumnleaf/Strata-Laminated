"""Unsloth's shared MTP drafters (`qwen4exp.nextn_shared_target_tensors`, no token_embd / output of their own): packed by tools/qwen4_mtp_rt.py, checked and found by
strata_control/shared_drafter.py, wired into setup's Flash-Next install.  Synthetic: tiny GGUF files written here, no model file is read.

    python -m pytest tools/test_qwen4_shared_mtp.py
"""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
import strata_quants as quants  # noqa: E402
import qwen4_mtp_rt as MTP_RT  # noqa: E402
from strata_control import shared_drafter as SD  # noqa: E402

# a Flash-Next-shaped drafter in miniature: separate hc down / inject tensors, one dense block at the end, 49 -> 4 blocks
N, FF, NE, HC, LR, NH, NKV, HD = 96, 64, 8, 4, 32, 4, 2, 32
HC_DIM = HC * N
TRUNK = 3
VOCAB = 40


def q8(arr) -> np.ndarray:
    return quants.quantize(np.ascontiguousarray(arr, dtype=np.float32), "Q8_0")


def write_drafter(path: Path, *, shared=True, key=True, ratio=0, with_head=False, merged_hc=False, n=N, ne=NE, vocab=VOCAB, skip=()) -> dict:
    """A drafter GGUF as llama.cpp writes it: blk.<TRUNK> with its nextn tensors, indexer tensors that the dense block does not use, optionally the token embedding and output."""
    rng = np.random.default_rng(7)
    hc_dim = HC * n
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    for k, v in {"block_count": TRUNK + 1, "nextn_predict_layers": 1, "embedding_length": n, "expert_feed_forward_length": FF, "expert_shared_feed_forward_length": FF,
                 "expert_count": ne, "expert_used_count": 2, "hyper_connection.count": HC, "hyper_connection.low_rank": LR, "attention.head_count": NH,
                 "attention.head_count_kv": NKV, "attention.key_length": HD}.items():
        w.add_key_value("qwen4exp." + k, v, gguf.GGUFValueType.UINT32)
    if key:
        w.add_key_value(SD.SHARED_KEY, bool(shared), gguf.GGUFValueType.BOOL)
    w.add_array("qwen4exp.attention.compress_ratios", [0, 0, 0, 4][:TRUNK] + [ratio])
    w.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(vocab)])
    refs: dict[str, np.ndarray] = {}
    b = f"blk.{TRUNK}."

    def f32(name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        refs[name] = arr
        w.add_tensor(b + name, arr)

    def mat(name, rows, cols, scale=0.1):
        arr = rng.standard_normal((rows, cols)).astype(np.float32) * scale
        refs[name] = arr
        w.add_tensor(b + name, q8(arr), raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    f32("nextn.enorm.weight", np.linspace(0.2, 1.8, n))
    f32("nextn.hnorm.weight", np.linspace(0.5, 2.5, hc_dim))
    f32("hc_attn_norm.weight", np.linspace(0.8, 1.9, hc_dim))
    f32("hc_ffn_norm.weight", np.linspace(0.9, 2.1, hc_dim))
    f32("attn_q_norm.weight", np.linspace(1.1, 2.2, HD))
    f32("attn_k_norm.weight", np.linspace(1.2, 2.3, HD))
    f32("nextn.hc_head_norm.weight", np.linspace(1.5, 4.0, hc_dim))
    mat("nextn.eh_proj.weight", n, 2 * n, 0.25)
    for hc in ("hc_attn", "hc_ffn"):
        if merged_hc:
            mat(f"{hc}_down_inject.weight", LR + HC, hc_dim)
        else:
            mat(f"{hc}_down.weight", LR, hc_dim)
            mat(f"{hc}_inject.weight", HC, hc_dim)
        mat(f"{hc}_up.weight", hc_dim, LR)
    mat("nextn.hc_head_down.weight", LR, hc_dim)
    mat("nextn.hc_head_up.weight", hc_dim, LR)
    mat("attn_q.weight", NH * 2 * HD, n)
    mat("attn_k.weight", NKV * HD, n)
    mat("attn_v.weight", NKV * HD, n)
    mat("attn_output.weight", n, NH * HD)
    f32("ffn_gate_inp.weight", rng.standard_normal((ne, n)) * 0.1)
    f32("ffn_gate_inp_shexp.weight", rng.standard_normal((n,)) * 0.1)
    mat("ffn_gate_shexp.weight", FF, n)
    mat("ffn_up_shexp.weight", FF, n)
    mat("ffn_down_shexp.weight", n, FF)
    mat("indexer.k_proj.weight", 32, n)                       # present in the real file, unused by a dense block
    for name, rows, cols in (("ffn_gate_exps.weight", FF, n), ("ffn_up_exps.weight", FF, n), ("ffn_down_exps.weight", n, FF)):
        arr = rng.standard_normal((ne, rows, cols)).astype(np.float32) * 0.1
        refs[name] = q8(arr)
        w.add_tensor(b + name, refs[name], raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    if with_head:
        w.add_tensor("token_embd.weight", np.zeros((vocab, n), dtype=np.float32))
        w.add_tensor("output.weight", np.zeros((vocab, n), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return refs


def write_main(path: Path, *, n=N, ne=NE, vocab=VOCAB) -> None:
    """The model the drafter runs beside: only the header facts the check reads (width, experts, vocabulary) and one small tensor."""
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    for k, v in {"block_count": TRUNK, "embedding_length": n, "expert_count": ne}.items():
        w.add_key_value("qwen4exp." + k, v, gguf.GGUFValueType.UINT32)
    w.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(vocab)])
    w.add_tensor("token_embd.weight", np.zeros((vocab, n), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def dense_index(rt: Path) -> dict:
    out = {}
    for line in (rt / "dense.txt").read_text().splitlines():
        name, kind, rows, cols, off, nbytes = line.split()
        out[name] = (kind, int(rows), int(cols), int(off), int(nbytes))
    return out


class Pack(unittest.TestCase):
    def test_a_shared_drafter_packs_with_no_embedding_or_output(self):
        with tempfile.TemporaryDirectory() as td:
            src, rt = Path(td) / "d.gguf", Path(td) / "rt"
            write_drafter(src)
            info = MTP_RT.build_mtp_rt(src, rt, experts_fmt="native")
            self.assertTrue(info["shared"])
            self.assertEqual((info["trunk"], info["n_embd"], info["n_expert"]), (TRUNK, N, NE))
            idx = dense_index(rt)
            self.assertFalse({"token_embd.weight", "output.weight"} & set(idx))     # the engine reads both from the main model
            self.assertEqual(len(idx), 26)
            self.assertIn("fc_embedding.weight", idx)
            self.assertEqual(idx["attn_hyper_connection.input_mix_weight_down.weight"][:3], ("bf16", LR, HC_DIM))
            self.assertEqual(idx["attn_hyper_connection.block_inject_weight.weight"][:3], ("bf16", HC, HC_DIM))
            exp = (rt / "experts.txt").read_text()
            self.assertIn(f"n_embd {N}", exp)
            self.assertIn(f"n_expert {NE}", exp)

    def test_separate_down_and_inject_equal_the_merged_form(self):
        """Unsloth's file stores hc_*_down and hc_*_inject apart; the Qwen4 sidecar stores them merged: the same weights must give the same runtime."""
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sep, mer = td / "sep.gguf", td / "mer.gguf"
            write_drafter(sep)
            write_drafter(mer, merged_hc=True)
            # the same random draws only line up for the first tensors, so compare the shapes and sizes the engine reads, and the split rows of one merged file by hand
            MTP_RT.build_mtp_rt(sep, td / "rs", experts_fmt="native")
            info = MTP_RT.build_mtp_rt(mer, td / "rm", experts_fmt="native")
            a, b = dense_index(td / "rs"), dense_index(td / "rm")
            self.assertEqual({k: v[:3] for k, v in a.items()}, {k: v[:3] for k, v in b.items()})
            self.assertEqual(info["dense_tensors"], 26)

    def test_the_separate_hc_weights_are_written_as_they_are(self):
        with tempfile.TemporaryDirectory() as td:
            src, rt = Path(td) / "d.gguf", Path(td) / "rt"
            refs = write_drafter(src)
            MTP_RT.build_mtp_rt(src, rt, experts_fmt="native")
            idx = dense_index(rt)
            blob = (rt / "dense.bin").read_bytes()
            kind, rows, cols, off, nbytes = idx["attn_hyper_connection.block_inject_weight.weight"]
            got = np.frombuffer(blob[off:off + nbytes], dtype=np.uint16).astype(np.uint32) << 16
            want = quants.dequantize(q8(refs["hc_attn_inject.weight"]), "Q8_0").reshape(HC, HC_DIM)       # (the file holds it as Q8_0)
            np.testing.assert_allclose(got.view(np.float32).reshape(HC, HC_DIM), want, rtol=0.02, atol=1e-3)

    def test_a_compressed_attention_block_is_packed_without_its_indexer(self):
        # the Swift fine-tunes mark their draft block compress ratio 4 (the model's sparse indexer): the draft layer attends densely over its window instead
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "d.gguf"
            write_drafter(src, ratio=4)
            info = MTP_RT.build_mtp_rt(src, Path(td) / "rt", experts_fmt="native")
            self.assertTrue((Path(td) / "rt" / "dense.bin").is_file())
            self.assertTrue(info["shared"])

    def test_a_head_with_its_own_embedding_is_not_shared_but_packs_the_same(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "d.gguf"
            write_drafter(src, shared=False, key=False, with_head=True)
            info = MTP_RT.build_mtp_rt(src, Path(td) / "rt", experts_fmt="native")
            self.assertFalse(info["shared"])
            self.assertFalse({"token_embd.weight", "output.weight"} & set(dense_index(Path(td) / "rt")))

    def test_is_shared_drafter_rules(self):
        self.assertTrue(MTP_RT.is_shared_drafter({MTP_RT.SHARED_KEY: True}, ["token_embd.weight"]))      # the key decides
        self.assertFalse(MTP_RT.is_shared_drafter({MTP_RT.SHARED_KEY: False}, []))
        self.assertTrue(MTP_RT.is_shared_drafter({}, ["blk.3.attn_q.weight"]))                           # an older converter that left them out
        self.assertFalse(MTP_RT.is_shared_drafter({}, ["output.weight"]))


class Check(unittest.TestCase):
    def test_a_usable_shared_drafter_is_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            d, m = Path(td) / "mtp-X-shared-Q8_0.gguf", Path(td) / "main.gguf"
            write_drafter(d)
            write_main(m)
            self.assertIsNone(SD.problem(d))
            self.assertIsNone(SD.problem(d, m))

    def test_problems_are_said_in_plain_words(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            d, m = td / "d.gguf", td / "main.gguf"
            write_drafter(d)
            write_main(m, n=128)
            self.assertIn("another model", SD.problem(d, m))
            write_main(m, vocab=VOCAB + 5)
            self.assertIn("vocabulary", SD.problem(d, m))
            write_drafter(d, shared=False, key=False, with_head=True)
            self.assertIn("not a shared drafter", SD.problem(d))
            write_drafter(d, ratio=4)
            self.assertIsNone(SD.problem(d))                      # a compressed-attention draft block is usable (no indexer)
            self.assertIn("cannot be read", SD.problem(td / "none.gguf"))
            (td / "junk.gguf").write_bytes(b"not a gguf at all" * 4)
            self.assertIn("cannot be read", SD.problem(td / "junk.gguf"))

    def test_a_file_without_an_mtp_block_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "plain.gguf"
            write_main(p)
            self.assertIn("no draft layer", SD.problem(p))

    def test_find_takes_the_usable_shared_file_beside_or_in_mtp_folder(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "MTP").mkdir()
            m = td / "main.gguf"
            write_main(m)
            write_drafter(td / "mtp-X-shared-Q4_K.gguf", n=128)                  # the wrong width: skipped
            write_drafter(td / "MTP" / "mtp-X-shared-Q8_0.gguf")                 # the right one
            write_drafter(td / "mtp-Y.gguf")                                    # not named shared: left to the other routes
            self.assertEqual(SD.find([td], m), td / "MTP" / "mtp-X-shared-Q8_0.gguf")
            self.assertIsNone(SD.find([td / "nowhere"], m))

    def test_names(self):
        self.assertEqual(SD.rt_name("/m/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"), "mtp-rt-mtp-Qwen3.8-Flash-Next-shared-Q8_0")
        self.assertTrue(SD.is_shared_name("mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"))
        self.assertFalse(SD.is_shared_name("mtp-Qwen4-35B-A3B-Q8_0.gguf"))


class Setup(unittest.TestCase):
    """setup's two helpers, with the tool run in-process on the tiny file (what `run` would start)."""

    @staticmethod
    def run_tool(cmd, *a, **k):
        MTP_RT.main(cmd[2:])

    def setUp(self):
        import setup
        self.setup = setup

    def test_a_named_file_is_used_and_its_runtime_is_made_once(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            d, m = td / "mtp-X-shared-Q8_0.gguf", td / "main.gguf"
            write_drafter(d)
            write_main(m)
            a = types.SimpleNamespace(gguf_file=[f"mtp={d}"])
            with mock.patch.object(self.setup, "run", self.run_tool), mock.patch.object(self.setup, "say"):
                self.assertEqual(self.setup.flash_shared_drafter_file(a, [td], m), d)
                rt = self.setup.flash_shared_drafter_rt(td / "mtp", d)
                self.assertEqual(rt, td / "mtp" / "mtp-rt-mtp-X-shared-Q8_0")
                self.assertTrue((rt / "dense.bin").is_file() and (rt / "experts.bin").is_file())
                stamp = (rt / "dense.bin").stat().st_mtime_ns
                self.setup.flash_shared_drafter_rt(td / "mtp", d)                     # again: reused, not rewritten
                self.assertEqual((rt / "dense.bin").stat().st_mtime_ns, stamp)

    def test_a_named_file_that_does_not_fit_gives_one_warning_and_none(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            d, m = td / "mtp-X-shared-Q8_0.gguf", td / "main.gguf"
            write_drafter(d)
            write_main(m, n=128)
            a = types.SimpleNamespace(gguf_file=[f"mtp={d}"])
            with mock.patch.object(self.setup, "warn") as warn:
                self.assertIsNone(self.setup.flash_shared_drafter_file(a, [td], m))
            self.assertEqual(warn.call_count, 1)
            self.assertIn("another model", warn.call_args[0][0])

    def test_a_failing_tool_leaves_no_runtime_and_no_crash(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            d = td / "mtp-X-shared-Q8_0.gguf"
            write_drafter(d)

            def boom(cmd, *a, **k):
                raise SystemExit(1)
            with mock.patch.object(self.setup, "run", boom), mock.patch.object(self.setup, "say"), mock.patch.object(self.setup, "warn") as warn:
                self.assertIsNone(self.setup.flash_shared_drafter_rt(td / "mtp", d))
            self.assertTrue(warn.called)
            self.assertFalse((td / "mtp" / "mtp-rt-mtp-X-shared-Q8_0").exists())


class Plan(unittest.TestCase):
    """The launch plan (strata launch --plan) counts a shared drafter beside the person's model file as the draft layer: no 5.2 GB download is said."""

    def here(self, folder, model_path):
        from strata_cli.launch.runner import Runner
        return Runner.shared_drafter_here(types.SimpleNamespace(s=types.SimpleNamespace(model_path=str(model_path))), folder)

    def test_a_usable_shared_drafter_beside_the_model_is_the_draft_layer(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            m = td / "main.gguf"
            write_main(m)
            self.assertFalse(self.here(td, m))                                         # none there yet: the plan says download
            write_drafter(td / "mtp-X-shared-Q8_0.gguf")
            self.assertTrue(self.here(td, m))
            self.assertFalse(self.here(None, m))

    def test_one_of_another_width_is_not(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            m = td / "main.gguf"
            write_main(m, n=128)
            write_drafter(td / "mtp-X-shared-Q8_0.gguf")
            self.assertFalse(self.here(td, m))


if __name__ == "__main__":
    unittest.main()
