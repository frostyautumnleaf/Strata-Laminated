"""A person's own MTP draft-layer GGUF of Qwen4-35B-A3B, any quant (Q4_K, Q8_0, ...): checked as a draft layer, found beside the model or named with --gguf-file mtp=PATH,
packed as it is by tools/qwen4_mtp_rt.py (--experts native) into mtp-rt-<stem>, reused until the file changes.  Synthetic: no model file is read.

    python -m pytest tools/test_qwen4_local_mtp.py
"""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
from strata_control import prepared_files, qwen4_family as F  # noqa: E402

NAMES = ["blk.40.attn_q.weight", "blk.40.ffn_gate_exps.weight", "blk.40.ffn_up_exps.weight", "blk.40.ffn_down_exps.weight", "blk.40.nextn.eh_proj.weight", "blk.40.nextn.hc_head_down.weight"]


def fake_gguf(arch="qwen4exp", n_embd=2048, n_expert=256, names=NAMES, blocks=41):
    meta = {"general.architecture": arch, "qwen4exp.embedding_length": n_embd, "qwen4exp.expert_count": n_expert, "qwen4exp.block_count": blocks, "qwen4exp.nextn_predict_layers": 1}
    return lambda path: types.SimpleNamespace(metadata=meta, tensors={n: types.SimpleNamespace(name=n) for n in names})


def with_gguf(**kw):
    import tools.gguf_reader as R
    return mock.patch.object(R, "GGUFFile", fake_gguf(**kw))


class Validate(unittest.TestCase):
    def test_a_qwen4_draft_layer_of_any_quant_is_accepted(self):
        with with_gguf():
            self.assertIsNone(F.mtp_gguf_problem("mtp-Qwen4-35B-A3B-Q4_K.gguf"))
            self.assertIsNone(F.mtp_gguf_problem("mtp-Qwen4-35B-A3B-Q8_0.gguf"))

    def test_other_files_are_refused_in_plain_words(self):
        with with_gguf(arch="qwen35"):
            self.assertIn("not a Qwen4", F.mtp_gguf_problem("x.gguf"))
        with with_gguf(n_embd=2560, n_expert=512):
            self.assertIn("another model", F.mtp_gguf_problem("x.gguf"))
        with with_gguf(names=[n for n in NAMES if "eh_proj" not in n]):
            self.assertIn("no draft layer", F.mtp_gguf_problem("x.gguf"))
        self.assertIn("cannot be read", F.mtp_gguf_problem("/nonexistent/none.gguf"))

    def test_the_runtime_folder_is_named_for_the_file(self):
        self.assertEqual(F.mtp_local_rt_name("/m/mtp-Qwen4-35B-A3B-Q4_K.gguf"), "mtp-rt-mtp-Qwen4-35B-A3B-Q4_K")
        self.assertNotEqual(F.mtp_local_rt_name("/m/mtp-Qwen4-35B-A3B-Q4_K.gguf"), F.mtp_local_rt_name("/m/mtp-Qwen4-35B-A3B-Q8_0.gguf"))


class Find(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.folder = Path(self.td.name)
        (self.folder / "MTP").mkdir()
        self.addCleanup(self.td.cleanup)

    def args(self, *items):
        return types.SimpleNamespace(gguf_file=list(items))

    def test_a_q4_k_file_beside_the_model_or_in_mtp_is_found(self):
        (self.folder / "MTP" / "mtp-Qwen4-35B-A3B-Q4_K.gguf").write_bytes(b"x")
        with with_gguf():
            self.assertEqual(setup.qwen4_local_mtp_gguf(self.args(), self.folder).name, "mtp-Qwen4-35B-A3B-Q4_K.gguf")

    def test_unsloths_q8_0_sidecar_is_left_to_the_bf16_route(self):
        (self.folder / F.MTP_LOCAL_PINNED).write_bytes(b"x")
        with with_gguf():
            self.assertIsNone(setup.qwen4_local_mtp_gguf(self.args(), self.folder))

    def test_a_named_file_wins_whatever_its_name(self):
        own = self.folder / "my-draft.gguf"
        own.write_bytes(b"x")
        (self.folder / "mtp-Qwen4-35B-A3B-Q4_K.gguf").write_bytes(b"x")
        with with_gguf(), mock.patch.object(setup, "own_files_in", lambda p: None):
            self.assertEqual(setup.qwen4_local_mtp_gguf(self.args(f"mtp={own}"), self.folder), own)

    def test_a_file_that_is_no_draft_layer_is_warned_about_and_not_used(self):
        (self.folder / "mtp-Qwen4-35B-A3B-Q4_K.gguf").write_bytes(b"x")
        with with_gguf(arch="qwen35"), mock.patch.object(setup, "warn") as w:
            self.assertIsNone(setup.qwen4_local_mtp_gguf(self.args(), self.folder))
        self.assertTrue(w.called)

    def test_nothing_there_is_nothing(self):
        self.assertIsNone(setup.qwen4_local_mtp_gguf(self.args(), self.folder))


class FindRuntime(unittest.TestCase):
    def test_the_builds_own_runtime_wins_else_one_made_from_a_local_file(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            self.assertIsNone(F.find_mtp_rt([folder], "UD-Q4_K_XL"))
            rt = folder / "mtp-rt-mtp-Qwen4-35B-A3B-Q4_K"
            rt.mkdir()
            self.assertIsNone(F.find_mtp_rt([folder], "UD-Q4_K_XL"), "a folder without its dense.bin is not a runtime")
            (rt / "dense.bin").write_bytes(b"d")
            self.assertEqual(F.find_mtp_rt([folder], "UD-Q4_K_XL"), rt)
            own = folder / "mtp-rt"
            own.mkdir()
            self.assertEqual(F.find_mtp_rt([folder], "UD-Q4_K_XL"), own)


class Runtime(unittest.TestCase):
    def test_it_packs_the_file_natively_reuses_it_and_makes_it_again_when_the_file_changes(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            gguf = folder / "mtp-Qwen4-35B-A3B-Q4_K.gguf"
            gguf.write_bytes(b"first file")
            calls = []

            def fake_run(cmd, **kw):
                calls.append([str(c) for c in cmd])
                out = Path(cmd[cmd.index("--out") + 1])
                out.mkdir(parents=True, exist_ok=True)
                (out / "dense.bin").write_bytes(b"d")

            with mock.patch.object(setup, "run", fake_run), mock.patch.object(setup, "refresh_draft_vocab", lambda rt: None):
                rt = setup.qwen4_gguf_local_mtp_rt(folder, gguf)
                self.assertEqual(rt, folder / "mtp-rt-mtp-Qwen4-35B-A3B-Q4_K")
                self.assertEqual([Path(c[1]).name for c in calls], ["qwen4_mtp_rt.py"])
                self.assertEqual(calls[0][calls[0].index("--experts") + 1], "native")
                self.assertEqual(calls[0][calls[0].index("--gguf") + 1], str(gguf))
                self.assertEqual(setup.qwen4_gguf_local_mtp_rt(folder, gguf), rt)
                self.assertEqual(len(calls), 1, "an unchanged file is not packed again")
                gguf.write_bytes(b"another file of the same name, longer")
                self.assertEqual(setup.qwen4_gguf_local_mtp_rt(folder, gguf), rt)
                self.assertEqual(len(calls), 2, "a changed file is packed again")

    def test_a_failed_pack_is_one_warning_and_no_runtime(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            gguf = folder / "mtp-Qwen4-35B-A3B-Q4_K.gguf"
            gguf.write_bytes(b"x")
            with mock.patch.object(setup, "run", side_effect=SystemExit(1)), mock.patch.object(setup, "warn") as w:
                self.assertIsNone(setup.qwen4_gguf_local_mtp_rt(folder, gguf))
            self.assertTrue(w.called)
            self.assertFalse((folder / "mtp-rt-mtp-Qwen4-35B-A3B-Q4_K").exists())


if __name__ == "__main__":
    unittest.main()
