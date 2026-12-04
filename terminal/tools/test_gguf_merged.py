"""tools/gguf_reader.py shows llama.cpp's merged qwen4exp matrices as their parts, in place (no conversion)."""
import pathlib
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402
from _paths import gguf_lib  # noqa: E402

gguf = gguf_lib()


class MergedTensors(unittest.TestCase):
    def test_parts_are_rows_of_the_stored_tensor(self):
        # 2*state*group + inner = 24 qkv rows, 8 gate; inner/state = 4 beta and alpha; rank 3 + count 2
        n, rows = 64, {"blk.0.attn_qkv_gate.weight": 32, "blk.0.ssm_beta_alpha.weight": 8,
                       "blk.0.hc_attn_down_inject.weight": 5, "blk.1.attn_qkv_gate.weight": 32}
        data = {k: np.arange(n * r, dtype=np.float32).reshape(r, n) for k, r in rows.items()}
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "m.gguf"
            w = gguf.GGUFWriter(str(path), arch="qwen4exp")
            for key, v in (("block_count", 2), ("nextn_predict_layers", 1), ("ssm.state_size", 2), ("ssm.group_count", 4),
                           ("ssm.inner_size", 8), ("hyper_connection.count", 2), ("hyper_connection.low_rank", 3)):
                w.add_key_value("qwen4exp." + key, v, gguf.GGUFValueType.UINT32)
            for k, v in data.items():
                w.add_tensor(k, v)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            f = G.GGUFFile(path)
            raw = np.fromfile(path, dtype=np.uint8)
        got = {t.name: np.frombuffer(raw, np.float32, t.elements, f.data_start + t.offset).reshape(t.shape[1], t.shape[0])
               for t in f.tensors}
        self.assertEqual(f.stored_tensor_count, 4)
        want = {"blk.0.attn_qkv": ("blk.0.attn_qkv_gate", 0, 24), "blk.0.attn_gate": ("blk.0.attn_qkv_gate", 24, 32),
                "blk.0.ssm_beta": ("blk.0.ssm_beta_alpha", 0, 4), "blk.0.ssm_alpha": ("blk.0.ssm_beta_alpha", 4, 8),
                "blk.0.hc_attn_down": ("blk.0.hc_attn_down_inject", 0, 3),
                "blk.0.hc_attn_inject": ("blk.0.hc_attn_down_inject", 3, 5)}
        for name, (src, a, b) in want.items():
            np.testing.assert_array_equal(got[name + ".weight"], data[src + ".weight"][a:b], err_msg=name)
        self.assertNotIn("blk.0.attn_qkv_gate.weight", got)
        self.assertIn("blk.1.attn_qkv_gate.weight", got)   # the in-file MTP block stays as stored

    def test_own_qwen4_35b_files_are_recognised_by_shape_and_name(self):
        sys.path.insert(0, str(HERE.parent))
        from strata_control import qwen4_family
        with tempfile.TemporaryDirectory() as d:
            for name, blocks, want in (("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 41, "UD-Q4_K_XL"),
                                       ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 49, None), ("other.gguf", 41, None)):
                path = pathlib.Path(d) / name
                w = gguf.GGUFWriter(str(path), arch="qwen4exp")
                for key, v in (("embedding_length", 2048), ("block_count", blocks), ("expert_count", 256)):
                    w.add_key_value("qwen4exp." + key, v, gguf.GGUFValueType.UINT32)
                w.add_tensor("x.weight", np.zeros((1, 8), dtype=np.float32))
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()
                self.assertEqual(qwen4_family.gguf_build_of_shards([path, path]), want, (name, blocks))


if __name__ == "__main__":
    unittest.main()
