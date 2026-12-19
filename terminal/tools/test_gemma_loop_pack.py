import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gemma_loop_pack as P


def test_roundtrip(tmp_path):
    a = np.arange(6, dtype=np.float32).reshape(2, 3) / 7
    P.write_gguf(tmp_path / "x.gguf", {"loop.core_start": 12, "loop.alpha": 16.0, "general.type": "t"},
                 [("blk.1.attn_q.weight.lora_a", [3, 2], a.astype(np.float16)), ("blk.22.loop_gate.weight", [4], np.full(4, 0.5, np.float32))])
    meta, t = P.read_gguf(tmp_path / "x.gguf")
    assert meta["loop.core_start"] == 12 and meta["loop.alpha"] == 16.0 and meta["general.type"] == "t"
    dims, ty, raw = t["blk.1.attn_q.weight.lora_a"]
    assert dims == [3, 2] and np.allclose(P.as_f32(ty, raw).reshape(2, 3), a, atol=1e-3)
    assert np.all(P.as_f32(*t["blk.22.loop_gate.weight"][1:]) == 0.5)
