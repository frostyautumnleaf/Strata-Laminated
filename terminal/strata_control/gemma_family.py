"""The Gemma 4 / Muse-Glimmer families: what a run config for `strata-gemma` holds (engine/src/gemma, serve/gemma_kind.py).

Both are plain GGUF files read by the same program: the weights stay in the GGUF, the layers sit on one card (Gemma 4: its shared KV cache keeps it on one) or are split over several
(Muse-Glimmer, 30B dense).  There is no installer step for them: `tools/gemma_adopt.py` writes the config (and the tokenizer folder) for a GGUF the person already has.
"""
from __future__ import annotations

import os

SHAPE = "gemma"
COMPONENT = "strata-gemma"
EXE = "strata-gemma.exe" if os.name == "nt" else "strata-gemma"
#: family name -> (arch the engine says, the model name the API reports, default context)
FAMILIES = {
    "gemma-4-e4b": ("gemma4", "gemma-4-e4b", 16384),
    "gemma-4-e2b": ("gemma4", "gemma-4-e2b", 16384),
    "muse-glimmer-1.5-30b": ("muse-glimmer", "muse-glimmer-1.5-30b", 16384),
}
DEFAULT_THINKING = "on"


def family_of(model_path: str) -> str:
    name = os.path.basename(str(model_path)).lower()
    if "muse-glimmer" in name:
        return "muse-glimmer-1.5-30b"
    return "gemma-4-e2b" if "e2b" in name else "gemma-4-e4b"


def run_config(model: str, *, mmproj: str | None = None, exe: str | None = None, tokenizer: str, ctx: int | None = None, port: int = 8000, host: str = "127.0.0.1",
               thinking: str = DEFAULT_THINKING, gpus: str | None = None, split: str | None = None, loop_adapter: str | None = None, loop_passes: int | None = None,
               log: str | None = None) -> dict:
    """The run config JSON (the file `serve/server.py --config` reads)."""
    fam = family_of(model)
    arch, name, dctx = FAMILIES[fam]
    args = ["--model", str(model), "--ctx", str(ctx or dctx)]
    if mmproj and arch == "gemma4":
        args += ["--mmproj", str(mmproj)]
    if gpus:
        args += ["--gpu", str(gpus)]
    if split:
        args += ["--layer-split", str(split)]
    if loop_adapter:
        args += ["--loop-adapter", str(loop_adapter)]
        if loop_passes:
            args += ["--loop-passes", str(loop_passes)]
    cfg = {"arch": arch, "exe": exe or f"component:{COMPONENT}", "tokenizer": str(tokenizer), "model_name": name, "args": args, "thinking": thinking,
           "host": host, "port": port, "open_browser": False}
    if log:
        cfg["log"] = log
    return cfg
