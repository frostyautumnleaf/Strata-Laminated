"""Write the run config and tokenizer folder for a Gemma 4 / Muse-Glimmer GGUF, so `serve/server.py --engine strata --config OUT/run.json` starts it.

    python tools/gemma_adopt.py --model gemma-4-E4B-it-UD-Q8_K_XL.gguf [--mmproj mmproj-BF16.gguf] [--engine /path/strata-gemma] [--out DIR] [--ctx 16384] [--port 8000]
                                [--gpus 0,1,2] [--layer-split 5,4,3] [--thinking on|off] [--loop-adapter FILE --loop-passes N]

The tokenizer (vocab, merges, token types, the chat template) is read from the GGUF itself: nothing is downloaded.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj")
    ap.add_argument("--engine", help="the strata-gemma program (default: component:strata-gemma)")
    ap.add_argument("--out", help="folder for run.json and tokenizer/ (default: beside the model)")
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--gpus")
    ap.add_argument("--layer-split")
    ap.add_argument("--thinking", default="on", choices=("on", "off"))
    ap.add_argument("--loop-adapter")
    ap.add_argument("--loop-passes", type=int)
    a = ap.parse_args(argv)
    model = Path(a.model).resolve()
    if not model.is_file():
        ap.error(f"{model} is not a file")
    out = Path(a.out) if a.out else model.parent / (model.stem + ".strata-run")
    out.mkdir(parents=True, exist_ok=True)
    import strata_tokenizer as ST
    from strata_control import gemma_family as GF
    ST.extract(str(model), out)
    cfg = GF.run_config(str(model), mmproj=str(Path(a.mmproj).resolve()) if a.mmproj else None, exe=a.engine, tokenizer=str(out / "tokenizer"), ctx=a.ctx, port=a.port, host=a.host,
                        thinking=a.thinking, gpus=a.gpus, split=a.layer_split, loop_adapter=a.loop_adapter, loop_passes=a.loop_passes, log=str(out / "engine.log"))
    (out / "run.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(f"wrote {out / 'run.json'} and {out / 'tokenizer'}")
    print(f"start:  python {HERE.parent / 'serve' / 'server.py'} --engine strata --config {out / 'run.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
