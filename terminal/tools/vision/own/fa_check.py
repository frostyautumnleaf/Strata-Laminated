#!/usr/bin/env python3
"""The CUDA fused attention (k_attn_fa_mma, STRATA_VIT_FA) against the three-launch path and the float32 CPU tower, on real pictures.

    python3 fa_check.py --gpu <strata-vision built with STRATA_VISION_CUDA> --cpu <strata-vision (any build)> --mmproj <mmproj.gguf> <image> [<image> ...]
                        [--max-tokens 1024] [--min-cos 0.999]

For every picture: the GPU reader with the fused attention (the default on compute capability 8.0 and up) and with STRATA_VIT_FA=0, three encodes of the first so the
repeatability is checked, and the CPU tower's float32 result.  Passes when the fused result reads at least --min-cos (every row) against the CPU tower, is byte-identical
on every encode, and is no further from the CPU tower than the three-launch path is by more than 1e-4 in cosine.  Prints the time of each GPU reader.  Exit 0 on a pass.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np


def load(path):
    d = open(path, "rb").read()
    h = np.frombuffer(d[:20], dtype=np.int32)
    return np.frombuffer(d[20:], dtype=np.float32).reshape(int(h[1]), int(h[4]))


def encode(helper, mmproj, image, outs, max_tokens, gpu, env=None):
    cmd = [helper, "--mmproj", mmproj, "--max-tokens", str(max_tokens)] + (["--gpu"] if gpu else ["--threads", "16"])
    script = "".join("ENC %s %s\n" % (image, o) for o in outs) + "QUIT\n"
    p = subprocess.run(cmd, input=script, capture_output=True, text=True, env={**os.environ, **(env or {})})
    ms = [float(l.split()[4]) for l in p.stdout.splitlines() if l.startswith("OK")]
    if len(ms) != len(outs):
        raise SystemExit("the reader failed on %s: %s" % (image, (p.stdout + p.stderr)[-300:]))
    return ms


def row_cos(a, b):
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--cpu", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        o = lambda n: os.path.join(d, n)
        for img in a.images:
            img = os.path.abspath(img)
            fused = encode(a.gpu, a.mmproj, img, [o("f1"), o("f2"), o("f3")], a.max_tokens, True)
            old = encode(a.gpu, a.mmproj, img, [o("o1"), o("o2")], a.max_tokens, True, {"STRATA_VIT_FA": "0"})
            encode(a.cpu, a.mmproj, img, [o("c")], a.max_tokens, False)
            f, b, c = load(o("f1")), load(o("o1")), load(o("c"))
            same = all(open(o("f1"), "rb").read() == open(o(n), "rb").read() for n in ("f2", "f3"))
            cf, cb = row_cos(f, c), row_cos(b, c)
            ok = cf.min() >= a.min_cos and same and cf.min() >= cb.min() - 1e-4
            bad += not ok
            print("%-4s %-28s tokens %5d  fused %.6f (min row)  three-launch %.6f  repeatable %s  fused %.0f ms  three-launch %.0f ms" %
                  ("ok" if ok else "FAIL", os.path.basename(img), f.shape[0], cf.min(), cb.min(), "yes" if same else "NO", sorted(fused)[len(fused) // 2], sorted(old)[len(old) // 2]))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
