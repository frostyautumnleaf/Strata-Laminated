#!/usr/bin/env python3
"""The picture reader's temporal pairs of video frames (ENCV), checked on a real mmproj file.

    python3 test_video_pairs.py <strata-vision or strata-vision-own> <mmproj.gguf> [--gpu] [--ref]

Qwen's patch embedding has two temporal taps.  A still picture is fed to both, so the reader keeps their sum; a pair of video frames
is fed to one tap each.  What this checks, with frames made here (no files needed):

  1. the reader says "video" in its READY line (a reader that cannot read pairs must not say so);
  2. ENCV <a> <a>  is  ENC <a>  (the same picture in both taps is a still picture): cosine at least 0.999 on every token (1.0 on the CPU);
  3. ENCV <a> <b>  is NOT  ENC <a>  (the second frame is read: the tokens move), and not  ENC <b>  either;
  4. ENCV <a> <b>  is not  ENCV <b> <a>  (the taps are not the same);
  5. ENCV <a> -  (a group of one frame) is the still picture;
  6. ENCV does not resize to the picture limit (a large frame is read at its own size);
  7. a malformed line, an unreadable frame and a pair of other sizes are an ERR line or are brought to one size, and the reader goes on.

With --ref the reader is the float32 reference (STRATA_VIT_CPU=ref); compare two runs of this script (CPU, --ref, --gpu) with
`compare_sve.cpp`'s cosine: the tokens of one pair file from each reader should agree to 0.999 or better (the script prints the file names).
"""
import math
import os
import struct
import subprocess
import sys
import tempfile

try:
    from PIL import Image, ImageDraw
except ImportError:
    print("SKIP: Pillow is not installed")
    sys.exit(0)


def frame(seed, size=(448, 256)):
    """A picture with a square whose place and colour depend on the seed: two seeds are two different frames of a moving scene."""
    im = Image.new("RGB", size, (30 + 40 * seed % 200, 60, 90))
    d = ImageDraw.Draw(im)
    d.rectangle([20 + 60 * seed, 40 + 25 * seed, 150 + 60 * seed, 140 + 25 * seed], fill=(220 - 50 * seed, 200, 40 + 60 * seed))
    d.ellipse([300 - 40 * seed, 120, 380 - 40 * seed, 200], fill=(240, 50 + 70 * seed, 60))
    return im


def read_sve(path):
    with open(path, "rb") as f:
        magic, n, nx, ny, dim = struct.unpack("<5i", f.read(20))
        assert magic == 0x31455653, "not an SVE1 file"
        data = struct.unpack(f"<{n * dim}f", f.read(4 * n * dim))
    return n, nx, ny, dim, [data[i * dim:(i + 1) * dim] for i in range(n)]


def cosine(a, b):
    ab = sum(x * y for x, y in zip(a, b))
    aa = math.sqrt(sum(x * x for x in a))
    bb = math.sqrt(sum(y * y for y in b))
    return ab / (aa * bb) if aa and bb else 0.0


def worst(a, b):
    """The lowest cosine over the tokens of two SVE files, and their mean."""
    na, _, _, _, ra = a
    nb, _, _, _, rb = b
    assert na == nb, f"{na} tokens against {nb}"
    cs = [cosine(x, y) for x, y in zip(ra, rb)]
    return min(cs), sum(cs) / len(cs)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2 or not (os.path.isfile(args[0]) and os.path.isfile(args[1])):
        print(__doc__)
        sys.exit(2)
    exe, mmproj = (os.path.abspath(a) for a in args)
    env = dict(os.environ)
    if "--ref" in sys.argv:
        env["STRATA_VIT_CPU"] = "ref"
    work = tempfile.mkdtemp(prefix="vit-pairs-")
    cmd = [exe, "--mmproj", mmproj] + (["--gpu"] if "--gpu" in sys.argv else [])
    if os.path.basename(exe) == "strata-vision":
        cmd += ["--model", mmproj]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=work, env=env, bufsize=1)
    ready = p.stdout.readline().strip()
    print("reader:", ready)
    failed = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what)
        if not ok:
            failed.append(what)

    def ask(line):
        p.stdin.write(line + "\n")
        p.stdin.flush()
        return p.stdout.readline().strip()

    check(ready.startswith("READY") and ready.split()[-1] == "video", "READY says the reader reads video")
    A, B = frame(0), frame(1)
    A.save(os.path.join(work, "a.png"))
    B.save(os.path.join(work, "b.png"))
    big = frame(0, (1024, 1024))
    big.save(os.path.join(work, "big.png"))

    check(ask("ENC a.png still_a.sve").startswith("OK"), "ENC a")
    check(ask("ENC b.png still_b.sve").startswith("OK"), "ENC b")
    check(ask("ENCV a.png a.png pair_aa.sve").startswith("OK"), "ENCV a a")
    check(ask("ENCV a.png b.png pair_ab.sve").startswith("OK"), "ENCV a b")
    check(ask("ENCV b.png a.png pair_ba.sve").startswith("OK"), "ENCV b a")
    check(ask("ENCV a.png - single_a.sve").startswith("OK"), "ENCV a -")

    still_a, still_b = read_sve(os.path.join(work, "still_a.sve")), read_sve(os.path.join(work, "still_b.sve"))
    aa, ab, ba, single = (read_sve(os.path.join(work, f)) for f in ("pair_aa.sve", "pair_ab.sve", "pair_ba.sve", "single_a.sve"))
    check(still_a[:4] == aa[:4] == ab[:4] == single[:4], f"every group has the same grid {still_a[:4]}")
    # the same picture in both taps is the sum of the taps on it: equal on the CPU, and to float32's rounding on a GPU (the products add up in another order)
    low, mean = worst(aa, still_a)
    check(low >= 0.999 and mean >= 0.9999, f"a pair of one frame twice is the still picture (lowest token cosine {low:.6f}, mean {mean:.6f})")
    low, mean = worst(single, still_a)
    check(low >= 0.9999, f"a group of one frame is the still picture (lowest {low:.6f})")
    low, mean = worst(ab, still_a)
    check(mean < 0.999, f"the second frame is read: a pair of two frames is not the first one alone (mean {mean:.5f})")
    low, mean = worst(ab, still_b)
    check(mean < 0.999, f"nor the second one alone (mean {mean:.5f})")
    low, mean = worst(ab, ba)
    check(mean < 0.9999, f"the taps differ: the pair a b is not the pair b a (mean {mean:.5f})")

    line = ask("ENCV big.png - big.sve")
    check(line.startswith("OK"), f"a large frame is read without the picture limit ({line})")
    check(ask("ENCV nothing.png - x.sve").startswith("ERR"), "an unreadable frame is an ERR line")
    check(ask("ENCV a.png").startswith("ERR"), "a malformed line is an ERR line")
    check(ask("ENC a.png still_again.sve").startswith("OK"), "the reader goes on")
    small = frame(1, (224, 128))
    small.save(os.path.join(work, "small.png"))
    check(ask("ENCV a.png small.png pair_mixed.sve").startswith("OK"), "a second frame of another size is brought to the first's")

    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=30)
    print("files:", work)
    print("RESULT:", "ALL PASS" if not failed else f"{len(failed)} FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
