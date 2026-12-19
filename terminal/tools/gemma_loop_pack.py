#!/usr/bin/env python3
"""gemma_loop_pack.py - pack a Gemma 4 loop adapter for `strata-gemma --loop-adapter`.

A looped Gemma 4 is the stock GGUF plus ONE small file that holds, for every layer of the "virtual" model (the stock layers with the core layers visited twice):
  * low-rank adapters  blk.<v>.<module>.weight.lora_a / .lora_b  (F16),
  * the gate vector    blk.<v>.loop_gate.weight                  (F32, repeated layers only),
  * metadata           loop.core_start / loop.core_end / loop.passes / loop.alpha.
The trainer (autumn) sees the virtual model (tools/gemma_virtual_loop.py makes that file); this script takes its adapter.gguf (+ loop_gates.gguf) and writes the
shipping file.  Pass --const-gate G (no adapter) to make a test file whose repeated layers are plain repeats scaled by G.

  gemma_loop_pack.py --adapter run/lora/adapter.gguf --gates run/lora/loop_gates.gguf --core 12 22 --passes 2 --out loop/gemma-4-e4b-loop.gguf
"""
import argparse
import struct
import numpy as np

ALIGN = 32
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_gguf(path):
    """-> (metadata dict of scalars/strings, {name: (dims, type, bytes)})"""
    f = open(path, "rb")

    def rd(fmt):
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

    def rs():
        n, = rd("<Q")
        return f.read(n).decode("utf-8", "replace")

    def rv(t):
        if t in FMT:
            return rd(FMT[t])[0]
        if t == 8:
            return rs()
        if t == 9:
            et, = rd("<I")
            n, = rd("<Q")
            return [rv(et) for _ in range(n)]
        raise ValueError("value type %d" % t)

    assert f.read(4) == b"GGUF"
    rd("<I")
    nt, = rd("<Q")
    nk, = rd("<Q")
    meta = {}
    for _ in range(nk):
        k = rs()
        t, = rd("<I")
        meta[k] = rv(t)
    infos = []
    for _ in range(nt):
        n = rs()
        nd, = rd("<I")
        dims = list(rd("<" + "Q" * nd))
        ty, = rd("<I")
        off, = rd("<Q")
        infos.append((n, dims, ty, off))
    data0 = (f.tell() + ALIGN - 1) // ALIGN * ALIGN
    out = {}
    size = {0: 4, 1: 2}
    for n, dims, ty, off in infos:
        cnt = int(np.prod(dims))
        f.seek(data0 + off)
        out[n] = (dims, ty, f.read(cnt * size[ty]))
    return meta, out


def as_f32(ty, raw):
    return np.frombuffer(raw, dtype=np.float32 if ty == 0 else np.float16).astype(np.float32)


def write_gguf(path, meta, tensors):
    """meta: {key: str|int|float}; tensors: [(name, dims, np.ndarray f16/f32)]"""
    def ws(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, v in meta.items():
        head += ws(k)
        if isinstance(v, str):
            head += struct.pack("<I", 8) + ws(v)
        elif isinstance(v, float):
            head += struct.pack("<If", 6, v)
        else:
            head += struct.pack("<Ii", 5, int(v))
    off = 0
    blobs = []
    for name, dims, arr in tensors:
        ty = 1 if arr.dtype == np.float16 else 0
        head += ws(name) + struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims) + struct.pack("<IQ", ty, off)
        b = arr.tobytes()
        blobs.append(b)
        off += (len(b) + ALIGN - 1) // ALIGN * ALIGN
    with open(path, "wb") as g:
        g.write(head)
        g.write(b"\0" * ((-len(head)) % ALIGN))
        for b in blobs:
            g.write(b)
            g.write(b"\0" * ((-len(b)) % ALIGN))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", help="adapter.gguf of the trainer")
    ap.add_argument("--gates", help="loop_gates.gguf of the trainer")
    ap.add_argument("--core", nargs=2, type=int, required=True, metavar=("START", "END"))
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--const-gate", type=float, help="no adapter: every repeated layer gets this constant gate")
    ap.add_argument("--n-embd", type=int, default=2560)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c0, c1 = a.core
    meta = {"general.type": "loop_adapter", "general.architecture": "gemma4", "loop.core_start": c0, "loop.core_end": c1, "loop.passes": a.passes, "loop.alpha": 16.0}
    tensors = []
    if a.const_gate is not None:
        for v in range(c1, c1 + (a.passes - 1) * (c1 - c0)):
            tensors.append(("blk.%d.loop_gate.weight" % v, [a.n_embd], np.full(a.n_embd, a.const_gate, dtype=np.float32)))
    else:
        m, t = read_gguf(a.adapter)
        meta["loop.alpha"] = float(m.get("adapter.lora.alpha", 16.0))
        for n, (dims, ty, raw) in sorted(t.items()):
            tensors.append((n, dims, as_f32(ty, raw).astype(np.float16).reshape(dims[::-1])))
        if a.gates:
            _, g = read_gguf(a.gates)
            for n, (dims, ty, raw) in sorted(g.items()):
                tensors.append((n, dims, as_f32(ty, raw)))
    write_gguf(a.out, meta, tensors)
    import os
    print("wrote %s: %d tensors, %.1f MB" % (a.out, len(tensors), os.path.getsize(a.out) / 1e6))


if __name__ == "__main__":
    main()
