"""gemma_virtual_loop.py SRC DST --core C0 C1 [--passes T]

Writes a GGUF whose layer list is the stock one with layers C0..C1-1 repeated (T-1 extra times) right after their first visit:
virtual order = 0..C1-1, (C0..C1-1) x (T-1), C1..N-1.  Every virtual layer owns a copy of its physical layer's tensors, so a LoRA trainer sees a plain deeper model and gives each
pass its own adapter.  This file is only a TRAINING / test input (it repeats the core's weights); what ships is the original GGUF plus the small adapter (see strata-gemma --loop-adapter).
Gemma 4 only: the per-layer-embedding tables are re-sliced so that a repeated layer reads the same per-layer input as its physical layer."""
import argparse, re, struct, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--core", nargs=2, type=int, required=True); ap.add_argument("--passes", type=int, default=2); ap.add_argument("--gate-init", type=float, default=0.05)
a = ap.parse_args()
c0, c1 = a.core; T = a.passes
f = open(a.src, "rb")
def rd(fmt): s = struct.calcsize(fmt); return struct.unpack(fmt, f.read(s))
def rs(): n, = rd("<Q"); return f.read(n)
SC = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
def rv(t):
    if t in SC: return rd(SC[t])[0]
    if t == 8: return rs()
    if t == 9:
        et, = rd("<I"); n, = rd("<Q"); return (et, [rv(et) for _ in range(n)])
def wv(t, v):
    if t in SC: return struct.pack(SC[t], v)
    if t == 8: return struct.pack("<Q", len(v)) + v
    if t == 9:
        et, items = v; return struct.pack("<IQ", et, len(items)) + b"".join(wv(et, x) for x in items)
f.read(4); ver, = rd("<I"); nt, = rd("<Q"); nk, = rd("<Q")
kvs = []
for _ in range(nk):
    k = rs(); t, = rd("<I"); kvs.append([k, t, rv(t)])
tens = []
for _ in range(nt):
    n = rs(); nd, = rd("<I"); dims = list(rd("<" + "Q" * nd)); ty, = rd("<I"); off, = rd("<Q"); tens.append([n, dims, ty, off])
align = 32
base = (f.tell() + align - 1) // align * align
fsize = f.seek(0, 2)
offs = sorted(t[3] for t in tens)
def size_of(off):
    i = offs.index(off); return (offs[i + 1] if i + 1 < len(offs) else fsize - base) - off
N = next(v for k, t, v in kvs if k.endswith(b".block_count"))
assert N == 42, "written for the 42-layer Gemma 4 E4B"
vl = list(range(c1)) + list(range(c0, c1)) * (T - 1) + list(range(c1, N))
NV = len(vl)
print("virtual layers", NV, vl)
for kv in kvs:
    k, t, v = kv
    if k.endswith(b".block_count"): kv[2] = NV
    elif k.endswith(b".sliding_window_pattern"):
        et, items = v; kv[2] = (et, [items[p] for p in vl])
# per-layer arrays other than the pattern would need the same re-indexing; E4B has none (scalars only)
for k, t, v in kvs:
    if t == 9 and not k.startswith(b"tokenizer.") and not k.endswith(b".sliding_window_pattern") and not k.startswith(b"general."):
        print("WARNING array key not re-indexed:", k)
body = b""
for k, t, v in kvs: body += struct.pack("<Q", len(k)) + k + struct.pack("<I", t) + wv(t, v)
bytes_of = {}
def raw(name_off_sz):
    off, sz = name_off_sz; f.seek(base + off); return f.read(sz)
by_name = {t[0]: t for t in tens}
plan = []   # (name, dims, type, producer)
for n, dims, ty, off in tens:
    if re.match(rb"blk\.\d+\.", n): continue
    if n == b"per_layer_token_embd.weight":
        plan.append((n, [dims[0] // N * NV, dims[1]], ty, ("ple_embd", off, size_of(off), dims, ty)))
    elif n == b"per_layer_model_proj.weight":
        plan.append((n, [dims[0], dims[1] // N * NV], ty, ("ple_proj", off, size_of(off), dims, ty)))
    else:
        plan.append((n, dims, ty, ("copy", off, size_of(off))))
for v, p in enumerate(vl):
    for n, dims, ty, off in tens:
        m = re.match(rb"blk\.(\d+)\.(.*)", n)
        if m and int(m.group(1)) == p:
            plan.append((b"blk.%d." % v + m.group(2), dims, ty, ("copy", off, size_of(off))))
ncopy = (T - 1) * (c1 - c0)
for v in range(c1, c1 + ncopy):
    plan.append((b"blk.%d.loop_gate.weight" % v, [2560], 0, ("const", np.full(2560, a.gate_init, dtype=np.float32).tobytes())))
cur = 0; infos = b""; layout = []
for n, dims, ty, prod in plan:
    if prod[0] == "copy": sz = prod[2]
    elif prod[0] == "const": sz = len(prod[1])
    elif prod[0] == "ple_embd":
        assert ty == 8; sz = dims[1] * (dims[0] // 32) * 34
    else:
        assert ty == 30; sz = dims[0] * dims[1] * 2
    cur = (cur + align - 1) // align * align
    infos += struct.pack("<Q", len(n)) + n + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<I", ty) + struct.pack("<Q", cur)
    layout.append((cur, sz, prod)); cur += sz
hdr = b"GGUF" + struct.pack("<IQQ", 3, len(plan), len(kvs)) + body + infos
g = open(a.dst, "wb"); g.write(hdr); g.write(b"\0" * ((-len(hdr)) % align)); start = g.tell()
for c, sz, prod in layout:
    g.seek(start + c)
    if prod[0] == "copy":
        f.seek(base + prod[1]); left = prod[2]
        while left:
            b = f.read(min(left, 1 << 26)); g.write(b); left -= len(b)
    elif prod[0] == "const":
        g.write(prod[1])
    elif prod[0] == "ple_embd":
        _, off, osz, dims, ty = prod
        rowblocks = dims[0] // 32; per = 256 // 32
        data = np.memmap(a.src, dtype=np.uint8, mode="r", offset=base + off, shape=(dims[1], rowblocks, 34))
        idx = np.concatenate([np.arange(p * per, (p + 1) * per) for p in vl])
        for s in range(0, dims[1], 16384):
            g.write(np.ascontiguousarray(data[s:s + 16384][:, idx, :]).tobytes())
    else:
        _, off, osz, dims, ty = prod
        data = np.memmap(a.src, dtype=np.uint16, mode="r", offset=base + off, shape=(dims[1], dims[0]))
        idx = np.concatenate([np.arange(p * 256, (p + 1) * 256) for p in vl])
        g.write(np.ascontiguousarray(data[idx]).tobytes())
g.close()
print("wrote", a.dst, (start + cur) / 1e9, "GB")
