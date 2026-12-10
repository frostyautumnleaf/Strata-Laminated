#!/usr/bin/env python3
"""Pack a DFlash2 drafter GGUF (`general.architecture = dflash`, such as Unsloth's dflash-Qwen4-35B-A3B-Q4_K_M.gguf) into the engine's DF2P runtime file.

    python tools/dflash2_gguf_pack.py dflash-Qwen4-35B-A3B-Q4_K_M.gguf out.pack [--q4_0] [--q4_0-selector]

The GGUF is llama.cpp's layout of the same drafter tools/dflash2_pack.py packs from the checkpoint's safetensors (RadixArk/Qwen4-35B-A3B-Dflash2): the tensors
are renamed, nothing is reordered (a GGUF shape is the torch shape reversed, so the bytes of every tensor line up), and the weights are Q4_K / Q6_K blocks.

    GGUF                                     pack (the safetensors name)
    fc.weight                                fc.weight
    enc.output_norm.weight                   hidden_norm.weight
    output_norm.weight                       norm.weight
    blk.N.attn_{q,k,v}.weight, attn_output   layers.N.self_attn.{q,k,v,o}_proj.weight
    blk.N.attn_{q,k}_norm.weight             layers.N.self_attn.{q,k}_norm.weight
    blk.N.attn_norm / ffn_norm               layers.N.input_layernorm / post_attention_layernorm
    blk.N.ffn_{gate,up,down}.weight          layers.N.mlp.{gate,up,down}_proj.weight
    blk.N.attn_conv_proj / attn_conv_base    layers.N.attention_conv.kernel_projection.weight / base_kernel
    blk.N.ffn_conv_proj / ffn_conv_base      layers.N.mlp_conv.kernel_projection.weight / base_kernel
    selector_hidden.weight                   candidate_selector.hidden_projection.weight
    selector_predecessor.weight / selector_successor.weight  candidate_selector.predecessor_codebook / successor_codebook

Differences that are not renames:
  * `dflash.target_layers` is [20, 24, 28, 32, 36] where the checkpoint says target_layer_ids [19, 23, 27, 31, 35]: llama.cpp counts the layer whose INPUT is read, the
    pack counts the layer before it.  The pack gets the checkpoint's ids and is run with `--draft-tap block-input` (the engine then reads the input of layer id + 1).
    --tap-offset changes that (default -1).
  * Every weight is dequantized to float32 and written the way the pack tool writes it: Q8_0 matrices (a Q4_K value is held almost exactly: Q8_0's step is far
    below Q4_K's), or Q4_0 with --q4_0 (a second, coarser quantization: smaller, a little less exact); the selector's two codebooks as bfloat16, or Q4_0 rows with
    --q4_0-selector.  The norms and the two conv base kernels stay float32.
"""
import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
import dflash2_pack as P  # noqa: E402

gguf = gguf_lib()
ARCH = "dflash"


class NotADflashGguf(ValueError):
    pass


def _key(r, name, default=None):
    f = r.fields.get(name)
    if f is None:
        return default
    v = f.contents()
    if isinstance(v, (list, tuple, np.ndarray)) and len(v) != 1:
        return [x.item() if hasattr(x, "item") else x for x in v]
    if isinstance(v, (list, tuple, np.ndarray)):
        v = v[0]
    return v.item() if hasattr(v, "item") else v


def is_dflash_gguf(path) -> bool:
    """Is this file a GGUF whose architecture is `dflash`?  Reads only the header; never raises."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return False
        r = gguf.GGUFReader(str(path))
        try:
            return str(_key(r, "general.architecture")) == ARCH
        finally:
            mm = getattr(getattr(r, "data", None), "_mmap", None)
            if mm is not None:
                mm.close()
    except Exception:  # noqa: BLE001 - "no" is the answer for anything unreadable
        return False


def _dequant(t, shape):
    raw = np.asarray(t.data)
    name = gguf.GGMLQuantizationType(int(t.tensor_type)).name
    arr = raw.astype(np.float32, copy=False) if name == "F32" else gguf.quants.dequantize(raw, name).astype(np.float32, copy=False)
    if arr.size != int(np.prod(shape)):
        raise NotADflashGguf("%s: %d values, expected %s" % (t.name, arr.size, shape))
    arr = arr.reshape(shape)
    if not np.isfinite(arr).all():
        raise NotADflashGguf("%s: non-finite values" % t.name)
    return arr


def _bf16_bytes(a):
    """float32 -> bfloat16 bits, round to nearest even (what torch's .to(bfloat16) does)."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))
    return (u >> 16).astype(np.uint16).tobytes()


def convert(src, out_path, say=print, q4=False, q4_selector=False, tap_offset=-1):
    """Write the DF2P pack of the drafter GGUF `src` to `out_path` (through `out_path.part`, renamed when whole).  Returns the pack's size in bytes."""
    r = gguf.GGUFReader(str(src))
    try:
        if str(_key(r, "general.architecture")) != ARCH:
            raise NotADflashGguf("%s: the architecture is %r, not %r" % (Path(src).name, _key(r, "general.architecture"), ARCH))
        T = {t.name: t for t in r.tensors}
        k = lambda name, default=None: _key(r, "dflash." + name, default)
        N, L, I = int(k("embedding_length")), int(k("block_count")), int(k("feed_forward_length"))
        heads, kv, hd = int(k("attention.head_count")), int(k("attention.head_count_kv")), int(k("attention.key_length"))
        rank = int(k("selector_rank"))
        layers = k("target_layers")
        taps = [int(x) + int(tap_offset) for x in (layers if isinstance(layers, list) else [layers])]
        vocab = int(T["selector_predecessor.weight"].shape[1]) if "selector_predecessor.weight" in T else 0
        if vocab <= 0:
            raise NotADflashGguf("%s has no selector_predecessor.weight tensor" % Path(src).name)
        window = int(k("attention.sliding_window", 2048))
        meta = {
            "hidden": N, "layers": L, "heads": heads, "kv_heads": kv, "head_dim": hd, "inter": I, "window": window,
            "rope_theta": float(k("rope.freq_base")), "eps": float("%.6g" % float(k("attention.layer_norm_rms_epsilon", 1e-6))),
            "block": int(k("block_size", 8)), "conv_group": int(k("conv_group_size", 16)), "conv_kernel": int(k("conv_kernel_size", 2)),
            "mask_token": int(_key(r, "tokenizer.ggml.mask_token_id")), "rank": rank, "top_k": int(k("selector_top_k", 16)), "taps": taps,
            "vocab": vocab, "source": "GGUF dflash (%s)" % Path(src).name,
        }
        group = meta["conv_group"]
        tensors, blobs = [], []

        def add(name, dtype, shape, data):
            tensors.append({"name": name, "dtype": dtype, "shape": list(shape), "bytes": len(data)})
            blobs.append(data)

        def mat(gname, new, rows, cols):
            w = _dequant(T[gname], (rows, cols))
            add(new, "q4_0" if q4 else "q8_0", (rows, cols), P.quant_q4_0(w) if q4 else P.quant_q8_0(w))

        def vec(gname, new, shape):
            w = _dequant(T[gname], shape)
            add(new, "f32", shape, np.ascontiguousarray(w, np.float32).tobytes())

        conv = 4 * (N // group)
        mat("fc.weight", "fc.weight", N, len(taps) * N)
        vec("enc.output_norm.weight", "hidden_norm.weight", (N,))
        vec("output_norm.weight", "norm.weight", (N,))
        for l in range(L):
            b, p = "blk.%d." % l, "layers.%d." % l
            for g, n, rows, cols in (("attn_q", "self_attn.q_proj", heads * hd, N), ("attn_k", "self_attn.k_proj", kv * hd, N),
                                     ("attn_v", "self_attn.v_proj", kv * hd, N), ("attn_output", "self_attn.o_proj", N, heads * hd),
                                     ("ffn_gate", "mlp.gate_proj", I, N), ("ffn_up", "mlp.up_proj", I, N), ("ffn_down", "mlp.down_proj", N, I),
                                     ("attn_conv_proj", "attention_conv.kernel_projection", conv, N), ("ffn_conv_proj", "mlp_conv.kernel_projection", conv, N)):
                mat(b + g + ".weight", p + n + ".weight", rows, cols)
            for g, n, shape in (("attn_norm", "input_layernorm", (N,)), ("ffn_norm", "post_attention_layernorm", (N,)),
                                ("attn_q_norm", "self_attn.q_norm", (hd,)), ("attn_k_norm", "self_attn.k_norm", (hd,))):
                vec(b + g + ".weight", p + n + ".weight", shape)
            vec(b + "attn_conv_base", p + "attention_conv.base_kernel", (2, 2, N))
            vec(b + "ffn_conv_base", p + "mlp_conv.base_kernel", (2, 2, N))
        mat("selector_hidden.weight", "candidate_selector.hidden_projection.weight", rank, N)
        for g, n in (("selector_predecessor.weight", "predecessor_codebook"), ("selector_successor.weight", "successor_codebook")):
            w = _dequant(T[g], (vocab, rank))
            if q4_selector:
                add("candidate_selector." + n, "q4_0", w.shape, P.quant_q4_0(w))
            else:
                add("candidate_selector." + n, "bf16", w.shape, _bf16_bytes(w))
        out = Path(out_path)
        part = out.with_name(out.name + ".part")
        P.write_pack(str(part), meta, tensors, blobs, say=lambda *_: None)
        part.replace(out)
        size = out.stat().st_size
        say("wrote %s: %d tensors, %.1f MB (taps %s: run with --draft-tap block-input)" % (out, len(tensors), size / 1e6, ",".join(str(x) for x in taps)))
        return size
    finally:
        mm = getattr(getattr(r, "data", None), "_mmap", None)
        if mm is not None:
            mm.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("out")
    ap.add_argument("--q4_0", action="store_true", help="matrices as Q4_0 (smaller than the default Q8_0)")
    ap.add_argument("--q4_0-selector", dest="q4_selector", action="store_true", help="the selector's codebooks as Q4_0 rows (the default is bfloat16)")
    ap.add_argument("--tap-offset", type=int, default=-1, help="added to the GGUF's target_layers to give the pack's taps (default -1)")
    a = ap.parse_args(argv)
    try:
        convert(a.gguf, a.out, q4=a.q4_0, q4_selector=a.q4_selector, tap_offset=a.tap_offset)
    except (NotADflashGguf, KeyError) as e:
        sys.exit("dflash2_gguf_pack: %s" % (e if isinstance(e, NotADflashGguf) else "the file lacks %s" % e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
