"""Unsloth's *shared* MTP drafters: a draft layer in a GGUF of its own that has no token embedding and no output matrix, and drafts with the ones of the model it runs beside.

Unsloth's llama.cpp (unslothai/llama.cpp#240, "qwen4exp: run MTP heads that share the target's token_embd and output") marks such a file with the key `qwen4exp.nextn_shared_target_tensors = true`
and leaves `token_embd.weight` and `output.weight` out of it (the 49-block Qwen3.8-Flash-Next one is 2.8 GB instead of 4.9 GB: `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`).  llama.cpp needs the main
model of the same width and vocabulary at load and only runs the head as a draft model.

Strata's draft layer has always read both from the main model (core/mtp.cpp: MtpDrafter reads token_embd.weight and output.weight from the main model's weights and native head; dense.bin never
carries them), so a shared drafter needs no engine change: tools/qwen4_mtp_rt.py packs its one block `blk.<trunk>` into the usual runtime folder (`--experts native`: the file's own expert quant,
nothing re-quantized) and the engine checks the widths at load (experts.txt says n_embd / n_expert).  This module is the part around that: finding such a file, saying plainly why one is not usable,
and the folder name of its runtime.  It reads only a GGUF's header, never a weight.
"""
from __future__ import annotations

import re
from pathlib import Path

#: the key llama.cpp writes (and reads) on a shared head
SHARED_KEY = "qwen4exp.nextn_shared_target_tensors"
#: the files Unsloth publishes: `mtp-<model>-shared-<quant>.gguf` (a file that is not marked shared is a plain sidecar and is left to the other routes)
SHARED_GLOB = "mtp-*-shared-*.gguf"
#: the tensors a shared head must not carry (it borrows them)
HEAD_TENSORS = ("token_embd.weight", "output.weight")


def rt_name(path) -> str:
    """The folder name of the runtime made from a shared drafter file: `mtp-rt-<file stem>`, so two quants (or two models' drafters) never share a folder."""
    return "mtp-rt-" + Path(str(path)).stem


def _header(path):
    from tools.gguf_reader import GGUFFile
    g = GGUFFile(Path(path))
    names = {t.name for t in (g.tensors.values() if isinstance(g.tensors, dict) else g.tensors)}
    return g.metadata, names


def _facts(path) -> dict:
    """The header facts of any qwen4exp GGUF: {"n_embd", "n_expert", "n_mtp", "trunk", "vocab", "names", "meta"}.  Raises ValueError (a plain sentence) for a file that is not one."""
    name = Path(str(path)).name
    try:
        meta, names = _header(path)
    except Exception as e:                                       # noqa: BLE001 - an unreadable file is a problem to say, never a crash
        raise ValueError(f"{name} cannot be read as a GGUF file ({e})") from None
    if meta.get("general.architecture") != "qwen4exp":
        raise ValueError(f"{name} is not a Qwen4 (qwen4exp) file")
    try:
        n_embd, n_expert = int(meta["qwen4exp.embedding_length"]), int(meta["qwen4exp.expert_count"])
        n_mtp = int(meta.get("qwen4exp.nextn_predict_layers", 0) or 0)
        trunk = int(meta["qwen4exp.block_count"]) - n_mtp
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{name} does not say its width and experts") from None
    toks = meta.get("tokenizer.ggml.tokens")
    return {"n_embd": n_embd, "n_expert": n_expert, "n_mtp": n_mtp, "trunk": trunk, "vocab": len(toks) if toks is not None else None, "names": names, "meta": meta}


def inspect(path) -> dict:
    """What a drafter file says about itself (header only): _facts plus {"shared", "has_head"}.  Raises ValueError for a file that is not a qwen4exp GGUF with an MTP block."""
    info = _facts(path)
    if info["n_mtp"] < 1:
        raise ValueError(f"{Path(str(path)).name} has no draft layer (nextn_predict_layers is {info['n_mtp']})")
    flag = info["meta"].get(SHARED_KEY)
    has_head = any(t in info["names"] for t in HEAD_TENSORS)
    return {**info, "shared": bool(flag) if flag is not None else not has_head, "has_head": has_head}


def problem(path, main=None) -> str | None:
    """Why this file is not a shared drafter Strata can run (and, with `main` - the model's first GGUF file - not for that model), in plain words; None when it is one.

    Checked: a qwen4exp GGUF with an MTP block `blk.<trunk>` of the tensors the runtime packs, marked shared, a dense draft block (compress ratio 0: the runtime has no compressed-attention state),
    and - when the main model's file is given - the same width, experts and (when both files list a tokenizer) the same vocabulary size, which is llama.cpp's own rule for the shared tensors."""
    name = Path(str(path)).name
    try:
        info = inspect(path)
    except ValueError as e:
        return str(e)
    if not info["shared"]:
        return f"{name} is not a shared drafter (it has its own token embedding and output: use it as an ordinary draft-layer file)"
    trunk, names, meta = info["trunk"], info["names"], info["meta"]
    need = [f"blk.{trunk}.{t}" for t in ("attn_q.weight", "attn_output.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
                                         "nextn.eh_proj.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight")]
    miss = [n for n in need if n not in names]
    if miss:
        return f"{name} has no usable draft layer (missing {miss[0]})"
    for pair in ("hc_attn", "hc_ffn"):                           # the projections come merged (down_inject) or as a pair (down + inject)
        b = f"blk.{trunk}.{pair}"
        if f"{b}_down_inject.weight" not in names and not (f"{b}_down.weight" in names and f"{b}_inject.weight" in names):
            return f"{name} has no usable draft layer (missing {b}_down_inject.weight or {b}_down.weight and {b}_inject.weight)"
    ratios = meta.get("qwen4exp.attention.compress_ratios")
    if ratios is not None:
        try:
            ratio = int(list(ratios)[trunk])
        except (IndexError, TypeError, ValueError):
            ratio = 0
        if ratio > 0:
            return f"{name}: its draft block has compress ratio {ratio}; only a dense draft block (ratio 0) is supported"
    if main is not None:
        try:
            m = _facts(main)                                     # the main model: any qwen4exp file (shard 1 carries the keys and the tokenizer)
        except ValueError:
            m = None
        if m is not None:
            if (info["n_embd"], info["n_expert"]) != (m["n_embd"], m["n_expert"]):
                return (f"{name} is for another model ({info['n_embd']} wide, {info['n_expert']} experts); this model is {m['n_embd']} wide with {m['n_expert']} experts")
            if info["vocab"] and m["vocab"] and info["vocab"] != m["vocab"]:
                return f"{name} has a vocabulary of {info['vocab']} tokens, this model's is {m['vocab']}: a shared drafter needs the same one"
    return None


def find(folders, main=None) -> Path | None:
    """The shared drafter a person already has: the first `mtp-*-shared-*.gguf` in `folders` (or a folder's MTP/ subfolder) that `problem` accepts for `main`; None when there is none.
    A file that is not usable is skipped (the caller says why through `problem`)."""
    seen: list[Path] = []
    for d in folders:
        for base in (Path(d), Path(d) / "MTP"):
            try:
                for p in sorted(base.glob(SHARED_GLOB)):
                    if p.is_file() and not p.name.endswith(".part") and p not in seen:
                        seen.append(p)
            except OSError:
                continue
    for p in seen:
        if problem(p, main) is None:
            return p
    return None


def is_shared_name(name: str) -> bool:
    """Does a file name look like one of Unsloth's shared drafters?  (only for a hint before the header is read)"""
    return bool(re.fullmatch(r"mtp-.+-shared-.+\.gguf", str(name)))
