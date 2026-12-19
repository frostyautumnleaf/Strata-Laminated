"""Gemma 4's text spelling, read by serve's OutputParser.

Gemma 4 writes its reasoning as a channel, `<|channel>thought\\n ... <channel|>`, and a tool call as one tagged span in its own small language:

    <|tool_call>call:NAME{key:<|"|>a string<|"|>,n:3,flag:true,list:[1,2],obj:{k:<|"|>v<|"|>}}<tool_call|>

(`<|"|>` quotes a string; numbers, true, false and null are bare; keys are bare).  serve's OutputParser reads `<think>` ... `</think>` and the Qwen XML call
`<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>`; `GemmaDialect.feed_channels()` splits the text into (kind, text) chunks - kind "reasoning" for
the channel, "text" for everything else with each call rewritten in the XML form once its `<tool_call|>` has arrived (a call is passed on whole: its arguments do not stream).
A tag split across two deltas is held back until it is complete.

Thinking: the chat template turns it on with `<|think|>` in the system turn (`enable_thinking`); the model then opens the channel itself.  Off is the template's default, so a request
that names no level gets the run config's default (`set_default`, the launcher's `--thinking on|off`), which is ON for this family (that is what the model is for).
"""
from __future__ import annotations

import json

CH_OPEN, CH_CLOSE = "<|channel>", "<channel|>"
CALL_OPEN, CALL_CLOSE = "<|tool_call>", "<tool_call|>"
QUOTE = '<|"|>'
RESP_OPEN = "<|tool_response>"
_TAGS = (CH_OPEN, CH_CLOSE, CALL_OPEN, CALL_CLOSE, RESP_OPEN)
_MAX_TAG = max(len(t) for t in _TAGS)


class GemmaDialect:
    """Stateful: one per reply."""

    def __init__(self):
        self.state = "text"          # text | head (after <|channel>, reading the channel's name up to its newline) | think | call
        self.buf = ""
        self.acc = ""                # the call (or the channel's name) being collected
        self.calls = 0

    @property
    def reasoning(self) -> bool:
        return self.state in ("head", "think")

    # ------------------------------------------------------------------ the call language
    @staticmethod
    def _parse_value(s: str, i: int):
        """-> (value, next index) of the value starting at s[i]."""
        if s.startswith(QUOTE, i):
            j = s.find(QUOTE, i + len(QUOTE))
            if j < 0:
                return s[i + len(QUOTE):], len(s)
            return s[i + len(QUOTE):j], j + len(QUOTE)
        if s.startswith("{", i):
            out, i = {}, i + 1
            while i < len(s) and s[i] != "}":
                j = i
                while j < len(s) and s[j] not in ":}":
                    j += 1
                key = s[i:j].strip()
                if s.startswith(QUOTE, i):               # a quoted key
                    key, j = GemmaDialect._parse_value(s, i)
                    while j < len(s) and s[j] != ":":
                        j += 1
                val, i = GemmaDialect._parse_value(s, j + 1)
                out[key] = val
                if i < len(s) and s[i] == ",":
                    i += 1
            return out, min(i + 1, len(s))
        if s.startswith("[", i):
            out, i = [], i + 1
            while i < len(s) and s[i] != "]":
                val, i = GemmaDialect._parse_value(s, i)
                out.append(val)
                if i < len(s) and s[i] == ",":
                    i += 1
            return out, min(i + 1, len(s))
        j = i
        while j < len(s) and s[j] not in ",}]":
            j += 1
        word = s[i:j].strip()
        if word == "true":
            return True, j
        if word == "false":
            return False, j
        if word in ("null", "none", "None"):
            return None, j
        try:
            return (int(word) if word.lstrip("-").isdigit() else float(word)), j
        except ValueError:
            return word, j

    @classmethod
    def call_to_xml(cls, body: str, complete: bool = True) -> str:
        """`call:NAME{...}` -> the Qwen XML call.  A body that is not a call is passed on as the text it was."""
        body = body.strip()
        if not body.startswith("call:"):
            return CALL_OPEN + body + (CALL_CLOSE if complete else "")
        rest = body[5:]
        k = rest.find("{")
        name = (rest if k < 0 else rest[:k]).strip()
        args = {}
        if k >= 0:
            args, _ = cls._parse_value(rest, k)
            if not isinstance(args, dict):
                args = {}
        out = [f"<tool_call>\n<function={name}>\n"]
        for key, val in args.items():
            text = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
            out.append(f"<parameter={key}>\n{text}\n</parameter>\n")
        if complete:
            out.append("</function>\n</tool_call>")           # a cut call is left open: the parser reads it as the unfinished call it is, never as one to run
        return "".join(out)

    # ------------------------------------------------------------------ the stream
    def _next_tag(self, text: str):
        """-> (index, tag) of the earliest complete tag, or (index where a partial tag may start, None), or (-1, None)."""
        best, tag = -1, None
        for t in _TAGS:
            i = text.find(t)
            if i >= 0 and (best < 0 or i < best):
                best, tag = i, t
        if best >= 0:
            return best, tag
        for n in range(min(_MAX_TAG - 1, len(text)), 0, -1):          # a tail that begins a tag stays held back
            tail = text[-n:]
            if any(t.startswith(tail) for t in _TAGS):
                return len(text) - n, None
        return -1, None

    def feed_channels(self, delta: str, final: bool = False, reason: str | None = None) -> list[tuple[str, str]]:
        self.buf += delta
        out: list[tuple[str, str]] = []

        def emit(kind: str, text: str) -> None:
            if text:
                if out and out[-1][0] == kind:
                    out[-1] = (kind, out[-1][1] + text)
                else:
                    out.append((kind, text))

        while self.buf:
            if self.state == "head":                       # `thought\n`: the channel's name, then the reasoning
                nl = self.buf.find("\n")
                if nl < 0:
                    if not final:
                        break
                    self.acc, self.buf = self.buf, ""
                    break
                self.buf = self.buf[nl + 1:]
                self.state = "think"
                continue
            at, tag = self._next_tag(self.buf)
            if at < 0 or (tag is None and final):
                at, tag = (len(self.buf), None)
            if self.state == "call":
                if tag == CALL_CLOSE:
                    self.acc += self.buf[:at]
                    emit("text", self.call_to_xml(self.acc))
                    self.acc, self.buf, self.state = "", self.buf[at + len(CALL_CLOSE):], "text"
                    self.calls += 1
                    continue
                if tag is None and at < len(self.buf) and not final:
                    self.acc += self.buf[:at]
                    self.buf = self.buf[at:]
                    break
                self.acc += self.buf[:at] if tag is None else self.buf[:at + len(tag)]
                self.buf = "" if tag is None else self.buf[at + len(tag):]
                continue
            kind = "reasoning" if self.state == "think" else "text"
            if tag is None:
                if at < len(self.buf) and not final:
                    emit(kind, self.buf[:at])
                    self.buf = self.buf[at:]
                    break
                emit(kind, self.buf)
                self.buf = ""
                break
            emit(kind, self.buf[:at])
            self.buf = self.buf[at + len(tag):]
            if tag == CH_OPEN:
                self.state = "head"
            elif tag == CH_CLOSE:
                self.state = "text"
            elif tag == CALL_OPEN:
                self.state, self.acc = "call", ""
            elif tag == RESP_OPEN:                         # the end of a call turn: nothing the user reads
                pass
            # a stray CALL_CLOSE in text is dropped
        if final:
            if self.state == "call" and self.acc:
                emit("text", self.call_to_xml(self.acc, complete=False).rstrip("\n"))
            elif self.state == "head" and self.acc:
                emit("reasoning", self.acc)
            self.state, self.acc = "text", ""
        return out

    def feed(self, delta: str, final: bool = False) -> str:
        """The whole stream as the Qwen form (reasoning in `<think>` tags), for tests and the monitor."""
        text, was = "", self.reasoning
        for kind, chunk in self.feed_channels(delta, final):
            if kind == "reasoning" and not was:
                text += "<think>\n"
            elif kind != "reasoning" and was:
                text += "</think>\n\n"
            was = kind == "reasoning"
            text += chunk
        if was and not self.reasoning:
            text += "</think>\n\n"
        return text


def translate(text: str) -> str:
    return GemmaDialect().feed(text, final=True)


def force_text(force):
    """forced_call's opening of the call the reply must make (Qwen's spelling) in Gemma's: `<tool_call>\\n<function=NAME>\\n` -> `<|tool_call>call:NAME{`."""
    if not isinstance(force, str):
        return force
    import re
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    return CALL_OPEN + ("call:" + m.group(1) + "{" if m.group(1) else "")


# ---- thinking: the template's switch is `enable_thinking` (off when missing) ----
_DEFAULT_ON = True
_OFF_WORDS = frozenset({"none", "off", "no_think", "disabled", "false", "0", "no", "minimal"})


def set_default(word) -> None:
    global _DEFAULT_ON
    _DEFAULT_ON = str(word or "on").strip().lower() in ("on", "true", "1", "yes", "high", "medium", "low")


def default_on() -> bool:
    return _DEFAULT_ON


def wants_thinking(kwargs: dict | None) -> bool:
    kwargs = kwargs or {}
    en = kwargs.get("enable_thinking")
    if isinstance(en, bool):
        return en
    if en is not None:
        return str(en).strip().lower() not in _OFF_WORDS
    for key in ("reasoning_effort", "thinking_mode"):
        value = kwargs.get(key)
        if value is None or value == "":
            continue
        if value is False or value == 0:
            return False
        if value is True:
            return True
        return str(value).strip().lower() not in _OFF_WORDS
    return _DEFAULT_ON


def template_kwargs(kwargs: dict | None) -> dict:
    out = dict(kwargs or {})
    out["enable_thinking"] = wants_thinking(out)
    out.pop("reasoning_effort", None)
    out.pop("thinking_mode", None)
    out.setdefault("bos_token", "<bos>")           # the template opens with it; the tokenizer reads it as the special token (id 2)
    return out
