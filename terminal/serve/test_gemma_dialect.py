"""Gemma 4's text spelling (serve/gemma_dialect.py), its parser (frontend.GemmaOutputParser), the template switch, the tool-format detection and the kind (serve/gemma_kind.py).
No engine, no server.  The raw-text tokenizer is checked against a real GGUF when STRATA_GEMMA_GGUF names one (the corpus was compared with llama.cpp's llama-tokenize: 324 strings, no
difference)."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
for sub in ("", "tools"):
    if str(TERMINAL / sub) not in sys.path:
        sys.path.insert(0, str(TERMINAL / sub))

from serve import gemma_dialect as D, gemma_kind as K, toolformat
from serve.frontend import ChatTemplate, GemmaOutputParser, parser_for_template

TEMPLATE = TERMINAL / "tests" / "data" / "gemma4" / "chat_template.jinja"
WEATHER = [{"name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}]
CALL = '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>,days:3}<tool_call|>'
QWEN = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"


def chunks(text: str, size: int):
    d = D.GemmaDialect()
    out = []
    for i in range(0, len(text), size):
        out += d.feed_channels(text[i:i + size])
    out += d.feed_channels("", final=True)
    merged = []
    for kind, t in out:
        if merged and merged[-1][0] == kind:
            merged[-1] = (kind, merged[-1][1] + t)
        else:
            merged.append((kind, t))
    return merged


class DialectTest(unittest.TestCase):
    def test_a_call_becomes_the_qwen_form(self):
        self.assertEqual(chunks(CALL, 1000), [("text", QWEN)])

    def test_every_split_gives_the_same_result(self):
        text = f"<|channel>thought\nplan it<channel|>Let me check.\n{CALL}{CALL}"
        want = chunks(text, 10000)
        self.assertEqual(want[0], ("reasoning", "plan it"))
        for size in (1, 2, 3, 5, 7, 11):
            self.assertEqual(chunks(text, size), want, size)

    def test_values(self):
        got = D.GemmaDialect.call_to_xml('call:f{a:<|"|>x, y<|"|>,b:true,c:null,d:[1,2.5,<|"|>s<|"|>],e:{k:<|"|>v<|"|>,n:-3}}')
        self.assertIn("<parameter=a>\nx, y\n</parameter>", got)
        self.assertIn("<parameter=b>\ntrue\n</parameter>", got)
        self.assertIn("<parameter=c>\nnull\n</parameter>", got)
        self.assertIn('[1, 2.5, "s"]', got)
        self.assertIn('{"k": "v", "n": -3}', got)

    def test_a_cut_call_is_left_open(self):
        out = chunks('<|tool_call>call:get_weather{city:<|"|>Pa', 4)
        self.assertEqual(len(out), 1)
        self.assertNotIn("</tool_call>", out[0][1])

    def test_thinking_words(self):
        D.set_default("on")
        self.assertTrue(D.wants_thinking({}))
        self.assertFalse(D.wants_thinking({"enable_thinking": False}))
        self.assertFalse(D.wants_thinking({"reasoning_effort": "none"}))
        self.assertTrue(D.wants_thinking({"reasoning_effort": "high"}))
        D.set_default("off")
        self.assertFalse(D.wants_thinking({}))
        D.set_default("on")


class ParserTest(unittest.TestCase):
    def run_parser(self, text, size=7, reason="stop"):
        p = GemmaOutputParser(thinking=True, tools=WEATHER)
        ev = []
        for i in range(0, len(text), size):
            ev += p.feed(text[i:i + size])
        return ev + p.finish(reason)

    def test_reasoning_then_call(self):
        ev = self.run_parser(f"<|channel>thought\nhmm<channel|>{CALL}")
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "hmm")
        calls = [e.call for e in ev if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris", "days": 3})])

    def test_answer_only(self):
        ev = self.run_parser("Direct answer.")
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Direct answer.")
        self.assertFalse([e for e in ev if e.kind == "reasoning"])

    def test_two_calls(self):
        ev = self.run_parser(CALL + CALL)
        self.assertEqual(len([e for e in ev if e.kind == "tool_call"]), 2)

    def test_a_cut_call_is_no_call(self):
        ev = self.run_parser('<|tool_call>call:get_weather{city:<|"|>Pa', reason="length")
        self.assertFalse([e for e in ev if e.kind == "tool_call"])


@unittest.skipUnless(TEMPLATE.is_file(), "the Gemma 4 chat template fixture is missing")
class TemplateTest(unittest.TestCase):
    def test_tool_format_and_parser(self):
        src = TEMPLATE.read_text(encoding="utf-8")
        self.assertEqual(toolformat.tool_format(src), "gemma4")
        self.assertIs(parser_for_template(src), GemmaOutputParser)

    def test_render_thinking_tools_and_images(self):
        t = ChatTemplate(str(TEMPLATE))
        on = t.render([{"role": "user", "content": "hi"}])
        self.assertTrue(on.startswith("<bos><|turn>system\n<|think|>"))
        off = t.render([{"role": "user", "content": "hi"}], enable_thinking=False)
        self.assertNotIn("<|think|>", off)
        withtools = t.render([{"role": "user", "content": "hi"}], tools=WEATHER)
        self.assertIn("declaration:get_weather", withtools)
        pic = t.render([{"role": "user", "content": [{"type": "image", "source": "x"}, {"type": "text", "text": "what"}]}])
        self.assertIn("<|image|>what", pic)
        self.assertTrue(all(t.caps[k] for k in ("supports_tools", "supports_tool_calls", "supports_system_role", "supports_parallel_tool_calls")), t.caps)


class KindTest(unittest.TestCase):
    def test_detection(self):
        self.assertTrue(K.is_gemma({"arch": "gemma4"}) and K.is_gemma({"arch": "muse-glimmer"}) and K.is_gemma({"exe": "component:strata-gemma"}) and K.is_gemma({"exe": "/x/strata-gemma"}))
        self.assertFalse(K.is_gemma({"arch": "ling32"}) or K.is_gemma(None) or K.is_gemma({}))
        self.assertTrue(K.is_gemma_model_path("/m/gemma-4-E4B-it-UD-Q8_K_XL.gguf"))
        self.assertTrue(K.is_gemma_model_path("/m/Muse-Glimmer-1.5-30B-Q4_K_XL.gguf"))
        self.assertFalse(K.is_gemma_model_path("/m/mmproj-gemma-4-BF16.gguf"))
        self.assertEqual(K.arch_of_path("/m/Muse-Glimmer-1.5-30B-Q4_K_XL.gguf"), "muse-glimmer")

    def test_engine_args_drop_missing_files(self):
        cfg = {"arch": "gemma4", "args": ["--model", "/m/g.gguf", "--mmproj", "/nonexistent/mm.gguf", "--ctx", "8192"]}
        self.assertEqual(K.engine_args(cfg, announce=False), ["--model", "/m/g.gguf", "--ctx", "8192"])
        cfg = {"arch": "gemma4", "args": ["--model", "/m/g.gguf", "--lora", "/nonexistent/adapter.gguf", "--lora-scale", "0.5", "--loop-adapter", "/nonexistent/l.gguf"]}
        self.assertEqual(K.engine_args(cfg, announce=False), ["--model", "/m/g.gguf", "--lora-scale", "0.5"])
        cfg = {"arch": "gemma4", "args": ["--model", "/m/g.gguf", "--mtp", "/nonexistent/mtp.gguf", "--mtp-draft", "3"]}
        self.assertEqual(K.engine_args(cfg, announce=False), ["--model", "/m/g.gguf", "--mtp-draft", "3"])
        here = os.path.abspath(__file__)
        cfg = {"arch": "gemma4", "args": ["--model", "/m/g.gguf", "--lora", here]}
        self.assertEqual(K.engine_args(cfg, announce=False), ["--model", "/m/g.gguf", "--lora", here])

    def test_stat_mtp(self):
        self.assertEqual(K.parse_stat("STAT decode_tps=150.5 prefill_tps=900 mtp_drafted=81 mtp_accepted=38"), {"decode_tps": 150.5, "prefill_tps": 900.0, "mtp_drafted": 81.0, "mtp_accepted": 38.0})

    def test_stat(self):
        self.assertEqual(K.parse_stat("STAT decode_tps=95.2 prefill_tps=878 loop_passes=2"), {"decode_tps": 95.2, "prefill_tps": 878.0, "loop_passes": 2.0})


@unittest.skipUnless(os.environ.get("STRATA_GEMMA_GGUF"), "STRATA_GEMMA_GGUF names no Gemma 4 GGUF")
class TokenizerTest(unittest.TestCase):
    def test_round_trip_and_files(self):
        import strata_tokenizer as ST
        import tempfile
        tk = ST.Tokenizer.from_gguf(os.environ["STRATA_GEMMA_GGUF"])
        for s in ("Hello, world!", "a\n\n\nb", "  spaces  ", "你好", "😀", "x" * 300, "<turn|>"):
            self.assertEqual(tk.decode(tk.encode(s, parse_special=False)), s)
        self.assertEqual(tk.encode("<turn|>", parse_special=True), [106])
        with tempfile.TemporaryDirectory() as td:
            ST.extract(os.environ["STRATA_GEMMA_GGUF"], td)
            merges = (Path(td) / "tokenizer" / "merges.txt").read_text(encoding="utf-8").split("\n")
            self.assertEqual(ST.unescape_merges(merges)[:5000], [" ".join(k) for k, _ in sorted(tk.ranks.items(), key=lambda kv: kv[1])][:5000])


if __name__ == "__main__":
    unittest.main()
