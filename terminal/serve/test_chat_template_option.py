"""--chat-template-file / --chat-template (llama.cpp's options of the same names): the chat template the person names replaces the model's own.

Asked for with the command line, the run config (chat_template_file, chat_template) or $STRATA_CHAT_TEMPLATE_FILE, in that order.  A template that
is not there, is not Jinja or cannot render a plain chat is refused at the start with a sentence; llama.cpp's built-in names are not templates here.

    python -m unittest serve.test_chat_template_option -v
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, custom_chat_template, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MINE = "{% for m in messages %}[[{{ m.role }}]]{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}[[assistant]]{% endif %}"


def args(**kw):
    return argparse.Namespace(**{"chat_template_file": None, "chat_template": None, **kw})


class Asked(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.file = Path(self.dir.name) / "mine.jinja"
        self.file.write_text(MINE, encoding="utf-8")

    def refused(self, a, cfg=None, env=None):
        with self.assertRaises(SystemExit) as ctx:
            custom_chat_template(a, cfg or {}, env or {})
        return str(ctx.exception)

    def test_nothing_asked_nothing_changes(self):
        self.assertIsNone(custom_chat_template(args(), {}, {}))
        self.assertIsNone(custom_chat_template(args(chat_template_file="  "), {"chat_template": ""}, {"STRATA_CHAT_TEMPLATE_FILE": ""}))

    def test_a_file(self):
        t = custom_chat_template(args(chat_template_file=str(self.file)), {}, {})
        self.assertIsInstance(t, ChatTemplate)
        self.assertEqual(t.render([{"role": "user", "content": "hi"}]), "[[user]]hi\n[[assistant]]")

    def test_the_text_itself(self):
        t = custom_chat_template(args(chat_template=MINE), {}, {})
        self.assertEqual(t.render([{"role": "user", "content": "hi"}], add_generation_prompt=False), "[[user]]hi\n")

    def test_a_file_with_a_byte_order_mark(self):
        self.file.write_bytes(b"\xef\xbb\xbf" + MINE.encode())
        t = custom_chat_template(args(chat_template_file=str(self.file)), {}, {})
        self.assertTrue(t.render([{"role": "user", "content": "hi"}]).startswith("[[user]]"))

    def test_the_order_is_command_line_then_config_then_environment(self):
        other = Path(self.dir.name) / "other.jinja"
        other.write_text(MINE.replace("[[", "<<"), encoding="utf-8")
        cfg = {"chat_template_file": str(other), "chat_template": MINE}
        env = {"STRATA_CHAT_TEMPLATE_FILE": str(other)}
        msgs = [{"role": "user", "content": "x"}]
        self.assertIn("[[user]]", custom_chat_template(args(chat_template_file=str(self.file)), cfg, env).render(msgs))
        self.assertIn("[[user]]", custom_chat_template(args(chat_template=MINE), cfg, env).render(msgs))
        self.assertIn("<<user]]", custom_chat_template(args(), {"chat_template_file": str(other)}, {}).render(msgs))
        self.assertIn("[[user]]", custom_chat_template(args(), {"chat_template": MINE}, env).render(msgs))
        self.assertIn("<<user]]", custom_chat_template(args(), {}, env).render(msgs))

    def test_a_file_that_is_not_there(self):
        self.assertIn("is not a file", self.refused(args(chat_template_file=str(self.file) + ".gone")))

    def test_a_built_in_name_of_llama_cpp(self):
        said = self.refused(args(chat_template="chatml"))
        self.assertIn("not a Jinja template", said)
        self.assertIn("--chat-template-file", said)

    def test_broken_jinja(self):
        self.assertIn("does not work", self.refused(args(chat_template="{% for m in messages %}{{ m.content }}")))

    def test_a_template_that_cannot_render_a_plain_chat(self):
        said = self.refused(args(chat_template="{{ raise_exception('only a system message is allowed') }}"))
        self.assertIn("only a system message is allowed", said)

    def test_the_template_of_a_qwen4_chat_is_still_known_as_qwen4(self):
        qwen4 = ROOT / "tests/data/qwen4/chat_template.jinja"
        if not qwen4.is_file():
            self.skipTest("no Qwen4 template in the tree")
        t = custom_chat_template(args(chat_template_file=str(qwen4)), {}, {})
        self.assertTrue(t._is_qwen4)


class Used(unittest.TestCase):
    """A request is rendered with the template that was given, not the model's own."""

    @classmethod
    def setUpClass(cls):
        class Recording(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                cls.prompt = bytes(i for i in ids if i < 256).decode("utf-8", "replace")
                yield from super().generate(ids, max_new, sampling, cancel, embeddings)

        tok = ByteTokenizer()
        engine = Recording(tok, "ok", max_context=8192)
        cls.svc = Service(engine, tok, custom_chat_template(args(chat_template=MINE), {}, {}))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_the_prompt_is_the_one_the_template_writes(self):
        body = {"model": "m", "messages": [{"role": "user", "content": "hello there"}], "max_tokens": 4}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()
        self.assertEqual(self.prompt, "[[user]]hello there\n[[assistant]]")


if __name__ == "__main__":
    unittest.main()
