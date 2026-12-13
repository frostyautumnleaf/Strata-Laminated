"""serve/test_token_routes.py - the tokenizer's own routes (llama.cpp's /tokenize, /detokenize, /apply-template) and the exact
count of an OpenAI chat request, so a client counts the model's real tokens and does not guess from the length of a text.

    python -m unittest serve.test_token_routes -v
"""
from __future__ import annotations

import http.client
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class TokenRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.tok = tok
        cls.svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        finally:
            c.close()

    def test_tokenize_and_back(self):
        code, got = self.post("/tokenize", {"content": "hello, wörld"})
        self.assertEqual(code, 200)
        self.assertEqual(got["tokens"], self.tok.encode("hello, wörld", parse_special=True))
        code, back = self.post("/detokenize", {"tokens": got["tokens"]})
        self.assertEqual((code, back["content"]), (200, "hello, wörld"))

    def test_pieces(self):
        _, got = self.post("/tokenize", {"content": "abc", "with_pieces": True})
        self.assertEqual([p["id"] for p in got["tokens"]], self.tok.encode("abc", parse_special=True))
        self.assertTrue(all("piece" in p for p in got["tokens"]))

    def test_many_texts_in_one_request(self):
        texts = ["", "a", "tool result: {\"path\": \"/x/y\"}"]
        code, got = self.post("/tokenize", {"contents": texts})
        self.assertEqual(code, 200)
        self.assertEqual(got["counts"], [len(self.tok.encode(t, parse_special=True)) for t in texts])

    def test_bad_bodies_are_400(self):
        for path, body in (("/tokenize", {}), ("/tokenize", {"content": 3}), ("/tokenize", {"contents": ["a", 1]}),
                           ("/detokenize", {"tokens": ["a"]}), ("/detokenize", {"tokens": [-1]}), ("/detokenize", {})):
            code, _ = self.post(path, body)
            self.assertEqual(code, 400, (path, body))

    def test_count_is_the_prompt_the_request_would_read(self):
        body = {"model": "strata", "messages": [{"role": "system", "content": "Be brief."},
                                                {"role": "user", "content": "hi"}]}
        code, counted = self.post("/v1/chat/completions/count_tokens", body)
        self.assertEqual(code, 200)
        code, tpl = self.post("/apply-template", body)
        self.assertEqual(code, 200)
        self.assertIn("Be brief.", tpl["prompt"])
        self.assertEqual(counted["input_tokens"], len(self.tok.encode(tpl["prompt"], parse_special=True)))

    def test_count_grows_with_the_conversation_and_tools(self):
        base = {"model": "strata", "messages": [{"role": "user", "content": "hi"}]}
        longer = {"model": "strata", "messages": base["messages"] + [{"role": "assistant", "content": "hello"},
                                                                     {"role": "user", "content": "x" * 400}]}
        tooled = {**base, "tools": [{"type": "function", "function": {"name": "read", "description": "d",
                                                                      "parameters": {"type": "object", "properties": {}}}}]}
        n = lambda b: self.post("/v1/chat/completions/count_tokens", b)[1]["input_tokens"]
        self.assertGreater(n(longer), n(base) + 300)
        self.assertGreater(n(tooled), n(base))

    def test_count_holds_the_image_tokens_of_each_picture(self):
        picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        body = {"model": "strata", "messages": [{"role": "user", "content": [picture, {"type": "text", "text": "two"}, picture]}]}
        reader = mock.MagicMock()
        reader.all_cached.return_value = True
        reader.encode_all.return_value = [(Path("a"), 300), (Path("b"), 4096)]
        with mock.patch.object(self.svc, "vision", None):
            code, plain = self.post("/v1/chat/completions/count_tokens", body)
        self.assertEqual((code, plain["pictures_counted"]), (200, False))
        with mock.patch.object(self.svc, "vision", reader):
            code, counted = self.post("/v1/chat/completions/count_tokens", body)
        self.assertEqual((code, counted["pictures_counted"]), (200, True))
        # each picture's one marker became as many as the reader made of it
        pad = len(self.tok.encode("<|image_pad|>", parse_special=True))
        self.assertEqual(counted["input_tokens"], plain["input_tokens"] + (300 + 4096 - 2) * pad)

    def test_an_empty_conversation_is_400(self):
        code, _ = self.post("/v1/chat/completions/count_tokens", {"model": "strata", "messages": []})
        self.assertEqual(code, 400)


if __name__ == "__main__":
    unittest.main()
