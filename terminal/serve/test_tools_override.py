"""`chat_template_kwargs.tools` on /v1/chat/completions: the list written into the prompt, while `tools` stays what the
model may call (a client that keeps a chat's prompt start stable for the cache and switches a tool on mid-chat).  Real
HTTP against a stand-in engine, with the Qwen4 and the Qwen3.8 templates."""

import json
import unittest
import urllib.error
import urllib.request

from serve.server import ChatTemplate, MockEngine, Service, serve
from serve.test_server import CTX, ROOT, ByteTokenizer

TEMPLATES = {"qwen4": ROOT / "tests/data/qwen4/chat_template.jinja", "qwen3.8": ROOT / "serve/chat_template.jinja"}


def tool(name, **properties):
    return {"type": "function", "function": {"name": name, "description": f"{name} it", "parameters": {
        "type": "object", "properties": properties or {"command": {"type": "string"}}}}}


RUN, A, B = tool("run_terminal"), tool("a"), tool("b", count={"type": "integer"}, text={"type": "string"})


def call(name, **parameters):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in parameters.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class Recording(MockEngine):
    def generate(self, ids, *args, **kwargs):
        self.prompts.append(list(ids))
        yield from super().generate(ids, *args, **kwargs)


class Server(unittest.TestCase):
    template = "qwen4"

    def start(self, reply):
        tok = ByteTokenizer()
        engine = Recording(tok, reply, max_context=CTX)
        engine.prompts = []
        svc = Service(engine, tok, ChatTemplate(TEMPLATES[self.template]))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.engine, self.base = engine, f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(self, tools=None, shown=..., messages=None, **more):
        ctk = {"enable_thinking": False, **({} if shown is ... else {"tools": shown})}
        body = {"model": "m", "max_tokens": 400, "chat_template_kwargs": ctk,
                "messages": messages or [{"role": "user", "content": "hi"}], **({"tools": tools} if tools else {}), **more}
        request = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as r:
            text = r.read().decode()
        return text if more.get("stream") else json.loads(text)["choices"][0]

    def prompt(self, **kwargs):
        self.post(**kwargs)
        return self.engine.prompts[-1]


class ToolsOverride(Server):
    def test_an_empty_list_is_the_prompt_without_tools_and_the_call_still_parses(self):
        self.start(call("run_terminal", command="ls"))
        plain = self.prompt()
        self.assertEqual(self.prompt(tools=[RUN], shown=[]), plain)
        self.assertNotEqual(self.prompt(tools=[RUN]), plain)
        choice = self.post(tools=[RUN], shown=[])
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "run_terminal")

    def test_a_tool_left_out_of_the_prompt_is_parsed_with_its_own_schema(self):
        self.start(call("b", count=3, text=5))
        turn_one = self.prompt(tools=[A])
        self.assertEqual(self.prompt(tools=[A, B], shown=[A]), turn_one)       # so the prefix cache carries on
        function = self.post(tools=[A, B], shown=[A])["message"]["tool_calls"][0]["function"]
        self.assertEqual((function["name"], json.loads(function["arguments"])), ("b", {"count": 3, "text": "5"}))
        stream = self.post(tools=[A, B], shown=[A], stream=True)
        deltas = [json.loads(line[6:])["choices"][0]["delta"] for line in stream.splitlines() if line.startswith("data: {")]
        pieces = [c["function"] for d in deltas for c in d.get("tool_calls", [])]
        self.assertEqual(pieces[0]["name"], "b")
        self.assertEqual(json.loads("".join(p.get("arguments", "") for p in pieces)), {"count": 3, "text": "5"})

    def test_a_history_with_a_call_to_the_added_tool_renders_as_with_the_shown_list(self):
        self.start("done")
        history = [{"role": "user", "content": "hi"},
                   {"role": "assistant", "content": "", "tool_calls": [
                       {"id": "c1", "type": "function", "function": {"name": "b", "arguments": '{"count": 1}'}}]},
                   {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                   {"role": "system", "content": "tool b is now on"}]
        self.assertEqual(self.prompt(tools=[A, B], shown=[A], messages=history), self.prompt(tools=[A], messages=history))
        text = bytes(t for t in self.engine.prompts[-1] if t < 256).decode(errors="replace")
        self.assertIn("system\ntool b is now on", text)      # the late system message stays one

    def test_a_name_that_is_not_in_tools_stays_text(self):
        self.start(call("c", command="ls"))
        choice = self.post(tools=[A, B], shown=[A])
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertIn("<function=c>", choice["message"]["content"])

    def test_a_named_tool_choice_may_name_a_tool_the_prompt_leaves_out(self):
        self.start("</function>\n</tool_call>")
        forced = self.prompt(tools=[A, B], shown=[A], tool_choice={"type": "function", "function": {"name": "b"}})
        self.assertGreater(len(forced), len(self.prompt(tools=[A], shown=[A])))
        none = self.prompt(tools=[A, B], shown=[A], tool_choice="none")
        self.assertEqual(none, self.prompt())

    def test_a_value_that_is_no_tool_list_is_a_400(self):
        self.start("x")
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.post(tools=[A], shown=["a"])
        self.assertEqual(caught.exception.code, 400)
        self.assertIn("chat_template_kwargs.tools", caught.exception.read().decode())

    def test_health_says_it_is_supported(self):
        self.start("x")
        with urllib.request.urlopen(self.base + "/health", timeout=30) as r:
            self.assertIs(json.load(r)["chat_template_tools_override"], True)


class ToolsOverrideQwen38(Server):
    template = "qwen3.8"
    test_empty = ToolsOverride.test_an_empty_list_is_the_prompt_without_tools_and_the_call_still_parses
    test_left_out = ToolsOverride.test_a_tool_left_out_of_the_prompt_is_parsed_with_its_own_schema


if __name__ == "__main__":
    unittest.main()
