"""A system message later in a Chat Completions conversation: it keeps its role when the loaded template writes it as a
system turn where it is (ChatTemplate.keeps_late_system), and becomes a user message otherwise.  /v1/messages and
/v1/responses always make it a user message.  Templates and strings only: no engine, no model.

    python -m pytest serve/test_late_system.py
"""
from pathlib import Path
import tempfile
import unittest

from serve import responses
from serve.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages
from serve.server import ByteTokenizer, MockEngine, Service

SERVE = Path(__file__).resolve().parent
DATA = SERVE.parent / "tests" / "data"
GEN = "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"


def turn(role, content="m.content"):
    return "{{ '<|im_start|>' + " + role + " + '\\n' + " + content + " + '<|im_end|>\\n' }}"


def loop(body):
    return "{% for m in messages %}" + body + "{% endfor %}" + GEN


KEEPS = {
    "chatml": loop(turn("m.role")),
    # writes its own text inside the leading system turn, and later system messages as plain system turns
    "preamble": loop("{% if loop.first and m.role == 'system' %}" + turn("m.role", "'Think.\\n\\n' + m.content") +
                     "{% else %}" + turn("m.role") + "{% endif %}"),
}

FAILS = {
    "raises": loop("{% if m.role == 'system' and not loop.first %}{{ raise_exception('System message must be at the beginning.') }}"
                   "{% endif %}" + turn("m.role")),
    "drops": loop("{% if m.role != 'system' or loop.first %}" + turn("m.role") + "{% endif %}"),
    "moves to the top": "{% for m in messages if m.role == 'system' %}" + turn("m.role") + "{% endfor %}" +
                        loop("{% if m.role != 'system' %}" + turn("m.role") + "{% endif %}"),
    "merges into the first": "{% set later = messages[1:] | selectattr('role', 'equalto', 'system') | map(attribute='content') | join('\\n') %}" +
                             loop("{% if loop.first %}" + turn("m.role", "m.content + later") +
                                  "{% elif m.role != 'system' %}" + turn("m.role") + "{% endif %}"),
    "repeats it at the top": "{% for m in messages[1:] if m.role == 'system' %}" + turn("m.role") + "{% endfor %}" + loop(turn("m.role")),
    "writes a user turn": loop(turn("('user' if m.role == 'system' and not loop.first else m.role)")),
    "writes another role": loop(turn("('note' if m.role == 'system' and not loop.first else m.role)")),
    "appends it to the reply": loop("{% if m.role == 'system' and not loop.first %}{{ m.content + '\\n' }}{% else %}" +
                                    turn("m.role") + "{% endif %}"),
    "changes the start": "{% if messages[1:] | selectattr('role', 'equalto', 'system') | list %}{{ 'NOTES FOLLOW\\n' }}{% endif %}" +
                         loop(turn("m.role")),
}

FILES = {
    "qwen4": (DATA / "qwen4" / "chat_template.jinja", True),
    "hy4": (DATA / "hy4" / "chat_template.jinja", True),
    "hy4 flash": (SERVE / "fixtures" / "hy4_flash" / "chat_template.jinja", True),
    "inkling": (DATA / "inkling" / "chat_template.jinja", True),
    "ling32": (DATA / "ling32" / "chat_template.jinja", True),
    "qwen3.8": (SERVE / "chat_template.jinja", True),     # refuses it by itself: the refusal is replaced (below)
}


def template(source):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "t.jinja"
        path.write_text(source, encoding="utf-8")
        return ChatTemplate(path)


def conversation(role="system"):
    return [{"role": "system", "content": "be brief"}, {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"}, {"role": role, "content": "format note"},
            {"role": "user", "content": "three"}]


def roles(messages):
    return [m["role"] for m in messages]


def chat(t, messages):
    return openai_to_messages({"messages": messages}, t.keeps_late_system)[0]


class Probe(unittest.TestCase):
    def test_a_template_that_takes_a_later_system_message_keeps_the_role(self):
        for name, source in KEEPS.items():
            with self.subTest(name):
                t = template(source)
                self.assertTrue(t.keeps_late_system)
                for role in ("system", "developer"):
                    self.assertEqual(roles(chat(t, conversation(role))), ["system", "user", "assistant", "system", "user"])
                self.assertIn("<|im_start|>system\nformat note<|im_end|>\n", t.render(chat(t, conversation())))

    def test_any_other_template_gets_a_user_message(self):
        for name, source in FAILS.items():
            with self.subTest(name):
                t = template(source)
                self.assertFalse(t.keeps_late_system)
                for role in ("system", "developer"):
                    self.assertEqual(roles(chat(t, conversation(role))), ["system", "user", "assistant", "user", "user"])

    def test_the_shipped_templates(self):
        for name, (path, keeps) in FILES.items():
            with self.subTest(name):
                self.assertIs(ChatTemplate(path).keeps_late_system, keeps)


class Prompt(unittest.TestCase):
    def test_appending_a_later_system_message_leaves_the_earlier_tokens_unchanged(self):
        tok = ByteTokenizer()
        for name, (path, keeps) in FILES.items():
            if not keeps:
                continue
            with self.subTest(name):
                t = ChatTemplate(path)
                history = conversation()[:3]
                before = t.render(chat(t, history), add_generation_prompt=False)
                after = t.render(chat(t, history + [{"role": "system", "content": "format note"}]))
                ids = tok.encode(before, parse_special=True)
                self.assertEqual(tok.encode(after, parse_special=True)[:len(ids)], ids)


def original(t):
    """The template as its file has it, the refusal included."""
    return t.template.environment.from_string(t.source)


class Refused(unittest.TestCase):
    """Qwen3.5 and Qwen3.8 raise on a later system message: the turn is written where the message is instead."""

    TOOLS = [{"name": "ls", "description": "list", "parameters": {"type": "object", "properties": {}}}]
    HISTORY = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "one"},
               {"role": "assistant", "content": "", "reasoning_content": "hm",
                "tool_calls": [{"function": {"name": "ls", "arguments": {}}}]},
               {"role": "tool", "content": "a.txt"}, {"role": "tool", "content": "b.txt"},
               {"role": "assistant", "content": "two"}, {"role": "user", "content": "three"}]
    NOTE = "<|im_start|>system\nformat note<|im_end|>\n"

    def both(self):
        # the shipped Qwen3.8 template, and Qwen3.5's spelling of the refusal
        qwen35 = ("{% for message in messages %}{% set content = message.content|trim %}"
                  "{% if message.role == 'system' %}{% if not loop.first %}"
                  "{{- raise_exception('System message must be at the beginning.') }}{% else %}"
                  "{{- '<|im_start|>system\\n' + content + '<|im_end|>\\n' }}{% endif %}{% else %}"
                  "{{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>\\n' }}{% endif %}{% endfor %}" + GEN)
        return {"qwen3.8": ChatTemplate(SERVE / "chat_template.jinja"), "qwen3.5": template(qwen35)}

    def test_nothing_else_renders_differently(self):
        for name, t in self.both().items():
            for tools in (None, self.TOOLS):
                for end in range(2, len(self.HISTORY) + 1):
                    with self.subTest(name=name, tools=bool(tools), end=end):
                        kw = {"messages": self.HISTORY[:end], "tools": tools, "add_generation_prompt": True}
                        self.assertEqual(t.template.render(**kw), original(t).render(**kw))

    def test_the_turn_is_written_where_the_message_is(self):
        for name, t in self.both().items():
            self.assertTrue(t.keeps_late_system, name)
            for at in range(2, len(self.HISTORY) + 1):
                with self.subTest(name=name, at=at):
                    messages = self.HISTORY[:at] + [{"role": "system", "content": " format note\n"}] + self.HISTORY[at:]
                    got, without = t.render(messages, tools=self.TOOLS), t.render(self.HISTORY, tools=self.TOOLS)
                    self.assertEqual(got.count(self.NOTE), 1)
                    self.assertTrue(got.split(self.NOTE)[0].endswith("<|im_end|>\n"))
                    # two tool results with the note between them are two user turns; elsewhere only the note is new
                    if not (0 < at < len(self.HISTORY) and self.HISTORY[at - 1]["role"] == self.HISTORY[at]["role"] == "tool"):
                        self.assertEqual(got.replace(self.NOTE, ""), without)

class Skipped(unittest.TestCase):
    """Qwen3.6's template leaves a later system message out without a word: the turn is written where the message is."""

    # the parts of its shape that matter: leading system messages written above the loop, none inside it
    SOURCE = ("{%- macro render_content(content, count, is_system_content=false) %}{{- content }}{%- endmacro %}"
              "{%- set num_sys = 0 %}{%- if messages[0].role == 'system' %}{%- set num_sys = 1 %}"
              "{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}{%- endif %}"
              "{%- for message in messages %}"
              '{%- if loop.index0 >= num_sys and message.role != "system" and message.role != "developer" %}'
              "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
              "{%- endif %}{%- endfor %}" + GEN)

    def test_the_turn_is_written_and_nothing_else_changes(self):
        t = template(self.SOURCE)
        self.assertTrue(t.keeps_late_system)
        history = [m for m in conversation() if m["content"] != "format note"]
        plain = t.render(history)
        self.assertEqual(plain, original(t).render(messages=history, tools=None, add_generation_prompt=True))
        for at in range(1, len(history) + 1):
            with self.subTest(at=at):
                got = t.render(history[:at] + [{"role": "system", "content": " format note\n"}] + history[at:])
                note = "<|im_start|>system\nformat note<|im_end|>\n"
                self.assertEqual((got.count(note), got.replace(note, "")), (1, plain))

class Routes(unittest.TestCase):
    def test_messages_and_responses_still_make_it_a_user_message(self):
        expected = ["system", "user", "assistant", "user", "user"]
        history = conversation()[1:]
        self.assertEqual(roles(anthropic_to_messages({"system": "be brief", "messages": history})[0]), expected)
        request = {"instructions": "be brief", "input": history}
        self.assertEqual(roles(responses.input_messages(request)), expected)

    def test_chat_completions_asks_the_loaded_template(self):
        for source, expected in ((KEEPS["chatml"], "<|im_start|>system\nformat note"),
                                 (FAILS["raises"], "<|im_start|>user\nformat note")):
            tok = ByteTokenizer()
            t = template(source)
            service = Service(MockEngine(tok, "ok"), tok, t)
            ids, _, _ = service.prepare(chat(t, conversation()), None, {}, 8)
            self.assertIn(expected, tok.decode(ids))


if __name__ == "__main__":
    unittest.main()
