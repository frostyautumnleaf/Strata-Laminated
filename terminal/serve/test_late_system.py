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
    "qwen3.8": (SERVE / "chat_template.jinja", False),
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
