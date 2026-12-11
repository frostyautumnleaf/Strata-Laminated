"""serve/test_parser_think_in_call.py - a model working on code that deals with the `<think>` tags writes them inside its tool calls: a file about
the tags, a grep or a sed for them.  When the call is made inside the reasoning (the model has not closed its thinking yet), a `</think>` in a
parameter's value used to end the thinking in the middle of the call: the whole call fell back to reasoning text and nothing ran, which showed as
tool calls that "break" the chat.  The tag in a value is the value's text now; the old rules stay: a `<tool_call>` that was only prose before a real
`</think>`, a call the model began and dropped before it answered, and a new call after the tag.

    python -m pytest serve/test_parser_think_in_call.py -q
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import OutputParser  # noqa: E402

SCHEMAS = [
    {"name": "Bash", "parameters": {"properties": {"command": {"type": "string"}, "description": {"type": "string"}}}},
    {"name": "Write", "parameters": {"properties": {"file_path": {"type": "string"}, "content": {"type": "string"}}}},
]
CHUNKS = (1, 6, 10_000)


def bash(cmd, desc=None):
    s = "<tool_call>\n<function=Bash>\n<parameter=command>\n" + cmd + "\n</parameter>\n"
    if desc:
        s += "<parameter=description>\n" + desc + "\n</parameter>\n"
    return s + "</function>\n</tool_call>"


def write(body):
    return ("<tool_call>\n<function=Write>\n<parameter=file_path>\n/t/a.md\n</parameter>\n<parameter=content>\n" + body
            + "\n</parameter>\n</function>\n</tool_call>")


def run(text, thinking, chunk):
    p = OutputParser(thinking=thinking, tools=SCHEMAS, recover=True)
    events = []
    for i in range(0, len(text), chunk):
        events += p.feed(text[i:i + chunk])
    events += p.finish("stop")
    reasoning = "".join(e.text for e in events if e.kind == "reasoning")
    content = "".join(e.text for e in events if e.kind == "content")
    calls = [(e.call.name, dict(e.call.arguments)) for e in events if e.kind == "tool_call"]
    return reasoning, content, calls


class ThinkTagInsideACall(unittest.TestCase):
    def each(self, text, thinking, check):
        for chunk in CHUNKS:
            with self.subTest(chunk=chunk):
                check(*run(text, thinking, chunk))

    def test_a_think_closer_in_a_value_of_a_call_made_in_the_reasoning_is_the_values_text(self):
        body = "Reasoning is wrapped in <think> and </think>, e.g.\n<think>\nplan\n</think>\nanswer"
        self.each("Plan the file.\n" + write(body), True,
                  lambda r, c, calls: self.assertEqual((calls, c), ([("Write", {"file_path": "/t/a.md", "content": body})], "")))

    def test_in_a_second_parameter(self):
        self.each("Plan.\n" + bash("ls", "ends with </think> tag"), True,
                  lambda r, c, calls: self.assertEqual(calls, [("Bash", {"command": "ls", "description": "ends with </think> tag"})]))

    def test_at_the_start_of_a_line_of_a_value(self):
        cmd = "printf 'a\n</think>\nb'"
        self.each("Plan.\n" + bash(cmd), True, lambda r, c, calls: self.assertEqual(calls, [("Bash", {"command": cmd})]))

    def test_more_than_one_closer_in_one_value(self):
        cmd = "sed -i 's#<think>#<t>#; s#</think>#</t>#' f.py\n# </think> and again </think>"
        self.each("Look.\n" + bash(cmd), True, lambda r, c, calls: self.assertEqual(calls, [("Bash", {"command": cmd})]))

    def test_the_call_is_not_left_in_the_reasoning_text(self):
        self.each("Plan.\n" + bash("grep '</think>' src"), True,
                  lambda r, c, calls: self.assertNotIn("<tool_call>", r))

    def test_the_tags_in_the_answer_and_in_the_prose_never_hid_a_call(self):
        for text, thinking in (("The <think> tag opens it.\n</think>\n" + bash("ls"), True),
                               ("Stop at </think> when seen.\n</think>\n" + bash("ls"), True),
                               ("How <think> blocks parse.\n" + bash("ls"), False),
                               ("The </think> handling is apart.\n" + bash("ls"), False),
                               ("Look.\n" + bash("grep '</think>' src"), False)):
            for chunk in CHUNKS:
                with self.subTest(text=text[:30], chunk=chunk):
                    self.assertEqual([c[0] for c in run(text, thinking, chunk)[2]], ["Bash"])


class TheOldRulesStay(unittest.TestCase):
    def test_a_tool_call_tag_in_the_prose_then_the_real_end_of_the_thinking_then_the_real_call(self):
        for chunk in CHUNKS:
            with self.subTest(chunk=chunk):
                r, c, calls = run("I should emit a <tool_call> block to run it.\n</think>\n" + bash("ls"), True, chunk)
                self.assertEqual(calls, [("Bash", {"command": "ls"})])

    def test_a_call_begun_and_dropped_before_the_answer_ends_the_thinking_at_the_tag(self):
        for chunk in CHUNKS:
            with self.subTest(chunk=chunk):
                r, c, calls = run("<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</think>\nThe answer is 4.", True, chunk)
                self.assertEqual((calls, c), ([], "The answer is 4."))

    def test_a_call_begun_and_dropped_then_a_new_call_after_the_tag(self):
        for chunk in CHUNKS:
            with self.subTest(chunk=chunk):
                r, c, calls = run("<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</think>\n" + bash("pwd"), True, chunk)
                self.assertEqual(calls, [("Bash", {"command": "pwd"})])

    def test_a_call_in_the_reasoning_then_the_end_of_the_thinking_and_the_answer(self):
        for chunk in CHUNKS:
            with self.subTest(chunk=chunk):
                r, c, calls = run("Plan.\n" + bash("ls") + "\n</think>\nDone.", True, chunk)
                self.assertEqual((calls, c), ([("Bash", {"command": "ls"})], "Done."))


if __name__ == "__main__":
    unittest.main()
