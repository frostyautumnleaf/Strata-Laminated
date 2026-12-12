"""A call the model writes inside its thinking is streamed while it is written (tool_start, tool_args), not held until the turn ends:
a client used to see the reasoning stop and then the whole call at once."""
import json
import unittest

from serve.frontend import OutputParser

TOOLS = [{"name": "run_terminal", "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "n": {"type": "integer"}}}}]
CALL = ("<tool_call>\n<function=run_terminal>\n<parameter=command>\nls -la ./app && echo done\n</parameter>\n"
        "<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>")


def run(text, step, stream_tools=True):
    p = OutputParser(thinking=True, tools=TOOLS, stream_tools=stream_tools)
    events = []
    for i in range(0, len(text), step):
        events += p.feed(text[i:i + step])
    events += p.finish()
    return events


def args_of(events):
    return "".join(e.text for e in events if e.kind == "tool_args")


class ReasoningCallStream(unittest.TestCase):
    def test_the_call_streams_before_the_thinking_ends(self):
        text = "I will list the files.\n\n" + CALL + "\n</think>"
        events = run(text, 8)
        kinds = [e.kind for e in events]
        self.assertIn("tool_start", kinds)
        self.assertLess(kinds.index("tool_start"), kinds.index("tool_call"))
        self.assertGreater(kinds.count("tool_args"), 3)          # it grew in pieces, not at once
        final = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(final), 1)
        self.assertEqual(json.loads(args_of(events)), final[0].call.arguments)
        start = [e for e in events if e.kind == "tool_start"][0]
        self.assertEqual(start.call.id, final[0].call.id)         # the final call closes the streamed one
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "I will list the files.\n\n")

    def test_every_chunk_size_gives_the_same_call(self):
        text = "Plan.\n\n" + CALL + "\n</think>"
        want = json.loads(args_of(run(text, 1)))
        self.assertEqual(want, {"command": "ls -la ./app && echo done", "n": 3})
        for step in range(2, 40):
            events = run(text, step)
            self.assertEqual(json.loads(args_of(events)), want, step)
            self.assertEqual(len([e for e in events if e.kind == "tool_call"]), 1, step)

    def test_a_call_at_the_end_of_the_output_streams_too(self):
        events = run("Plan.\n\n" + CALL, 5)
        self.assertEqual(len([e for e in events if e.kind == "tool_start"]), 1)
        self.assertEqual(len([e for e in events if e.kind == "tool_call"]), 1)

    def test_a_quoted_call_goes_back_to_the_reasoning_and_runs_nothing(self):
        # More thinking after the call: it was a quote, not an act. It was announced while it was written and never finishes.
        events = run("Draft:\n\n" + CALL + "\n\nHmm, but wait, I should check first.\n</think>", 7)
        self.assertEqual([e for e in events if e.kind == "tool_call"], [])
        text = "".join(e.text for e in events if e.kind == "reasoning")
        self.assertIn("<tool_call>", text)
        self.assertIn("check first", text)

    def test_without_stream_tools_nothing_changes(self):
        events = run("Plan.\n\n" + CALL + "\n</think>", 8, stream_tools=False)
        self.assertEqual([e.kind for e in events if e.kind != "reasoning"], ["tool_call"])


if __name__ == "__main__":
    unittest.main()
