"""Opt-in run-config key "reasoning_budget_message": the text written into the thinking when reasoning_budget_tokens is spent,
in place of REASONING_WRAP_UP's.  Without the key nothing changes."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import REASONING_WRAP_UP  # noqa: E402
from serve.test_thinking_hold import HoldCase, WindowEngine  # noqa: E402

MSG = "Thinking time is up. I must stop thinking now and act: call a tool (call wait to do nothing)."
CUSTOM = f"\n\n{MSG}\n</think>\n\n"


class BudgetMessage(HoldCase):
    def reply_with(self, message, budget=20):
        self.start()
        self.svc.reasoning_budget_message = message
        self.engine.wrap = self.tok.encode(message and CUSTOM or REASONING_WRAP_UP, parse_special=True)
        return self.chat(reasoning_budget_tokens=budget), self.engine.passes

    def test_default_is_unchanged(self):
        got, passes = self.reply_with(None)
        self.assertEqual(got, self.expected(20))
        self.assertEqual(len(passes), 2)

    def test_the_message_closes_the_thinking(self):
        got, passes = self.reply_with(MSG)
        self.assertEqual(got, (WindowEngine.THOUGHT[:20] + CUSTOM.split("</think>")[0], WindowEngine.ANSWER))
        self.assertIn(MSG, got[0])
        self.assertNotIn("time to give my answer", got[0])
        self.assertEqual(len(passes), 2)
        # the hold still lets the second pass continue from the live session
        self.assertEqual(passes[1]["reused"], passes[0]["prompt"] + 20 - 1)


if __name__ == "__main__":
    unittest.main()
