"""The speed fields a client written for llama.cpp reads while it streams: `timings_per_token`, the first
`prompt_progress` chunk of `return_progress`, and the log's print_timing lines."""

import threading
import time
import unittest
from types import SimpleNamespace

from serve.server import Event, live_timings, openai_chunks
from serve.server_parts.core import timings_lines


def service(**status):
    engine = SimpleNamespace(batch=0, progress=(600, 1000), progress_ms=500.0, reused=100, gen=1)
    svc = SimpleNamespace(engine=engine, status={"busy": True, "prompt_tokens": 1000, **status},
                          status_lock=threading.Lock(), model_for=lambda req: "m")
    return svc


class LiveTimings(unittest.TestCase):
    def test_while_the_prompt_is_read_it_counts_what_was_read(self):
        t = live_timings(service(started=time.time() - 1, first_token=None, generated=0))
        self.assertEqual((t["cache_n"], t["prompt_n"], t["predicted_n"]), (100, 500, 0))
        self.assertEqual(t["prompt_per_second"], 1000.0)          # 500 tokens in the engine's 500 ms
        self.assertIsNone(t["predicted_per_second"])

    def test_while_it_writes_it_has_both_speeds(self):
        now = time.time()
        svc = service(started=now - 3, first_token=now - 2, generated=100)
        svc.engine.progress = (1000, 1000)
        t = live_timings(svc)
        self.assertEqual((t["prompt_n"], t["prompt_per_second"]), (900, 1800.0))
        self.assertAlmostEqual(t["predicted_per_second"], 50.0, delta=1.0)

    def test_nothing_with_batch_slots_or_when_idle(self):
        svc = service(started=time.time(), first_token=None)
        svc.engine.batch = 2
        self.assertIsNone(live_timings(svc))
        svc.engine.batch, svc.status["busy"] = 0, False
        self.assertIsNone(live_timings(svc))

    def stream(self, req):
        now = time.time()
        svc = service(started=now - 2, first_token=now - 1, generated=20)
        run = [("event", Event("content", "hi")),
               ("done", {"finish": "stop", "completion_tokens": 1, "reused": 0, "timings": {"prompt_n": 1000}})]
        return [c for c in openai_chunks(svc, req, list(range(1000)), False, None, 8, threading.Event(), run=iter(run)) if c]

    def test_a_client_that_asks_gets_progress_first_and_timings_on_the_text(self):
        chunks = self.stream({"stream": True, "return_progress": True, "timings_per_token": True})
        progress = [c for c in chunks if "prompt_progress" in c]
        self.assertEqual(progress[0]["prompt_progress"], {"total": 1000, "cache": 0, "processed": 0, "time_ms": 0})
        text = next(c for c in chunks if c["choices"][0]["delta"].get("content") == "hi")
        self.assertEqual(text["timings"]["predicted_n"], 20)
        self.assertEqual(chunks[-1]["timings"], {"prompt_n": 1000})

    def test_a_client_that_does_not_ask_gets_neither(self):
        chunks = self.stream({"stream": True})
        self.assertFalse(any("prompt_progress" in c for c in chunks))
        self.assertEqual([c for c in chunks if "timings" in c], [chunks[-1]])


class LogLines(unittest.TestCase):
    def test_the_lines_are_llama_cpps(self):
        lines = timings_lines({"cache_n": 100, "prompt_n": 900, "prompt_ms": 500.0, "prompt_per_token_ms": 0.556,
                               "prompt_per_second": 1800.0, "predicted_n": 100, "predicted_ms": None,
                               "predicted_per_token_ms": None, "predicted_per_second": None, "draft_n": 10,
                               "draft_n_accepted": 8})
        self.assertIn("1800.00 tokens per second), 100 tokens reused", lines[0])
        self.assertTrue(lines[1].lstrip().startswith("eval time ="))
        self.assertEqual(lines[-1], "draft acceptance = 0.80000 (8 accepted / 10 generated)")


if __name__ == "__main__":
    unittest.main()
