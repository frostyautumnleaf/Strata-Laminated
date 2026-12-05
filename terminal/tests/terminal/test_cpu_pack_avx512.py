"""The Q2_0 pack (no native_experts.txt) runs on AVX-512 and on AVX2 CPUs: the Terminal warns only on a CPU with neither
(strata doctor before the start), and the launcher explains an engine's refusal."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_cli.launch import runner as R
from strata_control import doctor

ZEN4 = {"fpu", "avx", "avx2", "fma", "bmi2"} | doctor.AVX512_FULL
BROADWELL = {"fpu", "avx", "avx2", "fma", "f16c"}   # Xeon E5 v4: AVX2, no AVX-512
SANDY = {"fpu", "avx", "f16c"}


class CpuPackIssue(unittest.TestCase):
    def pack(self, d, *names):
        p = Path(d) / "pack"
        p.mkdir()
        for n in names:
            (p / n).write_text("x", encoding="utf-8")
        return p

    def cfg(self, p):
        return {"args": ["--serve", "--pack", str(p), "--native", "x.gguf"], "cwd": str(p.parent)}

    def test_the_q2_pack_on_a_cpu_without_avx2_is_named_with_the_next_step(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(doctor, "_cpu_flags", return_value=SANDY):
            p = self.pack(d, "index.txt", "experts.bin", "dense.bin")
            issue = doctor._cpu_pack_issue(self.cfg(p), Path(d) / "run.json")
            self.assertEqual(issue["code"], "CPU_PACK_NEEDS_AVX2")
            self.assertIn("no native_experts.txt", issue["message"])
            self.assertIn("strata setup", issue["message"])
            # a half-built pack (what stopped an Arc A750 on a Ryzen 5 5600X) reads the same way
            q = Path(d) / "half"
            q.mkdir()
            (q / "index.txt").write_text("x", encoding="utf-8")
            self.assertEqual(doctor._cpu_pack_issue(self.cfg(q), Path(d) / "run.json")["code"], "CPU_PACK_NEEDS_AVX2")

    def test_nothing_is_said_when_the_cpu_has_avx512_the_pack_is_native_or_it_is_another_engine_pack(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.pack(d, "index.txt", "experts.bin")
            with mock.patch.object(doctor, "_cpu_flags", return_value=ZEN4):
                self.assertIsNone(doctor._cpu_pack_issue(self.cfg(p), Path(d) / "run.json"))
            with mock.patch.object(doctor, "_cpu_flags", return_value=BROADWELL):
                self.assertIsNone(doctor._cpu_pack_issue(self.cfg(p), Path(d) / "run.json"))
            with mock.patch.object(doctor, "_cpu_flags", return_value=SANDY):
                (p / "native_experts.txt").write_text("x", encoding="utf-8")
                self.assertIsNone(doctor._cpu_pack_issue(self.cfg(p), Path(d) / "run.json"))
                (p / "native_experts.txt").unlink()
                (p / "ds4.txt").write_text("x", encoding="utf-8")      # a DeepSeek pack: another engine, another kernel
                self.assertIsNone(doctor._cpu_pack_issue(self.cfg(p), Path(d) / "run.json"))
                (p / "ds4.txt").unlink()
                self.assertIsNone(doctor._cpu_pack_issue({"args": ["--serve"]}, Path(d) / "run.json"))
            with mock.patch.object(doctor, "_cpu_flags", return_value=None):      # flags unreadable: no guess
                self.assertIsNone(doctor._cpu_pack_issue(self.cfg(p), Path(d) / "run.json"))

    def test_cpu_flags_reads_the_flags_line(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "cpuinfo"
            f.write_text("processor\t: 0\nflags\t\t: fpu avx2 avx512f\nbogomips\t: 1\n", encoding="utf-8")
            with mock.patch.object(doctor.sys, "platform", "linux"):
                self.assertEqual(doctor._cpu_flags(str(f)), {"fpu", "avx2", "avx512f"})
                self.assertIsNone(doctor._cpu_flags(str(Path(d) / "missing")))


class EngineStopIsExplained(unittest.TestCase):
    def test_the_engine_refusal_gets_a_plain_next_step(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("strata: this CPU cannot run the expert kernel: missing AVX512F AVX512BW.\n"
                           "        The pack in --pack is the AVX-512 Q2_0 pack\n", encoding="utf-8")
            cfg = Path(d) / "run.json"
            cfg.write_text(json.dumps({"log": str(log)}), encoding="utf-8")
            text, nxt = R.explain_engine_exit({"state": "failed", "error": "server_exited", "engine_exit_code": 1}, cfg)
            self.assertIn("cannot run the expert kernel", text)
            self.assertIn("strata setup", nxt)
            self.assertIn("AVX2", nxt)


if __name__ == "__main__":
    unittest.main()
