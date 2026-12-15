"""A big model file is checked by its size only (no SHA-256 of every byte) unless `--verify-files` / STRATA_VERIFY_FILES asks for it; small files are always hashed.  Synthetic: tiny files, the
size threshold lowered.

    python -m pytest tools/test_setup_verify_files.py
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402

DATA = b"model bytes " * 10
GOOD = hashlib.sha256(DATA).hexdigest()
WRONG = "ab" * 32


class VerifyFiles(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.f = Path(self.td.name) / "m.gguf"
        self.f.write_bytes(DATA)
        env = {k: v for k, v in os.environ.items() if k != "STRATA_VERIFY_FILES"}
        for p in (mock.patch.dict(os.environ, env, clear=True), mock.patch.object(setup, "HASH_SKIP_FROM", len(DATA)),
                  mock.patch.object(setup, "say"), mock.patch.object(setup, "_hash_file", wraps=setup._hash_file)):
            p.start()
            self.addCleanup(p.stop)

    def test_a_big_file_of_the_right_size_is_not_hashed_by_default(self):
        with mock.patch.object(setup, "_hash_file") as h:
            setup.verify_sha256(self.f, len(DATA), WRONG)              # a hash that would fail if it were computed
        h.assert_not_called()
        self.assertTrue(setup.done(self.f))                             # marked finished: later steps treat it as ready
        self.assertNotIn("sha256", setup.mark_text(self.f))             # ... but not as hashed

    def test_the_size_is_still_checked(self):
        with self.assertRaises(SystemExit):
            setup.verify_sha256(self.f, len(DATA) + 1, GOOD)

    def test_verify_files_hashes_it_and_refuses_a_wrong_one(self):
        with mock.patch.dict(os.environ, {"STRATA_VERIFY_FILES": "1"}):
            self.assertTrue(setup.verify_whole_files())
            with self.assertRaises(SystemExit):
                setup.verify_sha256(self.f, len(DATA), WRONG, own=True)
            setup.verify_sha256(self.f, len(DATA), GOOD, own=True)
        self.assertIn(f"sha256 {GOOD}", setup.mark_text(self.f))

    def test_an_unhashed_mark_does_not_stop_a_later_verified_run(self):
        setup.verify_sha256(self.f, len(DATA), GOOD)                    # default: size mark only
        with mock.patch.dict(os.environ, {"STRATA_VERIFY_FILES": "1"}):
            setup.verify_sha256(self.f, len(DATA), GOOD)
        self.assertIn(f"sha256 {GOOD}", setup.mark_text(self.f))

    def test_a_small_file_is_always_hashed(self):
        with mock.patch.object(setup, "HASH_SKIP_FROM", len(DATA) + 1), self.assertRaises(SystemExit):
            setup.verify_sha256(self.f, len(DATA), WRONG, own=True)

    def test_the_switch_reads_off_words_as_off(self):
        for v in ("", "0", "off", "False", "no"):
            with mock.patch.dict(os.environ, {"STRATA_VERIFY_FILES": v}):
                self.assertFalse(setup.verify_whole_files(), v)


if __name__ == "__main__":
    unittest.main()
