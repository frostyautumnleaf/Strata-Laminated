"""strata launch --chat-template-file / --chat-template (llama.cpp's options of the same names): the template the person names reaches the run config
(chat_template_file, chat_template), where serve/server.py custom_chat_template reads it; the preset keeps it, the repeated command line says it, and
without it the run config is as it was (the model's own template)."""

from __future__ import annotations

import argparse
import os
import unittest

from strata_cli.launch import cmd
from strata_cli.launch import settings as S
from strata_cli.launch.runner import derive_config
from tests.terminal.launch_support import HW_12, Home, catalog


def parse(*argv):
    ap = argparse.ArgumentParser()
    cmd.add_parsers(ap.add_subparsers(dest="command"))
    return ap.parse_args(["launch", *argv])


class ChatTemplate(unittest.TestCase):
    def settings(self, *argv):
        with Home():
            return cmd.settings_from_args(parse("--model", "IQ3_XXS", *argv), catalog=catalog(HW_12))[0]

    def test_a_file_is_written_into_the_run_config_as_an_absolute_path(self):
        s = self.settings("--chat-template-file", "rel/mine.jinja")
        self.assertEqual(s.chat_template_file, os.path.abspath("rel/mine.jinja"))
        cfg = derive_config({"args": []}, s, bool_flags=frozenset())
        self.assertEqual(cfg["chat_template_file"], os.path.abspath("rel/mine.jinja"))
        self.assertNotIn("chat_template", cfg)

    def test_the_text_is_written_into_the_run_config(self):
        s = self.settings("--chat-template", "{{ messages }}")
        cfg = derive_config({"args": []}, s, bool_flags=frozenset())
        self.assertEqual(cfg["chat_template"], "{{ messages }}")
        self.assertNotIn("chat_template_file", cfg)

    def test_the_preset_keeps_it_and_the_command_line_says_it(self):
        s = self.settings("--chat-template-file", "/t/mine.jinja", "--chat-template", "it's {{ x }}")
        again = S.LaunchSettings.from_dict(s.to_dict())
        self.assertEqual((again.chat_template_file, again.chat_template), ("/t/mine.jinja", "it's {{ x }}"))
        text = S.flags_text(again)
        self.assertIn('--chat-template-file "/t/mine.jinja"', text)
        self.assertIn("--chat-template ", text)

    def test_without_it_the_run_config_has_neither_key(self):
        s = self.settings()
        self.assertIsNone(s.chat_template_file)
        self.assertIsNone(s.chat_template)
        cfg = derive_config({"args": []}, s, bool_flags=frozenset())
        self.assertNotIn("chat_template_file", cfg)
        self.assertNotIn("chat_template", cfg)


if __name__ == "__main__":
    unittest.main()
