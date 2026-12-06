"""Video input (serve/video.py): a clip in a request becomes the pictures of a few of its frames, each with its second written
before it, and goes through the picture reader like any other picture.

    python -m serve.test_video

The sampling tests make their own clip with ffmpeg and are skipped where there is none.
"""
import base64
import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from serve import video
from serve.frontend import ChatTemplate, images_of, openai_to_messages
from serve.server import ByteTokenizer, Service
from serve.test_vram import VramEngine

ROOT = Path(__file__).resolve().parents[1]
HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

try:
    from PIL import Image
except ImportError:
    Image = None


def make_clip(seconds=4, size="640x360", rate=25) -> bytes:
    """A test pattern with a running clock: every second of it looks different."""
    with tempfile.TemporaryDirectory() as work:
        out = Path(work, "clip.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size={size}:rate={rate}",
                        "-pix_fmt", "yuv420p", str(out)], check=True)
        return out.read_bytes()


def data_url(clip: bytes, kind="video/mp4") -> str:
    return f"data:{kind};base64," + base64.b64encode(clip).decode()


class Request(unittest.TestCase):
    """What a request's video part becomes before any frame is taken."""

    def test_a_video_part_in_any_of_the_spellings_becomes_one_item_with_its_source(self):
        for part in ({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
                     {"type": "video_url", "video_url": "data:video/mp4;base64,AAAA"},
                     {"type": "input_video", "input_video": {"data": "data:video/mp4;base64,AAAA"}},
                     {"type": "input_video", "video_url": "data:video/mp4;base64,AAAA"},
                     {"type": "video", "video": "data:video/mp4;base64,AAAA"}):
            messages, _tools, _kw = openai_to_messages(
                {"messages": [{"role": "user", "content": [{"type": "text", "text": "what is it"}, part]}]})
            items = messages[0]["content"]
            self.assertEqual([i["type"] for i in items], ["text", "video"], part)
            self.assertEqual(items[1]["source"], "data:video/mp4;base64,AAAA")

    def test_a_part_names_its_own_options_beside_the_source_or_inside_it(self):
        beside = {"type": "video_url", "video_url": {"url": "x"}, "fps": 1}
        inside = {"type": "video_url", "video_url": {"url": "x", "max_frames": 8}}
        self.assertEqual(video.part_options(beside), {"fps": 1})
        self.assertEqual(video.part_options(inside), {"max_frames": 8})

    def test_the_options_come_from_the_environment_then_the_request_then_the_part(self):
        self.assertEqual(video.options(), {"fps": 2.0, "max_frames": 32, "max_tokens": 8192})
        self.assertEqual(video.options({"fps": 1}, {"max_frames": 8}), {"fps": 1.0, "max_frames": 8, "max_tokens": 8192})
        self.assertEqual(video.options({"fps": 1}, {"fps": 4})["fps"], 4.0)
        for bad in ({"fps": 0}, {"fps": "fast"}, {"max_frames": 1.5}, {"max_frames": 500}, {"max_tokens": 10}, {"fps": True}):
            with self.assertRaises(ValueError, msg=bad):
                video.options(bad)

    def test_the_plan_spreads_frames_over_the_whole_clip_and_never_passes_the_limit(self):
        opts = video.options()
        self.assertEqual(video.plan(6.0, opts)[0], 12)                  # 2 a second
        count, rate, first = video.plan(600.0, opts)                     # a long clip: 32 frames in all
        self.assertEqual(count, 32)
        self.assertAlmostEqual(first, 0.5 / rate)                        # each frame is at the middle of its part
        self.assertEqual(video.plan(0.1, opts)[0], 1)                    # a clip of an instant still gives one
        self.assertEqual(video.plan(None, opts), (32, 2.0, 0.0))         # an unknown length is taken from its start

    def test_a_frame_costs_what_is_left_of_the_budget_and_stays_in_the_readers_range(self):
        opts = video.options()
        self.assertEqual(video.frame_tokens(8, opts), 1024)              # 8192 / 8 is at the top of the range
        self.assertEqual(video.frame_tokens(32, opts), 256)
        self.assertEqual(video.frame_tokens(128, dict(opts, max_tokens=256)), 64)   # never below the floor

    def test_a_missing_ffmpeg_is_said_in_words(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"STRATA_FFMPEG": "", "PATH": ""}):
            with self.assertRaises(ValueError) as why:
                video.tools()
        self.assertIn("ffmpeg", str(why.exception))
        self.assertIn("STRATA_FFMPEG", str(why.exception))


class Loading(unittest.TestCase):
    def test_what_cannot_be_read_is_a_plain_error(self):
        for source, word in (("data:video/mp4;base64", "data: URL"), ("/no/such/file.mp4", "local file path"),
                             ("\\\\host\\share\\a.mp4", "network paths"), ("data:video/mp4;base64,", "empty")):
            with self.assertRaises(ValueError, msg=source) as why:
                video.load(source)
            self.assertIn(word, str(why.exception))
        with self.assertRaises(ValueError) as why:
            video.load("http://example.invalid/a.mp4", offline=True)
        self.assertIn("offline", str(why.exception))

    def test_a_file_on_this_computer_is_read(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            f.write(b"abc")
            f.flush()
            self.assertEqual(video.load(f.name), b"abc")
            self.assertEqual(video.load("file://" + f.name), b"abc")


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg is not installed")
@unittest.skipIf(Image is None, "Pillow is not installed")
class Sampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clip = make_clip(4)

    def size_of(self, jpeg):
        return Image.open(io.BytesIO(jpeg)).size

    def test_frames_are_taken_through_the_whole_clip_with_their_seconds(self):
        frames = video.sample(self.clip, video.options())
        self.assertIn(len(frames), (7, 8))                               # 4 s at 2 a second (the last may fall off the end)
        seconds = [s for s, _ in frames]
        self.assertAlmostEqual(seconds[0], 0.25, delta=0.05)
        self.assertTrue(all(b - a == seconds[1] - seconds[0] or abs((b - a) - (seconds[1] - seconds[0])) < 1e-6
                            for a, b in zip(seconds, seconds[1:])))
        self.assertTrue(all(jpeg[:3] == b"\xff\xd8\xff" for _, jpeg in frames))
        self.assertGreater(len({jpeg for _, jpeg in frames}), len(frames) // 2, "the frames differ: the clock runs")

    def test_a_frame_is_a_multiple_of_32_each_way_and_within_its_share_of_the_budget(self):
        frames = video.sample(self.clip, video.options({"max_tokens": 1024}))   # 8 frames, 128 tokens each
        for _, jpeg in frames:
            w, h = self.size_of(jpeg)
            self.assertEqual((w % 32, h % 32), (0, 0))
            self.assertLessEqual(w * h / video.PIXELS_PER_TOKEN, 128)
        w, h = self.size_of(frames[0][1])
        self.assertAlmostEqual(w / h, 16 / 9, delta=0.35)                  # the shape is kept, to the block

    def test_a_small_clip_is_never_made_larger(self):
        clip = make_clip(2, "96x64")
        for _, jpeg in video.sample(clip, video.options()):
            self.assertEqual(self.size_of(jpeg), (96, 64))

    def test_a_clip_gets_fewer_frames_when_the_limit_says_so(self):
        frames = video.sample(self.clip, video.options({"max_frames": 3}))
        self.assertEqual(len(frames), 3)
        self.assertGreater(frames[-1][0], 2.0, "they are spread over the clip, not taken from its start")

    def test_the_same_clip_and_options_give_the_same_frames_from_the_cache(self):
        a = video.sample(self.clip, video.options({"fps": 1}))
        b = video.sample(self.clip, video.options({"fps": 1}))
        self.assertIs(a, b)

    def test_a_file_that_is_not_a_video_is_a_400_that_says_so(self):
        with self.assertRaises(ValueError) as why:
            video.sample(b"this is not a video at all", video.options())
        self.assertIn("could not be read", str(why.exception))

    def test_the_items_are_a_time_and_a_picture_for_each_frame(self):
        items = video.parts_of(data_url(self.clip), video.options({"fps": 1}))
        self.assertEqual([i["type"] for i in items], ["text", "image"] * (len(items) // 2))
        self.assertRegex(items[0]["text"], r"^<\d+\.\d seconds>$")
        self.assertTrue(items[1]["source"].startswith("data:image/jpeg;base64,"))


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg is not installed")
@unittest.skipIf(Image is None, "Pillow is not installed")
class Served(unittest.TestCase):
    """The whole way in: a request with a video reaches the picture reader as its frames, in order, between their seconds."""

    class Reader:
        """A picture reader stand-in: counts the pictures it is given and turns each into 4 image tokens."""
        elastic = False

        def __init__(self, d):
            self.dir = Path(d)
            self.rows = self.dir / "img.sve"
            self.rows.write_bytes(b"rows")
            self.seen = []

        def batch(self):
            import contextlib
            return contextlib.nullcontext()

        def alive(self):
            return True

        def encode(self, source, keep=()):
            self.seen.append(source)
            return self.rows, 4

        def encode_all(self, sources, cancel=None):
            return [self.encode(s) for s in sources]

        def all_cached(self, sources):
            return True

    def service(self, vision):
        tok = ByteTokenizer()
        engine = VramEngine(tok)
        engine.loaded = True
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vision)
        self.addCleanup(lambda: getattr(getattr(svc, "embeddings", None), "path", None) and svc.embeddings.path.unlink(missing_ok=True))
        return svc

    def test_a_video_reaches_the_reader_as_its_frames(self):
        clip = make_clip(4)
        reader = self.Reader(tempfile.mkdtemp())
        svc = self.service(reader)
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "what happens?"},
            {"type": "video", "source": data_url(clip), "options": {}}]}]
        ids, _thinking, _max_new = svc.prepare(messages, None, {}, 64, req={"strata_video": {"fps": 1}})
        self.assertEqual(len(reader.seen), 4, "4 s at 1 a second")
        self.assertEqual(images_of(messages), reader.seen)
        kinds = [i["type"] for i in messages[0]["content"]]
        self.assertEqual(kinds, ["text"] + ["text", "image"] * 4)
        self.assertTrue(all(i["type"] != "video" for i in messages[0]["content"]))
        # the prompt holds one marker pair for each frame, and an image token run of 4 inside each
        text = svc.tok.decode(ids)
        self.assertEqual(text.count("<|vision_start|>"), 4)
        self.assertIn("<0.5 seconds>", text)

    def test_a_server_with_no_picture_reader_says_so(self):
        svc = self.service(None)
        messages = [{"role": "user", "content": [{"type": "video", "source": "x", "options": {}}]}]
        with self.assertRaises(ValueError) as why:
            svc.prepare(messages, None, {})
        self.assertIn("cannot read videos", str(why.exception))

    def test_the_requests_own_options_must_be_an_object(self):
        svc = self.service(self.Reader(tempfile.mkdtemp()))
        messages = [{"role": "user", "content": [{"type": "video", "source": "x", "options": {}}]}]
        with self.assertRaises(ValueError) as why:
            svc.prepare(messages, None, {}, req={"strata_video": 5})
        self.assertIn("strata_video", str(why.exception))


if __name__ == "__main__":
    unittest.main()
