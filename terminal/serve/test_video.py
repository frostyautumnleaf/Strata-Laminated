"""Video input (serve/video.py): a clip in a request is read as Qwen's video processors and llama.cpp read it - frames in temporal pairs, each pair one
group of the prompt with the second it was taken at before it - or, for a reader that cannot read pairs, as pictures.

    python -m serve.test_video

The sampling tests make their own clip with ffmpeg and are skipped where there is none.
"""
import base64
import contextlib
import hashlib
import io
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server, video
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
            self.assertEqual(video.videos_of(messages), ["data:video/mp4;base64,AAAA"])

    def test_a_part_names_its_own_options_beside_the_source_or_inside_it(self):
        beside = {"type": "video_url", "video_url": {"url": "x"}, "fps": 1}
        inside = {"type": "video_url", "video_url": {"url": "x", "max_frames": 8}}
        self.assertEqual(video.part_options(beside), {"fps": 1})
        self.assertEqual(video.part_options(inside), {"max_frames": 8})

    def test_the_options_come_from_the_environment_then_the_request_then_the_part(self):
        self.assertEqual(video.options(), {"fps": 2.0, "max_frames": 768, "max_tokens": 12288})
        self.assertEqual(video.options({"fps": 1}, {"max_frames": 8}), {"fps": 1.0, "max_frames": 8, "max_tokens": 12288})
        self.assertEqual(video.options({"fps": 1}, {"fps": 4})["fps"], 4.0)
        for bad in ({"fps": 0}, {"fps": "fast"}, {"max_frames": 1.5}, {"max_frames": 5000}, {"max_tokens": 10}, {"fps": True}):
            with self.assertRaises(ValueError, msg=bad):
                video.options(bad)

    def test_a_missing_ffmpeg_is_said_in_words(self):
        import os
        with mock.patch.dict(os.environ, {"STRATA_FFMPEG": "", "PATH": ""}):
            with self.assertRaises(ValueError) as why:
                video.tools()
        self.assertIn("ffmpeg", str(why.exception))
        self.assertIn("STRATA_FFMPEG", str(why.exception))


class Rules(unittest.TestCase):
    """The frame counts and sizes of Qwen's video processor, which llama.cpp's server follows."""

    def test_pairs_take_two_frames_a_second_at_least_four_at_most_the_limit_and_an_even_number(self):
        opts = video.options()
        self.assertEqual(video.plan(6.0, opts, True), (12, 2.0))                   # 2 a second
        self.assertEqual(video.plan(0.5, opts, True)[0], 4)                        # the least
        self.assertEqual(video.plan(1000.0, opts, True)[0], 768)                   # the most
        self.assertEqual(video.plan(5.0, video.options({"fps": 1}), True)[0], 6)   # 5 is odd: a group never holds one frame
        self.assertEqual(video.plan(9.0, video.options({"fps": 1, "max_frames": 5}), True)[0], 4)   # at the limit it gives one back
        count, rate = video.plan(600.0, video.options({"max_frames": 32}), True)
        self.assertEqual(count, 32)
        self.assertAlmostEqual(rate, 32 / 600.0)                                   # equal steps through the whole clip
        self.assertEqual(video.plan(None, opts, True), (768, 2.0))                 # an unknown length is taken from its start

    def test_pictures_take_the_frames_they_are_asked_for_and_one_at_the_least(self):
        opts = video.options()
        self.assertEqual(video.plan(6.0, opts, False)[0], 12)
        self.assertEqual(video.plan(0.1, opts, False)[0], 1)
        self.assertEqual(video.plan(7.0, video.options({"fps": 1}), False)[0], 7)  # no even number needed

    def test_a_pair_frame_is_sized_as_qwens_video_processor_does(self):
        opts = video.options()
        # 12 frames of 1080p are 25.07 M pixels, under the 25,165,824 of a video: only the sides go to a multiple of 32 (as llama.cpp's server read it:
        # 12,307 prompt tokens for such a clip of six seconds)
        self.assertEqual(video.frame_size(12, 1920, 1080, opts, True), (1920, 1088))
        # 14 frames are over it: the frame shrinks until all of them fit
        w, h = video.frame_size(14, 1920, 1080, opts, True)
        self.assertEqual((w, h), (1760, 992))
        self.assertLessEqual(14 * w * h, 25165824)
        # a smaller budget is the same rule with its own number of pixels
        w, h = video.frame_size(12, 1920, 1080, video.options({"max_tokens": 4096}), True)
        self.assertLessEqual(12 * w * h, 4096 * 2048)
        self.assertEqual((w % 32, h % 32), (0, 0))
        # a tiny clip grows to the least
        w, h = video.frame_size(4, 16, 16, opts, True)
        self.assertGreaterEqual(4 * w * h, video.MIN_PIXELS)

    def test_a_picture_frame_gets_its_share_of_the_budget_and_is_never_made_larger(self):
        opts = video.options({"max_tokens": 1024})
        w, h = video.frame_size(8, 640, 360, opts, False)                          # 128 tokens each
        self.assertEqual((w, h), (480, 256))
        self.assertLessEqual(w * h / video.PIXELS_PER_TOKEN, 128)
        self.assertEqual(video.frame_size(2, 96, 64, video.options(), False), (96, 64))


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

    def test_pair_frames_are_taken_through_the_whole_clip_at_the_planned_size(self):
        frames = video.sample(self.clip, video.options(), True)
        self.assertEqual(len(frames), 8)                                            # 4 s, 2 a second
        self.assertEqual(frames.size, (640, 352))
        self.assertTrue(all(self.size_of(jpeg) == (640, 352) for _, jpeg in frames))
        seconds = [s for s, _ in frames]
        self.assertEqual(seconds, [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])         # equal steps from the first frame
        self.assertTrue(all(jpeg[:3] == b"\xff\xd8\xff" for _, jpeg in frames))
        self.assertGreater(len({jpeg for _, jpeg in frames}), len(frames) // 2, "the frames differ: the clock runs")

    def test_picture_frames_share_the_budget(self):
        frames = video.sample(self.clip, video.options({"max_tokens": 1024}), False)
        self.assertEqual(len(frames), 8)
        for _, jpeg in frames:
            w, h = self.size_of(jpeg)
            self.assertEqual((w % 32, h % 32), (0, 0))
            self.assertLessEqual(w * h / video.PIXELS_PER_TOKEN, 128)

    def test_a_small_clip_is_never_made_larger_in_pictures(self):
        clip = make_clip(2, "96x64")
        for _, jpeg in video.sample(clip, video.options(), False):
            self.assertEqual(self.size_of(jpeg), (96, 64))

    def test_a_clip_gets_fewer_frames_when_the_limit_says_so(self):
        frames = video.sample(self.clip, video.options({"max_frames": 4}), True)
        self.assertEqual(len(frames), 4)
        self.assertGreaterEqual(frames[-1][0], 2.9, "they are spread over the clip, not taken from its start")

    def test_the_same_clip_and_options_give_the_same_frames_from_the_cache(self):
        a = video.sample(self.clip, video.options({"fps": 1}), True)
        b = video.sample(self.clip, video.options({"fps": 1}), True)
        self.assertIs(a, b)
        self.assertIsNot(a, video.sample(self.clip, video.options({"fps": 1}), False), "the two modes size their frames apart")

    def test_a_file_that_is_not_a_video_is_a_400_that_says_so(self):
        with self.assertRaises(ValueError) as why:
            video.sample(b"this is not a video at all", video.options(), True)
        self.assertIn("could not be read", str(why.exception))

    def test_the_pair_items_are_a_time_and_one_picture_of_two_frames_for_each_group(self):
        items = video.parts_of(data_url(self.clip), video.options(), pairs=True)
        self.assertEqual([i["type"] for i in items], ["text", "image"] * 4)
        # the middle of the two seconds of each group
        self.assertEqual([i["text"] for i in items[::2]], ["<0.2 seconds>", "<1.2 seconds>", "<2.2 seconds>", "<3.2 seconds>"])
        first, second = items[1]["source"]
        self.assertTrue(first.startswith("data:image/jpeg;base64,") and second.startswith("data:image/jpeg;base64,"))
        self.assertNotEqual(first, second)

    def test_a_frame_left_alone_is_a_group_of_one(self):
        items = video.parts_of(data_url(self.clip), video.options({"max_frames": 5, "fps": 2}), pairs=True)   # 8 wanted, 5 allowed: 4
        self.assertEqual(len(items), 4)
        odd = video.Frames([(0.0, b"a"), (1.0, b"b"), (2.5, b"c")])
        with mock.patch.object(video, "sample", return_value=odd), mock.patch.object(video, "load", return_value=b"x"):
            items = video.parts_of("x", video.options(), pairs=True)
        self.assertEqual([i["type"] for i in items], ["text", "image", "text", "image"])
        self.assertEqual(items[0]["text"], "<0.5 seconds>")
        self.assertEqual(items[2]["text"], "<2.5 seconds>")                         # the frame alone: its own second
        self.assertIsNone(items[3]["source"][1])

    def test_the_picture_items_are_a_time_and_a_picture_for_each_frame(self):
        items = video.parts_of(data_url(self.clip), video.options({"fps": 1}), pairs=False)
        self.assertEqual([i["type"] for i in items], ["text", "image"] * 4)
        self.assertRegex(items[0]["text"], r"^<\d+\.\d seconds>$")
        self.assertTrue(items[1]["source"].startswith("data:image/jpeg;base64,"))


def picture(i):
    # a PNG signature is enough for normalize()'s pass-through; no image decoder is under test
    return b"\x89PNG\r\n\x1a\n" + i.to_bytes(4, "big")


class GroupPipe:
    """An in-memory stand-in for the picture reader's pipe that answers ENC and ENCV: a group's file holds the hashes of its frames in order."""

    def __init__(self, root):
        self.root, self.lines, self.answer = root, [], ""

    def write(self, line):
        words = line.split()
        self.lines.append(line.strip())
        out = self.root / words[-1]
        if words[0] == "ENCV":
            first = (self.root / words[1]).read_bytes()
            second = b"-" if words[2] == "-" else (self.root / words[2]).read_bytes()
            out.write_bytes(hashlib.sha256(first).digest() + hashlib.sha256(second).digest())
        else:
            out.write_bytes(hashlib.sha256((self.root / words[1]).read_bytes()).digest())
        self.answer = "OK 4 2 2 0\n"

    def flush(self):
        pass

    def readline(self):
        return self.answer


class Groups(unittest.TestCase):
    """The reader's way in: a group of two frames is one `ENCV` line, kept by its own key."""

    @contextlib.contextmanager
    def reader(self, video_flag=True):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = server.Vision.__new__(server.Vision)
            v.dir, v.lock, v.cache, v.cache_batches, v.stopped, v.video = root, threading.RLock(), {}, 0, False, video_flag
            pipe = GroupPipe(root)
            v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None)
            with mock.patch.object(server.Vision, "load", side_effect=lambda src: picture(int(src))):
                yield v, pipe

    def test_a_group_is_one_encv_line_with_both_frames_and_leaves_no_file_behind(self):
        with self.reader() as (v, pipe):
            path, tokens = v.encode(("1", "2"))
            self.assertEqual(tokens, 4)
            line = pipe.lines[0].split()
            self.assertEqual(line[0], "ENCV")
            self.assertEqual(path.read_bytes(), hashlib.sha256(picture(1)).digest() + hashlib.sha256(picture(2)).digest())
            self.assertEqual(list(v.dir.glob("*.img")), [], "the frames are removed once read")

    def test_a_frame_alone_is_sent_with_a_dash(self):
        with self.reader() as (v, pipe):
            path, _ = v.encode(("1", None))
            self.assertEqual(pipe.lines[0].split()[2], "-")
            self.assertEqual(path.read_bytes()[32:], hashlib.sha256(b"-").digest())

    def test_a_group_is_kept_by_its_frames_in_order_and_never_taken_for_a_picture(self):
        with self.reader() as (v, pipe):
            a = v.encode(("1", "2"))
            self.assertIs(v.encode(("1", "2")), a, "the same group is read once")
            self.assertEqual(len(pipe.lines), 1)
            b = v.encode(("2", "1"))
            self.assertNotEqual(a[0], b[0], "the same two frames the other way round are another group")
            c = v.encode("1")
            self.assertEqual(len(pipe.lines), 3)
            self.assertEqual(pipe.lines[2].split()[0], "ENC")
            self.assertTrue(v.all_cached([("1", "2"), ("2", "1"), "1"]))
            self.assertFalse(v.all_cached([("1", "3")]))
            self.assertNotEqual(v._key_of(("1", None))[0], v._key_of("1")[0])
            self.assertIsNotNone(c)

    def test_a_reader_that_does_not_read_video_refuses_a_group_in_words(self):
        with self.reader(video_flag=False) as (v, pipe):
            with self.assertRaises(ValueError) as why:
                v.encode(("1", "2"))
            self.assertIn("does not read video", str(why.exception))
            self.assertEqual(pipe.lines, [])
            self.assertIsNotNone(v.encode("1"), "a picture is read as ever")

    def test_the_ready_line_says_whether_the_reader_reads_video(self):
        for line, expected in (("READY 2048 own video", True), ("READY 2048 own", False), ("READY 2048", False), ("READY 1024 mtmd", False)):
            v = server.Vision.__new__(server.Vision)
            words = line.split()
            v.reader = words[2] if len(words) > 2 else None
            v.video = "video" in words[3:]
            self.assertEqual(v.video, expected, line)


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg is not installed")
@unittest.skipIf(Image is None, "Pillow is not installed")
class Served(unittest.TestCase):
    """The whole way in: a request with a video reaches the picture reader, as groups of two frames or as pictures, between their seconds."""

    class Reader:
        """A picture reader stand-in (it is not a Vision): counts the pictures it is given and turns each into 4 image tokens."""
        elastic = False

        def __init__(self, d):
            self.dir = Path(d)
            self.rows = self.dir / "img.sve"
            self.rows.write_bytes(b"rows")
            self.seen = []

        def batch(self):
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

    def messages(self, clip):
        return [{"role": "user", "content": [{"type": "text", "text": "what happens?"},
                                             {"type": "video", "source": data_url(clip), "options": {}}]}]

    def test_a_reader_that_does_not_read_pairs_gets_the_frames_as_pictures(self):
        reader = self.Reader(tempfile.mkdtemp())
        svc = self.service(reader)
        messages = self.messages(make_clip(4))
        ids, _thinking, _max_new = svc.prepare(messages, None, {}, 64, req={"strata_video": {"fps": 1}})
        self.assertEqual(len(reader.seen), 4, "4 s at 1 a second")
        self.assertTrue(all(isinstance(s, str) for s in reader.seen))
        self.assertEqual(images_of(messages), reader.seen)
        self.assertEqual([i["type"] for i in messages[0]["content"]], ["text"] + ["text", "image"] * 4)
        text = svc.tok.decode(ids)
        self.assertEqual(text.count("<|vision_start|>"), 4)
        self.assertIn("<0.0 seconds>", text)
        self.assertIn("<3.0 seconds>", text)

    def test_a_reader_that_reads_pairs_gets_groups_and_the_prompt_writes_one_marker_for_each(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = server.Vision.__new__(server.Vision)
            v.dir, v.lock, v.cache, v.cache_batches, v.stopped, v.video = root, threading.RLock(), {}, 0, False, True
            v.elastic = False
            pipe = GroupPipe(root)
            v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None)
            svc = self.service(v)
            messages = self.messages(make_clip(4))
            ids, _thinking, _max_new = svc.prepare(messages, None, {}, 64)
            self.assertEqual(len(pipe.lines), 4, "8 frames, 4 groups of two")
            self.assertTrue(all(line.startswith("ENCV ") for line in pipe.lines), pipe.lines)
            self.assertEqual([i["type"] for i in messages[0]["content"]], ["text"] + ["text", "image"] * 4)
            self.assertTrue(all(isinstance(i["source"], tuple) for i in messages[0]["content"] if i["type"] == "image"))
            text = svc.tok.decode(ids)
            self.assertEqual(text.count("<|vision_start|>"), 4)
            self.assertEqual(text.count("<|image_pad|>"), 4 * 4, "4 groups of 4 tokens")
            self.assertIn("<0.2 seconds>", text)
            self.assertIn("<3.2 seconds>", text)
            # the groups reach the engine as one embeddings file, in order, with a key of their own each
            embeddings = svc.embeddings.path.read_bytes()
            self.assertEqual(len(embeddings), 4 * 64)
            self.assertEqual(len(set(svc.embeddings.keys)), 4)
            # the same clip sent again (a conversation resends its history) reads nothing again
            before = len(pipe.lines)
            svc.drop_embeddings()
            svc.prepare(self.messages(make_clip(4)), None, {}, 64)
            self.assertEqual(len(pipe.lines), before)
            svc.drop_embeddings()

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


class Health(unittest.TestCase):
    """A client learns from /health whether it may send a video (Natter reads it before it sends one)."""

    def health(self, vision):
        import http.client
        import json
        from serve.server import MockEngine, serve
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vision)
        httpd = serve(svc, port=0)
        try:
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
            c.request("GET", "/health")
            return json.loads(c.getresponse().read())
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_a_server_with_a_picture_reader_takes_video(self):
        got = self.health(Served.Reader(tempfile.mkdtemp()))
        self.assertIs(got["video"], True)
        self.assertIs(got["images"], True)

    def test_a_server_without_one_does_not(self):
        got = self.health(None)
        self.assertIs(got["video"], False)
        self.assertIs(got["images"], False)


if __name__ == "__main__":
    unittest.main()
