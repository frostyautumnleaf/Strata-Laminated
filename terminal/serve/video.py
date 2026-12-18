"""serve/video.py - video input, read the way Qwen's video processors and llama.cpp read it.

A client sends a video the way llama.cpp's server takes one: a content part `{"type": "video_url", "video_url":
{"url": "data:video/mp4;base64,..."}}` (also `input_video`, and `video` with a plain string).  Before the prompt is built the server takes
frames from the clip with `ffmpeg` and puts them in the message in place of the video.

Temporal pairs (the picture reader says "video" on its READY line: `strata-vision` of the Qwen3.5, 3.6, 3.8 and 4 families).  Qwen's
vision tower reads two frames at once: its patch embedding has two temporal taps, a still picture feeds both and a video feeds one
frame to each, so a clip costs half the tokens of its frames.  Frames are taken in pairs, and each pair is one group of the
prompt, as the models were trained on it and as llama.cpp's server writes it:

    <0.8 seconds><|vision_start|>[group of frames 0 and 1]<|vision_end|><1.8 seconds><|vision_start|>[group of frames 2 and 3]<|vision_end|> ...

the number before a group is the middle of the two seconds its frames were taken at.  The reader gets the two frames in one line
(`ENCV`, serve/server.py `Vision.encode`) and gives back the embeddings of one group, which the engine places exactly as it places a picture.

Pictures (a reader that cannot read pairs, or an engine that reads pictures itself: Hy4-Flash, Inkling, Ling): each frame is a picture
of its own with its second before it, `<0.3 seconds>[picture]`, at a share of the budget that makes up for no merging.

How much of a clip is taken follows Qwen's video processor, as llama.cpp does: 2 frames a second, at least 4 and at most 768 frames, all
of them together at most `max_tokens` of the context (12,288 by default: the 25,165,824 pixels of Qwen3-VL's video processor, in blocks of
32 x 32 pixels, two frames to a block).  A longer clip gets fewer frames a second, never more tokens.

    fps          frames per second to take (default 2)
    max_frames   most frames of one video (default 768, at most 768)
    max_tokens   most context tokens all the frames of one video may take together (default 12288, at most 32768)

They are set per server by the environment (STRATA_VIDEO_FPS, STRATA_VIDEO_MAX_FRAMES, STRATA_VIDEO_MAX_TOKENS), per request by
`"strata_video": {...}` next to `messages`, and per video by the same names inside its content part.  The part wins over the request,
which wins over the environment.  ffmpeg is looked for on the PATH, or at STRATA_FFMPEG.
"""
from __future__ import annotations

import base64
import collections
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.request
from http.client import HTTPException
from pathlib import Path

#: The content parts that carry a video.  `video_frames` is Strata's own for a LIVE feed (a screen, a camera): the client sends the frames itself,
#: `{"type": "video_frames", "frames": [{"t": 12.5, "jpeg": "<base64>"}, ...]}` (`t` in seconds on the client's clock, in order; `"data"` or `"url"` as a
#: data: URL work for the picture too), so nothing is cut into a clip and decoded again by ffmpeg.  The frames are used as they are (the client
#: brings them to a size whose sides are multiples of 32); they are paired and labelled exactly as a decoded clip's.
VIDEO_PARTS = ("video_url", "input_video", "video", "video_frames")
FRAME_PARTS = ("video_frames",)

DEFAULT_FPS = 2.0
DEFAULT_MAX_FRAMES = 768
DEFAULT_MAX_TOKENS = 12288
MIN_FRAMES = 4
LIMITS = {"fps": (0.05, 8.0), "max_frames": (1, 768), "max_tokens": (256, 32768)}

#: The reader's picture is read in blocks of 32 x 32 pixels (a 16-pixel patch, two patches merged), one token each; a temporal pair is one block.
FACTOR = 32
PIXELS_PER_TOKEN = FACTOR * FACTOR
#: Qwen's video processor: the least pixels of a whole video, and two frames to a temporal patch.
MIN_PIXELS = 4096
TEMPORAL = 2
#: In pictures mode a frame costs at least this many tokens (a smaller one says too little) and at most this many.
FRAME_TOKENS = (64, 1024)

#: The most bytes of a video taken from a URL or a data: URL, and the longest the sampling may run.
VIDEO_MAX_BYTES = 256 << 20
SAMPLE_SECONDS = 180

#: The sampled videos kept for the turns of a conversation that send the same clip again (a client resends its whole history): the frames
#: of a video are the same each time, so the picture reader's cache finds the groups again too.
CACHE_VIDEOS = 4
_cache: "collections.OrderedDict[tuple, Frames]" = collections.OrderedDict()
_cache_lock = threading.Lock()

NEEDS_FFMPEG = ("video input needs ffmpeg, which was not found: install it (apt install ffmpeg, brew install ffmpeg, "
                "winget install ffmpeg) so that `ffmpeg` is on the PATH, or set STRATA_FFMPEG to its file")


def is_video(part) -> bool:
    return isinstance(part, dict) and part.get("type") in VIDEO_PARTS


def source_of(part: dict) -> str:
    """A video part's source as one string: a data: URL, an http(s) URL or a local file path.
    `{"type": "video_url", "video_url": {"url": ...}}` (or `"video_url": "..."`), `{"type": "input_video",
    "input_video": {"data" | "url": ...}}` (or `"video_url"` / a plain string) and `{"type": "video", "video": "..."}`."""
    for key in (part.get("type"), "video_url", "input_video", "video", "url", "data"):
        value = part.get(key)
        if isinstance(value, dict):
            value = value.get("url") or value.get("data")
        if isinstance(value, str) and value:
            return value
    return ""


def frames_of(part: dict) -> "Frames | None":
    """The frames a `video_frames` part carries as [(second, JPEG bytes)], or None for any other video part.  A ValueError names what is wrong."""
    if part.get("type") not in FRAME_PARTS:
        return None
    raw = part.get("frames")
    if not isinstance(raw, list) or not raw:
        raise ValueError('video_frames: "frames" must be a non-empty list of {"t": seconds, "jpeg": base64}')
    if len(raw) > 2 * DEFAULT_MAX_FRAMES:
        raise ValueError(f"video_frames: at most {2 * DEFAULT_MAX_FRAMES} frames in one part")
    out = Frames()
    last = None
    for n, f in enumerate(raw):
        if not isinstance(f, dict):
            raise ValueError(f"video_frames: frame {n} is not an object")
        t = f.get("t", n * 0.5)
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
            raise ValueError(f"video_frames: frame {n} has no usable time t")
        if last is not None and t < last:
            raise ValueError(f"video_frames: frame {n} is earlier than the one before it")
        last = float(t)
        blob = f.get("jpeg") or f.get("data") or f.get("url") or ""
        if isinstance(blob, str) and blob.startswith("data:"):
            blob = blob.split(",", 1)[-1]
        try:
            data = base64.b64decode(blob, validate=False)
        except (ValueError, TypeError):
            raise ValueError(f"video_frames: frame {n} is not base64") from None
        if len(data) < 16:
            raise ValueError(f"video_frames: frame {n} is empty")
        out.append((float(t), data))
    return out


def part_options(part: dict) -> dict:
    """The fps, max_frames and max_tokens a video part names itself, beside its source or inside it."""
    found = {}
    for holder in (part, *[v for v in part.values() if isinstance(v, dict)]):
        for name in LIMITS:
            if holder.get(name) is not None:
                found[name] = holder[name]
    return found


def videos_of(messages: list[dict]) -> list[str]:
    """The sources of the videos of the converted conversation (template items of type video), in prompt order."""
    return [item.get("source", "") for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if isinstance(item, dict) and item.get("type") == "video"]


# ------------------------------------------------------------------------------------------------------ options
def _number(value, name: str, whole: bool):
    low, high = LIMITS[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"video {name}: a number from {low:g} to {high:g}")
    if whole and int(value) != value:
        raise ValueError(f"video {name}: a whole number from {low:g} to {high:g}")
    if not low <= value <= high:
        raise ValueError(f"video {name}: from {low:g} to {high:g}, not {value:g}")
    return int(value) if whole else float(value)


def options(*layers) -> dict:
    """fps, max_frames and max_tokens, from the layers given weakest first (each a dict or None); the weakest is the
    environment.  A value outside the limits is a ValueError (a 400 that names it), never silently changed."""
    env = {}
    for name, key in (("fps", "STRATA_VIDEO_FPS"), ("max_frames", "STRATA_VIDEO_MAX_FRAMES"),
                      ("max_tokens", "STRATA_VIDEO_MAX_TOKENS")):
        text = os.environ.get(key, "").strip()
        if text:
            try:
                env[name] = float(text)
            except ValueError:
                raise ValueError(f"{key} must be a number") from None
    out = {"fps": DEFAULT_FPS, "max_frames": DEFAULT_MAX_FRAMES, "max_tokens": DEFAULT_MAX_TOKENS}
    for layer in (env, *layers):
        if not isinstance(layer, dict):
            continue
        for name in out:
            if layer.get(name) is not None:
                out[name] = _number(layer[name], name, whole=name != "fps")
    return out


# ------------------------------------------------------------------------------------------------------- reading
def _network_path(path: str) -> bool:
    return path.startswith(("\\\\", "//"))


def load(source: str, *, offline: bool = False) -> bytes:
    """The bytes of a video: a data: URL, an http(s) URL, or a file on this computer (as a picture's source is)."""
    too_big = f"the video is over {VIDEO_MAX_BYTES >> 20} MiB"
    if source.startswith("data:"):
        try:
            data = base64.b64decode(source.split(",", 1)[1])
        except (IndexError, ValueError) as e:
            raise ValueError(f"the video's data: URL could not be read ({e})") from None
    elif source.startswith(("http://", "https://")):
        if offline:
            raise ValueError("offline mode cannot download a video URL; send a data: video instead")
        try:
            with urllib.request.urlopen(urllib.request.Request(source, headers={"User-Agent": "strata"}),
                                        timeout=60) as r:
                size = r.headers.get("Content-Length") or ""
                if size.isdigit() and int(size) > VIDEO_MAX_BYTES:
                    raise ValueError(too_big)
                data = r.read(VIDEO_MAX_BYTES + 1)
        except (OSError, HTTPException) as e:
            raise ValueError(f"the video URL could not be read: {e}") from None
    else:
        path = source[7:] if source.startswith("file://") else source
        if _network_path(path):
            raise ValueError("a video file must be on this computer: network paths are not read")
        if not (path and os.path.isfile(path)):
            raise ValueError("a video must be a data: URL, an http(s) URL or a local file path")
        try:
            data = Path(path).read_bytes()
        except OSError as e:
            raise ValueError(f"the video could not be read from {path} ({e})") from None
    if len(data) > VIDEO_MAX_BYTES:
        raise ValueError(too_big)
    if not data:
        raise ValueError("the video is empty")
    return data


# ------------------------------------------------------------------------------------------------------ sampling
class Frames(list):
    """The sampled frames, [(second, JPEG bytes)], and the size (width, height) every one of them has."""
    size: tuple[int, int] = (0, 0)


def tools() -> tuple[str, str | None]:
    """(ffmpeg, ffprobe or None).  ffprobe is looked for beside ffmpeg first."""
    named = os.environ.get("STRATA_FFMPEG", "").strip()
    ffmpeg = named if named and os.path.isfile(named) else shutil.which(named or "ffmpeg")
    if not ffmpeg:
        raise ValueError(NEEDS_FFMPEG)
    beside = Path(ffmpeg).with_name("ffprobe" + Path(ffmpeg).suffix)
    probe = str(beside) if beside.is_file() else shutil.which("ffprobe")
    return ffmpeg, probe


def probe_of(path: str, probe: str | None) -> tuple[float | None, int, int]:
    """(seconds or None, width, height) of the first video stream, as it is shown (a turned phone video swaps them).  The length is None when it cannot be
    told (no ffprobe, or a stream with no length); the size is 0 x 0 when it cannot."""
    if not probe:
        return None, 0, 0
    try:
        done = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                               "format=duration:stream=width,height,duration:stream_side_data=rotation:stream_tags=rotate",
                               "-of", "json", path], capture_output=True, timeout=30, check=False)
        info = json.loads(done.stdout or b"{}")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None, 0, 0
    stream = (info.get("streams") or [{}])[0]
    seconds = None
    for value in ((info.get("format") or {}).get("duration"), stream.get("duration")):
        try:
            got = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(got) and got > 0:
            seconds = got
            break
    try:
        width, height = int(stream.get("width") or 0), int(stream.get("height") or 0)
    except (TypeError, ValueError):
        width = height = 0
    rotation = 0.0
    for side in stream.get("side_data_list") or []:
        if isinstance(side, dict) and side.get("rotation") is not None:
            rotation = float(side["rotation"])
    if rotation == 0.0:
        try:
            rotation = float((stream.get("tags") or {}).get("rotate") or 0)
        except (TypeError, ValueError):
            rotation = 0.0
    if int(round(abs(rotation))) % 180 == 90:
        width, height = height, width
    return seconds, width, height


def plan(seconds: float | None, opts: dict, pairs: bool) -> tuple[int, float]:
    """-> (frames, frames per second).  The frames are taken at equal steps from the first frame of the clip (the k-th at k / rate seconds), as the reference
    processors take theirs from the first frame to near the last.  `pairs`: the way Qwen's processor counts them (the length times fps, at least 4, at
    most max_frames, and an even number, so that no group has a frame alone); pictures: at least one.  A clip of unknown length is taken from its start at
    `fps`, up to `max_frames`."""
    if seconds is None:
        return opts["max_frames"], opts["fps"]
    if pairs:
        count = max(MIN_FRAMES, min(opts["max_frames"], int(seconds * opts["fps"])))
        if count % TEMPORAL:
            count = count + 1 if count < opts["max_frames"] else count - 1
    else:
        count = max(1, min(opts["max_frames"], round(seconds * opts["fps"])))
    return count, count / seconds


def frame_size(count: int, width: int, height: int, opts: dict, pairs: bool) -> tuple[int, int]:
    """The size every frame is brought to (each side a multiple of 32).

    Pairs: Qwen's `smart_resize` of a video, which llama.cpp's server follows: the sides round to a multiple of 32, and when all the frames together
    (counted two to a block) hold more pixels than `max_tokens` allows, the frame shrinks to fit; a clip under the least (4,096 pixels) grows to it.
    Pictures: each frame is a picture of its own, so it gets its share of `max_tokens` (never under 64 tokens or over 1,024)."""
    if width <= 0 or height <= 0:
        return 0, 0
    if pairs:
        frames_t = math.ceil(count / TEMPORAL) * TEMPORAL
        max_pixels = opts["max_tokens"] * TEMPORAL * PIXELS_PER_TOKEN
        h_bar = max(FACTOR, round(height / FACTOR) * FACTOR)
        w_bar = max(FACTOR, round(width / FACTOR) * FACTOR)
        if frames_t * h_bar * w_bar > max_pixels:
            beta = math.sqrt(count * height * width / max_pixels)
            h_bar = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
            w_bar = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
        elif frames_t * h_bar * w_bar < MIN_PIXELS:
            beta = math.sqrt(MIN_PIXELS / (count * height * width))
            h_bar = math.ceil(height * beta / FACTOR) * FACTOR
            w_bar = math.ceil(width * beta / FACTOR) * FACTOR
        return w_bar, h_bar
    low, high = FRAME_TOKENS
    area = max(low, min(high, opts["max_tokens"] // max(1, count))) * PIXELS_PER_TOKEN
    ratio = min(1.0, math.sqrt(area / (width * height)))
    return (max(64, min(width, int(width * ratio) // FACTOR * FACTOR)),
            max(64, min(height, int(height * ratio) // FACTOR * FACTOR)))


def sample(data: bytes, opts: dict, pairs: bool, cancel=None) -> Frames:
    """The frames of a clip, the same each time for the same clip, options and mode."""
    key = (hashlib.sha256(data).hexdigest(), opts["fps"], opts["max_frames"], opts["max_tokens"], pairs)
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    ffmpeg, probe = tools()
    if cancel is not None and cancel.is_set():
        raise ValueError("the request was cancelled")
    with tempfile.TemporaryDirectory(prefix="strata-video-") as work:
        clip = os.path.join(work, "clip")
        Path(clip).write_bytes(data)
        seconds, width, height = probe_of(clip, probe)
        count, rate = plan(seconds, opts, pairs)
        w, h = frame_size(count, width, height, opts, pairs)
        if w and h:
            scale = f"scale={w}:{h}:flags=bicubic"
        else:     # the size could not be read: each side to a multiple of 32, the picture reader's own limit does the rest
            scale = f"scale=trunc(iw/{FACTOR})*{FACTOR}:trunc(ih/{FACTOR})*{FACTOR}:flags=bicubic"
        # no seek before the input: with one the fps filter gives a frame fewer than it was asked for (the last slot is lost)
        command = [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", clip, "-an", "-sn", "-dn", "-vf", f"fps={rate:.6f},{scale}", "-frames:v", str(count), "-q:v", "2",
                    os.path.join(work, "f%04d.jpg")]
        try:
            done = subprocess.run(command, capture_output=True, timeout=SAMPLE_SECONDS, check=False)
        except subprocess.TimeoutExpired:
            raise ValueError(f"the video took longer than {SAMPLE_SECONDS} seconds to read") from None
        except OSError as e:
            raise ValueError(f"ffmpeg could not be started: {e}") from None
        frames = Frames()
        for n, name in enumerate(sorted(p for p in os.listdir(work) if re.fullmatch(r"f\d{4}\.jpg", p))):
            frames.append((n / rate, Path(work, name).read_bytes()))
        frames.size = (w, h)
    if not frames:
        why = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ValueError("the video could not be read" + (f": {why[-1]}" if why else ": ffmpeg found no picture in it"))
    with _cache_lock:
        _cache[key] = frames
        while len(_cache) > CACHE_VIDEOS:
            _cache.popitem(last=False)
    return frames


def label(second: float) -> str:
    """The words before a group or a frame, in the form Qwen's video processors write."""
    return f"<{second:.1f} seconds>"


def _url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def parts_of(source: str, opts: dict, *, pairs: bool, offline: bool = False, cancel=None, frames=None) -> list[dict]:
    """The template's items for a video.  Pairs: for each group of two frames its time (the middle of theirs) and one picture whose source is the
    two frames, `(first, second)`, which the picture reader takes as one temporal group (the second is None for a frame left alone).  Pictures: for each
    frame its time and a picture."""
    if frames is None:
        frames = sample(load(source, offline=offline), opts, pairs, cancel)
    items: list[dict] = []
    if pairs:
        for n in range(0, len(frames), TEMPORAL):
            group = frames[n:n + TEMPORAL]
            items.append({"type": "text", "text": label(sum(t for t, _ in group) / len(group))})
            items.append({"type": "image", "source": (_url(group[0][1]), _url(group[1][1]) if len(group) > 1 else None)})
        return items
    for second, jpeg in frames:
        items.append({"type": "text", "text": label(second)})
        items.append({"type": "image", "source": _url(jpeg)})
    return items


def expand(messages: list[dict], request_options: dict | None = None, *, pairs: bool = False, offline: bool = False, cancel=None) -> int:
    """Put the frames of every video of `messages` in the video's place (the template's items of type video).  Returns how many videos there were.  The
    messages are changed where they stand, as the server does with a picture a tool returned."""
    count = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list) or not any(isinstance(i, dict) and i.get("type") == "video" for i in content):
            continue
        out: list[dict] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "video":
                opts = options(request_options, item.get("options"))
                out.extend(parts_of(item.get("source", ""), opts, pairs=pairs, offline=offline, cancel=cancel, frames=item.get("frames")))
                count += 1
            else:
                out.append(item)
        message["content"] = out
    return count
