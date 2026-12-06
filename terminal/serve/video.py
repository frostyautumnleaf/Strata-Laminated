"""serve/video.py - video input: a clip is read as a few pictures, each with the time it was taken at.

A client sends a video the way llama.cpp's server takes one: a content part `{"type": "video_url", "video_url":
{"url": "data:video/mp4;base64,..."}}` (also `input_video`, and `video` with a plain string).  The model reads pictures,
so the server turns the clip into pictures before the prompt is built: `ffmpeg` takes frames at even steps through the
whole clip, and each one goes into the message as a picture with the second it was taken at written just before it,
`<0.3 seconds>`, the way Qwen's video processors label the frames of a clip.  The pictures then go through the same
reader and the same embeddings as any other picture of the request, so nothing about the engine changes.

How much a video costs is bounded: at most `max_frames` pictures, and all of them together at most `max_tokens` of
the context (a picture costs about one token for every 32 x 32 pixels).  A longer clip gets fewer frames per second,
never more tokens.

    fps          frames per second to take (default 2; a clip longer than max_frames / fps gets fewer)
    max_frames   most frames of one video (default 32, at most 128)
    max_tokens   most context tokens all the frames of one video may take together (default 8192, at most 32768)

They are set per server by the environment (STRATA_VIDEO_FPS, STRATA_VIDEO_MAX_FRAMES, STRATA_VIDEO_MAX_TOKENS), per
request by `"strata_video": {...}` next to `messages`, and per video by the same names inside its content part.  The
part wins over the request, which wins over the environment.  ffmpeg is looked for on the PATH, or at STRATA_FFMPEG.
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

#: The content parts that carry a video.
VIDEO_PARTS = ("video_url", "input_video", "video")

DEFAULT_FPS = 2.0
DEFAULT_MAX_FRAMES = 32
DEFAULT_MAX_TOKENS = 8192
LIMITS = {"fps": (0.05, 8.0), "max_frames": (1, 128), "max_tokens": (256, 32768)}

#: The reader's picture is read in blocks of 32 x 32 pixels (a 16-pixel patch, two patches merged), one token each.
PIXELS_PER_TOKEN = 32 * 32
#: A picture of fewer tokens than this says too little; one of more than this is the reader's own limit's business.
FRAME_TOKENS = (64, 1024)

#: The most bytes of a video taken from a URL or a data: URL, and the longest the sampling may run.
VIDEO_MAX_BYTES = 256 << 20
SAMPLE_SECONDS = 180

#: The sampled videos kept for the turns of a conversation that send the same clip again (a client resends its whole
#: history): the frames of a video are the same each time, so the picture reader's cache finds them again too.
CACHE_VIDEOS = 4
_cache: "collections.OrderedDict[tuple, list]" = collections.OrderedDict()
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


def part_options(part: dict) -> dict:
    """The fps, max_frames and max_tokens a video part names itself, beside its source or inside it."""
    found = {}
    for holder in (part, *[v for v in part.values() if isinstance(v, dict)]):
        for name in LIMITS:
            if holder.get(name) is not None:
                found[name] = holder[name]
    return found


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
def tools() -> tuple[str, str | None]:
    """(ffmpeg, ffprobe or None).  ffprobe is looked for beside ffmpeg first."""
    named = os.environ.get("STRATA_FFMPEG", "").strip()
    ffmpeg = named if named and os.path.isfile(named) else shutil.which(named or "ffmpeg")
    if not ffmpeg:
        raise ValueError(NEEDS_FFMPEG)
    beside = Path(ffmpeg).with_name("ffprobe" + Path(ffmpeg).suffix)
    probe = str(beside) if beside.is_file() else shutil.which("ffprobe")
    return ffmpeg, probe


def duration_of(path: str, probe: str | None) -> float | None:
    """The length of the clip in seconds, or None when it cannot be told (no ffprobe, or a stream with no length)."""
    if not probe:
        return None
    try:
        done = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
                              capture_output=True, timeout=30, check=False)
        seconds = float(json.loads(done.stdout or b"{}").get("format", {}).get("duration"))
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def plan(seconds: float | None, opts: dict) -> tuple[int, float, float]:
    """-> (frames, frames per second, first frame's time).  The frames sit at the middle of equal parts of the clip.  A clip
    of unknown length is taken from its start at `fps`, up to `max_frames`."""
    if seconds is None:
        return opts["max_frames"], opts["fps"], 0.0
    count = max(1, min(opts["max_frames"], round(seconds * opts["fps"])))
    rate = count / seconds
    return count, rate, 0.5 / rate


def frame_tokens(count: int, opts: dict) -> int:
    """What one picture may cost so that `count` of them stay within the video's `max_tokens`."""
    low, high = FRAME_TOKENS
    return max(low, min(high, opts["max_tokens"] // max(1, count)))


def scale_filter(tokens: int) -> str:
    """ffmpeg's filter that brings a frame to at most `tokens` blocks of 32 x 32 pixels, each side a multiple of 32 (as the
    reader wants), the shape kept, and never larger than the frame is."""
    area = tokens * PIXELS_PER_TOKEN
    ratio = f"min(1,sqrt({area}/(iw*ih)))"
    return (f"scale=w='max(64,min(iw,trunc(iw*{ratio}/32)*32))':h='max(64,min(ih,trunc(ih*{ratio}/32)*32))'"
            ":flags=area")


def sample(data: bytes, opts: dict, cancel=None) -> list[tuple[float, bytes]]:
    """The frames of a clip: [(second, JPEG bytes)], the same each time for the same clip and options."""
    key = (hashlib.sha256(data).hexdigest(), opts["fps"], opts["max_frames"], opts["max_tokens"])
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
        seconds = duration_of(clip, probe)
        count, rate, first = plan(seconds, opts)
        filters = f"fps={rate:.6f},{scale_filter(frame_tokens(count, opts))}"
        command = [ffmpeg, "-nostdin", "-v", "error", "-y"]
        if first:
            command += ["-ss", f"{first:.6f}"]
        command += ["-i", clip, "-an", "-sn", "-dn", "-vf", filters, "-frames:v", str(count), "-q:v", "3",
                    os.path.join(work, "f%04d.jpg")]
        try:
            done = subprocess.run(command, capture_output=True, timeout=SAMPLE_SECONDS, check=False)
        except subprocess.TimeoutExpired:
            raise ValueError(f"the video took longer than {SAMPLE_SECONDS} seconds to read") from None
        except OSError as e:
            raise ValueError(f"ffmpeg could not be started: {e}") from None
        frames = []
        for n, name in enumerate(sorted(p for p in os.listdir(work) if re.fullmatch(r"f\d{4}\.jpg", p))):
            frames.append((first + n / rate, Path(work, name).read_bytes()))
    if not frames:
        why = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ValueError("the video could not be read" + (f": {why[-1]}" if why else ": ffmpeg found no picture in it"))
    with _cache_lock:
        _cache[key] = frames
        while len(_cache) > CACHE_VIDEOS:
            _cache.popitem(last=False)
    return frames


def label(second: float) -> str:
    """The words before a frame, in the form Qwen's video processors write."""
    return f"<{second:.1f} seconds>"


def parts_of(source: str, opts: dict, *, offline: bool = False, cancel=None) -> list[dict]:
    """The template's items for a video: the time, then the picture, for each frame."""
    frames = sample(load(source, offline=offline), opts, cancel)
    items: list[dict] = []
    for second, jpeg in frames:
        items.append({"type": "text", "text": label(second)})
        items.append({"type": "image", "source": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")})
    return items


def expand(messages: list[dict], request_options: dict | None = None, *, offline: bool = False, cancel=None) -> int:
    """Put the pictures of every video of `messages` in the video's place (the template's items of type video).  Returns
    how many videos there were.  The messages are changed where they stand, as the server does with a picture a tool
    returned."""
    count = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list) or not any(isinstance(i, dict) and i.get("type") == "video" for i in content):
            continue
        out: list[dict] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "video":
                opts = options(request_options, item.get("options"))
                out.extend(parts_of(item.get("source", ""), opts, offline=offline, cancel=cancel))
                count += 1
            else:
                out.append(item)
        message["content"] = out
    return count
