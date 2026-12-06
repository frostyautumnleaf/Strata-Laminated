# Videos in chat

This page is for people who send a video to a Strata model that reads pictures (`--vision on`), and for people who write
a client that does. It needs `ffmpeg` on the computer. Nothing else changes: with no video in a request, nothing here runs.

## What happens to a video

The model reads pictures, not video files. When a request holds a video, the server takes frames from it at even steps
through the whole clip and puts each one into the message as a picture, with its second written just before it:

```
<0.3 seconds>[picture]<0.8 seconds>[picture] ...
```

This is the form Qwen's own video processors write. The pictures then go through the same picture reader as any picture
a user sends, so the engine, the cache and the context meter treat them the same way.

A clip never costs more than its budget. A short clip gets two frames a second; a long one gets fewer frames a second,
spread over all of it, never a longer prompt.

## Send a video

The part is the same one llama.cpp's server takes, so a client that works there works here:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What happens in this video?"},
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA..."}}]}]}'
```

The source can be a `data:` URL, an `http(s)` URL (not with `--offline`) or a file on the same computer. `input_video` and
`video` parts are read the same way. `/v1/responses` takes `input_video`. A message may hold more than one video.

## How much of the clip is taken

| Setting | Default | Limit | Meaning |
| --- | --- | --- | --- |
| `fps` | 2 | 0.05 to 8 | Frames a second. A clip longer than `max_frames / fps` gets fewer. |
| `max_frames` | 32 | 1 to 128 | Most frames of one video. |
| `max_tokens` | 8192 | 256 to 32768 | Most context tokens all the frames of one video may take together. Each frame is shrunk to its share, in blocks of 32 x 32 pixels, never below 64 or above 1024 tokens, and never made larger than it was. |

Set them for the server in the environment (`STRATA_VIDEO_FPS`, `STRATA_VIDEO_MAX_FRAMES`, `STRATA_VIDEO_MAX_TOKENS`), for a
request with `"strata_video": {"fps": 1, "max_frames": 16}` next to `messages`, and for one video with the same names in its
part. The part wins over the request, which wins over the environment. A value outside the limits is a 400 that names it.

`ffmpeg` is looked for on the PATH. To use another one, set `STRATA_FFMPEG` to its file. Without it a request with a video
is a 400 that says so. A video is read up to 256 MiB.

## Limits

- It is sampled pictures, not the model's own temporal video input, which merges frames in pairs: the same frames cost more
  tokens here than they would there. Sound is not read.
- The token count is the reader's own for each picture. The budget above is an aim from the size of a frame, not a promise.
- A second send of the same clip in a conversation is cheap: the frames are kept for the last few videos, and the reader keeps
  what it has read.

## Measured

> **Measured on:** the Qwen4-35B-A3B projector (`mmproj-BF16.gguf`) read by the CPU picture reader, ffmpeg 9.1 on Linux,
> a 6.06 s 1920x1080 VP9 clip (3.6 MB), default settings, engine 0.1.74.

The clip became 11 frames of 1088x608 in 0.5 s. The reader turned them into 7,106 image tokens in 57 s on the processor
(about 5 s a frame; a graphics card reads far faster). A model was not run on them in this measurement.
