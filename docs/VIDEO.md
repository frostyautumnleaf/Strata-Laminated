# Videos in chat

This page is for people who send a video to a Strata model that reads pictures (`--vision on`), and for people who write a
client that does. It needs `ffmpeg` on the computer. With no video in a request, nothing here runs.

## What happens to a video

Qwen's vision tower reads video through two temporal taps in its patch embedding. A still picture feeds both taps with the
same picture; a video feeds one frame to each, so two frames cost the tokens of one picture. Strata does the same, as
llama.cpp does:

1. `ffmpeg` takes frames from the clip at equal steps, 2 a second (at least 4 frames, at most 768).
2. The frames go in pairs. Each pair is one group, read by the picture reader through the two taps (`ENCV` on the reader's
   pipe) and given to the engine exactly as a picture is.
3. The prompt holds one group after another, each with the middle of its two seconds before it:

   ```
   <0.3 seconds><|vision_start|>[group]<|vision_end|><1.3 seconds><|vision_start|>[group]<|vision_end|> ...
   ```

The cost of a clip is bounded: all its frames together are at most the pixels of Qwen3-VL's video processor (25,165,824, which
is `max_tokens` 12,288 below). A longer clip gets fewer frames a second, never a longer prompt.

This works with any projector file that has the two taps (Qwen's picture towers do; tried here: Qwen4-35B-A3B and Qwen3.5-0.8B), on the CPU picture reader and on the CUDA and HIP one.

## Send a video

The part is the one llama.cpp's server takes, so a client that works there works here:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What happens in this video?"},
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA..."}}]}]}'
```

The source can be a `data:` URL, an `http(s)` URL (not with `--offline`) or a file on the same computer; a web page of another
origin may only send `data:` or `http(s)`, as for pictures. `input_video` and `video` parts are read the same way.
`/v1/responses` takes `input_video`. A message may hold more than one video.

## How much of the clip is taken

| Setting | Default | Limit | Meaning |
| --- | --- | --- | --- |
| `fps` | 2 | 0.05 to 8 | Frames a second. A clip longer than `max_frames / fps` gets fewer. |
| `max_frames` | 768 | 1 to 768 | Most frames of one video. |
| `max_tokens` | 12288 | 256 to 32768 | Most context tokens all the frames of one video may take together. Frames shrink to fit it, each side a multiple of 32. |

Set them for the server in the environment (`STRATA_VIDEO_FPS`, `STRATA_VIDEO_MAX_FRAMES`, `STRATA_VIDEO_MAX_TOKENS`), for a
request with `"strata_video": {"fps": 1, "max_frames": 16}` next to `messages`, and for one video with the same names in its
part. The part wins over the request, which wins over the environment. A value outside the limits is a 400 that names it.

`ffmpeg` is looked for on the PATH. To use another one, set `STRATA_FFMPEG` to its file. Without it a request with a video
is a 400 that says so. A video is read up to 256 MiB.

## Where a reader cannot read pairs

A picture reader says `video` in its start line when it can read a pair. The SYCL (Intel) and Metal (Mac) readers read
pictures only, and so do the engines that read pictures themselves (Hy4-Flash, Inkling, Ling). For them each frame goes in as
a picture of its own, with its second before it, at a share of the same budget. The model still sees the clip; it costs about
twice the tokens of the same frames read in pairs. Nothing of this is asked of you.

## Limits

- Sound is not read.
- The token count is the reader's own for each group. The budget above is an aim from the size of a frame, not a promise.
- A second send of the same clip in a conversation is cheap: the frames are kept for the last few videos, and the reader keeps
  what it has read.
- The HIP reader shares its source with the CUDA one but was not built for this change; the SYCL and Metal ones were not touched.

## Measured

> **Measured on:** RTX 5070 Ti (CUDA 13.5), Linux, ffmpeg 9.1, the Qwen4-35B-A3B projector (`mmproj-BF16.gguf`) on the GPU
> picture reader, a 6.06 s 1920x1080 VP9 clip (3.6 MB), default settings, engine 0.1.74. No language model was run in these
> measurements.

- The clip became 12 frames in 6 groups of 2,040 tokens: 12,240 image tokens. The request took 3.9 s from the video to the
  embeddings, ffmpeg and the reader included. llama.cpp (b13024) read the same clip at 12,307 prompt tokens in all.
- **Against llama.cpp's reader**, on the Qwen3.5-0.8B projector and two 448x256 frames: the 112 tokens of Strata's pair match
  llama.cpp's merged pair at a mean cosine of 0.9997 (lowest token 0.989). That is the agreement the two readers have on a still
  picture (0.9996, lowest 0.991). The same frames in the other order, or the first frame alone, are at 0.84 and 0.68: the
  frames really go through the taps, in order.
- **Between Strata's own readers** on the Qwen4 projector: the CPU reader equals the float32 reference (cosine 1.0000000); the
  GPU reader is within 0.999 on every token (mean above 0.99999).
- Re-run these with `terminal/tools/vision/own/test_video_pairs.py`.
