# Live feeds and agents: anchors and `video_frames`

Two request features for programs that watch something live (a screen, a camera) and answer in short steps for hours:
Autumn Air is the first one.  They work with the Qwen3.5 / Qwen3.6 models on the q36 engine, dense and MoE.

## `video_frames`: frames you cut yourself

A `video_url` is a clip Strata decodes with ffmpeg.  A live feed has no clip: the program already holds the frames.

```json
{"type": "video_frames",
 "frames": [{"t": 12.0, "jpeg": "<base64>"}, {"t": 12.5, "jpeg": "<base64>"}]}
```

`t` is seconds on your clock, in order.  The frames are used exactly as sent (make both sides a multiple of 32; a smaller
picture is fewer tokens: 448x256 is about 112 tokens for each pair of frames), paired and labelled `<t seconds>` like any
decoded video.  The part goes wherever a `video_url` could (a user message).

**On the GPU.**  With the CUDA picture reader (`strata-vision --gpu`, built with nvJPEG: `STRATA_VIT_NVJPEG`, on by default
when the toolkit has it) a pair of frames whose sides are already multiples of 32 never visits the host: nvJPEG decodes
the JPEGs on the card and a kernel builds the vision tower's patch matrix from the decoded pixels (`VitGpu::encode_device`).
The embeddings equal the CPU preparation's to within the decoders' rounding (cosine 0.99999 per token); a 1920x1080 pair
takes 175 ms instead of 220 ms and ~30 ms of host decoding and preparation is gone.  Frames that need resizing, JPEGs
nvJPEG does not take, and builds without nvJPEG use the CPU path.  `STRATA_VIT_GPU_FRAMES=0` turns the GPU path off.
The reader also waits for the card by sleeping (`cudaDeviceScheduleBlockingSync`) instead of spinning a core;
`STRATA_VIT_SPIN=1` brings the spinning back.

## `strata_anchors`: resume exactly where the last prompt branched

A recurrent (Gated DeltaNet) layer cannot drop the end of what it has read, so a prompt that changes just before its end
normally resumes from the nearest periodic checkpoint, thousands of tokens back.  An agent that, each step, drops the last
step's video and appends a short text record and the next video diverges at the same place every time.  Name that place:

```json
{"strata_anchors": ["system", "last_message"]}
```

* `"system"`: where the first message ends (the system prompt and the tool list).
* `"last_message"`: where the last message (the one that the model is about to answer) starts.
* a number: a token position.

The engine reads the prompt in pieces that end at the anchors and snapshots the recurrent state there (`GEN anchor=n[,n...]`;
`STRATA_Q36_ANCHORS`, default 4 slots a session, each about the size of a periodic checkpoint, in pinned host memory; the
least recently used one makes room).  The next request that shares everything before an anchor resumes at it:
only the changed text and the new frames are read.  Measured on Qwen3.5-4B (RTX 5070 Ti): a 1.4k-token step re-reads 420
tokens in ~105 ms, with the answer (a tool call) in about 0.2 s.  The attention layers' KV needs no help: it is cut back to
the anchor.

Use `--kv fp8` (or `fp4`) and a small `--max-context` (32768 is plenty for a window of the last hundred turns).
