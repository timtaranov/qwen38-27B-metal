# Design, measurements and validation

Background for [README.md](../README.md): what limits the speed, how the engine works, where the
code is, and how it was checked against llama.cpp. All numbers are from one machine, an M5 Max
with 128 GB.

## Measurements

The tables in the README were measured on 2026-12-01: a chat prompt built from source code
(2.3K, 40K and 100K tokens), then 160 (2.3K) or 128 greedy tokens, llama.cpp build `eb5657509`
and this engine run one after the other on each file with 40-second pauses.

An earlier measurement of `Qwen3.8-27B-UD-Q8_K_XL.gguf` on different prompts, with three-minute
cool-down pauses (2026-11-25):

| Prompt | Prompt processing | llama.cpp | Generation (next 128 tokens) | llama.cpp |
|---|---|---|---|---|
| 2.3K tokens | 989 tok/s | 765 tok/s | 39.5 tok/s | 17.0 tok/s |
| 13.8K tokens | 813 tok/s | 675 tok/s | 41.6 tok/s | 16.5 tok/s |
| 40K tokens | 588 tok/s | 528 tok/s | 32.7 tok/s | 14.8 tok/s |

What sets these numbers:

- **A generation pass reads every weight once**, so its time follows the size of the weights:
  about 55 ms for the 8-bit files, 36 ms for Q4_K_M, 19 ms for the ternary file.
- **An extra token in a pass costs 5–8 ms of GPU arithmetic whatever the format.** That is small
  next to a 55 ms pass and large next to a 19 ms one, which is why drafting more than doubles the
  speed of the 8-bit files and adds about a third to the ternary file. At startup the engine measures
  both costs and sets how confident the draft block must be to keep drafting.
- **Attention over the cache is the same work for every file** and grows with the context, so
  the files move closer together at 100K tokens.
- **The GPU slows under sustained load**, from about 59 to 48 TFLOPS within seconds, which is
  part of why long prompts are slower per token, in both programs.
- Through the API with the model's default sampling (temperature 1) the Q8_K_XL file generated
  at 30–47 tok/s, and the ternary file at 49 tok/s on one short request.

## Memory, output and the prompt cache

- **Memory: about 33 GB for the Q8_K_XL file** (see the README for the others), plus 70 KB
  per token of context (4.5 GB at 40K) and up to 1.3 GB of prompt-cache snapshots.
- **Output is the file's weights, unmodified.** Drafting does not change results: over 300
  teacher-forced steps the logits with and without drafting were bit-identical.
- **Prompt cache.** The engine holds one conversation and reuses the longest matching prefix.
  The recurrent layers of this model cannot be rewound, so reuse works from snapshots: one per
  prompt end, one 8 tokens before it (the chat template rewrites the last tokens of a prompt on
  the next turn), and one about every 8K tokens of a long prompt. An edit deep inside a long
  conversation therefore re-processes from the nearest earlier snapshot.
- **Text only, no grammar-constrained output.** Image and video parts return 400.
  `tool_choice: "required"` behaves like `"auto"`.

## How it works

The model (GGUF architecture `qwen35`) has 64 blocks. Every fourth is full attention; the other
48 are gated delta-net layers that carry a 128x128 state per head instead of a KV cache. A 65th
block is the model's own next-token-prediction ("MTP") draft head.

- **Prompt processing** is compute-bound. It runs on Metal Performance Primitives matmul with
  FP16 weights, expanded from the packed weights one layer at a time into a scratch buffer. The FFN down-projection is split into four
  slices along its 17,408-wide inner dimension, which took it from 38 to 58 TFLOPS. The delta-net
  recurrence is sequential in the tokens; it runs with eight state columns per SIMD group, all
  held in registers.
- **Generation** is memory-bandwidth-bound: every token reads all the weights, about 55 ms for
  the 30 GB of the 8-bit files at this GPU's 550 GB/s. The mat-vec kernel applies each weight to
  up to four input vectors while reading it once, so each pass evaluates the new token plus up to
  three tokens drafted by the MTP head. `append()` only uses a drafted row when the caller's token
  equals the draft, so sampling is untouched. Delta-net states are committed only for accepted tokens: the next
  pass first replays them from the saved per-token inputs.
- **Weight formats.** Every matrix is kept in one of a few row formats that the generation kernel
  reads in place (FP16, two 8-bit layouts, 5-bit, 4-bit linear, 4-bit codebook, 2-bit;
  `src/weights.h`) and that prompt processing expands to FP16 per layer. A pass over the Q4_K_M file reads 18 GB instead of
  30 GB, the ternary file 7 GB.
- **An extra token in a pass costs 5–8 ms of GPU arithmetic whatever the format**, so drafting
  pays less on low-bit files (a 19 ms pass for the ternary file). Passes with more than one token
  multiply in 16-bit floats, eight products per sum, and accumulate in 32-bit: that took the cost
  down from 6–10 ms without a measurable change in the logits. The largest activation seen
  feeding those products was about 400, far from the 16-bit limit. Single-token passes multiply
  in 32-bit, which is as fast there. At startup the engine measures
  both costs and sets how confident the draft head must be to keep drafting.
- **Hadamard-folded weights** are stored as W·D·H (signs and a block Walsh-Hadamard transform).
  The engine applies H·D to each matrix input with a small kernel, so the weights stay 2-bit.
- Both paths share one KV cache, delta-net state and convolution history.
- **The image encoder** (`--mmproj`) is a separate 27-block vision transformer (width 1152,
  16-pixel patches, learned position embeddings resized to the image, 2-D rotary positions,
  2 × 2 patch merge, two-layer projector) that runs in one GPU command buffer per image on the
  same matmul primitive, with FP16 weights. Its output rows take the place of token embeddings:
  the engine addresses them through negative token ids, unique per distinct image, so the prompt
  cache treats an image like any other run of tokens. The server keeps the most recently used
  encoded images (keyed by a hash of the file bytes), so a conversation that is resent does not
  encode its images again.
- **Positions of image tokens.** The language model's rotary embedding has three interleaved
  position axes (time, height, width), equal for text. The rows of an image share one time
  position and take their row and column as height and width; the image then advances the
  position counter by the larger of its two sides, not by its token count. The engine therefore
  keeps a rotary position per token next to the token ids, separate from the index into the
  attention cache.

## What was tried and dropped

- **Holding the activations in registers across weight rows** of the generation mat-vec, to load
  them once: with 32-bit values the kernel spills and a four-token pass becomes ten times slower;
  with 16-bit values it fits but is still slower than loading them per row.
- **Fusing the small kernels of a generation pass** (norms, rotations, delta-net, attention
  set-up): everything except the weight mat-vec is 3–6 ms of a 20–68 ms pass, so there is little
  to recover.
- **Multi-token passes through the Apple matrix primitive**, on weight tiles decoded into
  threadgroup memory: twice the cost per extra token of the plain kernel.
- **One state column per thread in the delta-net recurrence**: slower than eight columns per SIMD
  group.

## Code layout

| Path | Contents |
|---|---|
| `src/engine.mm`, `src/kernels.metal` | The engine and all Metal kernels |
| `src/weights.h`, `src/quant_tables.h` | GGUF weight formats: CPU decoders and conversion to the engine's row formats |
| `src/vision.*`, `src/kernels_vision.metal` | Image decoding (ImageIO), resizing, and the image encoder |
| `src/gguf.*`, `src/tokenizer.*` | GGUF reader, BPE tokenizer |
| `src/chat.*`, `src/sampler.*`, `src/server.*`, `src/main.cpp` | Template, sampling, HTTP API |
| `src/qw_test.cpp`, `src/vision_test.cpp` | Developer tools: timing, logit and embedding comparison, cache tests (`build/qw-test`, `build/vision-test`) |
| `tests/` | Tokenizer, chat-template and server tests |
| `ref/` | `ref_logits.cpp` runs llama.cpp on a token file for reference logits and timings, `ref_mtmd.cpp` on a prompt with images; test prompts |
| `bench/` | The GPU micro-benchmarks that drove the kernel design |

`QW_PROF=1` prints a per-stage time breakdown (it forces GPU syncs, so totals are inflated);
`--verbose` logs batches and, at exit, how many drafts were accepted. `QW_VPROF=1` gives the
breakdown for the image encoder.

## Validation

- **Engine:** for the Q8_K_XL file, logits compared against llama.cpp at 52, 2.3K, 13.8K and 40K
  tokens: greedy continuations are identical (48–128 tokens each) and logits differ by about
  0.2–0.3% RMS. All four files were also compared at 2.3K, 40K and 100K tokens on a chat
  prompt (128–160 greedy tokens): logits differ by 0.05–0.5% RMS, about 1% for Q4_K_M, and the
  continuations are identical except for Q4_K_M at 40K, which diverged after 59 tokens. That
  divergence was not investigated further.
- **Image encoder:** against llama.cpp (`libmtmd`) on the same pixels, output embeddings differ by
  0.1% RMS for a 12-token image and 2–3% for 160–300 tokens. llama.cpp's own GPU and CPU
  backends differ by 3% on the 300-token image: a few tokens of this encoder carry very large
  activations and are sensitive to rounding. The four encoder files give the same result.
- **Image prompts:** on the Q4_K_M file, a 321-token prompt with one image and a 485-token
  prompt with two images of different shapes give the same greedy continuation as llama.cpp
  (48 and 32 tokens). Logits differ by 0.9% and 1.7% RMS when both run on llama.cpp's
  embeddings, which isolates the position handling, and by 2.8% and 4.4% with this encoder. A
  deliberately wrong image grid gives 16%.
- **Prompt cache:** bit-identical logits against fresh evaluation for a repeated prompt, an
  extended prompt, an edited tail and a deep edit (`build/qw-test … --cachetest`), run on the
  Q8_K_XL and Bonsai files.
- **Tokenizer:** identical ids to `llama-tokenize` on 6.5M tokens. **Chat template:** identical
  to a jinja2 rendering on 8,295 cases. **Server:** 29 end-to-end tests against a mock engine;
  multi-turn chat, streaming, tool calls and raw completions were also run against the real model.

To re-run the engine comparison (llama.cpp loads these GGUFs directly; substitute any of the files):

```sh
L=../llama.cpp
clang++ -std=c++17 -O2 ref/tools/ref_logits.cpp -I$L/include -I$L/ggml/include $L/build/src/libllama.a \
  $(find $L/build/ggml -name '*.a') -framework Metal -framework Foundation -framework Accelerate \
  -framework MetalKit -o ref/tools/ref_logits
./ref/tools/ref_logits models/Qwen3.8-27B-UD-Q8_K_XL.gguf ref/data/p_med.tok ref/data/p_med.ref 48
./build/qw-test models/Qwen3.8-27B-UD-Q8_K_XL.gguf ref/data/p_med.tok --ref ref/data/p_med.ref --greedy 48
```
