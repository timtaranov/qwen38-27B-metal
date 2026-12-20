# Design, measurements and validation

Background for [README.md](../README.md): what limits the speed, how the engine works, where the
code is, and how it was checked against llama.cpp. All numbers are from one machine, an M5 Max
with 128 GB.

## Measurements

The tables in the README were measured on 2026-12-20: a chat prompt built from source code
(2.3K, 40K and 100K tokens) with one of two requests, then 160 greedy tokens; llama.cpp build
`f863e4313`, v0.2.0 of this server and this version run one after the other on each file with
40-second pauses. A third request asks for the first 40 lines of the file back (300 tokens,
thinking off).

v0.2.0 on the same requests, for comparison (prompt processing; generation in the two requests):

| File | 2.3K context | 40K context | 100K context |
|---|---|---|---|
| `UD-Q8_K_XL` | 1,003 tok/s; 40 / 40 | 583 tok/s; 30 / 41 | 422 tok/s; 28 / 35 |
| `Uncensored-Q8_0` | 1,006 tok/s; 37 / 41 | 577 tok/s; 41 / 41 | 431 tok/s; 30 / 38 |
| `UD-Q4_K_M` | 1,005 tok/s; 52 / 49 | 576 tok/s; 43 / 45 | 426 tok/s; 33 / 39 |
| `Ternary-Bonsai-Q2_0-mtp` | 1,002 tok/s; 65 / 72 | 601 tok/s; 61 / 58 | 430 tok/s; 42 / 41 |

Against v0.2.0, and how far to trust single figures:

- **Prompt processing is 1.8x faster at 2.3K tokens, 2.0x at 40K and 1.3x at 100K.** Against
  llama.cpp it is 2.5–2.7x, 2.1–2.2x and 1.5x. The gain shrinks with length because attention
  over the cache, which stays in floating point, takes a growing share. At full precision
  (`--low-mem`) prompts run as in v0.2.0: about 1,000 tok/s at 2.3K tokens and 600–660 at 40K.
- **Generation on these requests is within the run-to-run spread of v0.2.0.** Single figures
  move by 10–30% with the text and with how warm the machine is: a repeat of the 40K-token
  requests an hour later gave 56 / 73 tok/s for v0.2.0 and 57 / 70 for this version on the
  ternary file, and 44 / 47 against 44 / 51 on Q4_K_M; at 100K tokens the ternary file gave
  42 / 40 against 48 / 41. Turning the context lookup off (`QW_LOOKUP=0`) changed none of these
  by more than that.
- **The gain in generation is in copying.** Asked to print the first 40 lines of the 2.3K-token
  file back (300 tokens), the four files ran at 199, 213, 97 and 113 tok/s; v0.2.0 did 56, 59,
  67 and 101, llama.cpp 17, 19, 30 and 47. The 8-bit files gain most because a pass of 16 tokens
  costs them hardly more than a pass of one.
- **Short prompts and follow-up turns** (Q8_K_XL): adding 29 and 144 tokens to a cached
  3.3K-token conversation takes 0.11 and 0.18 s before the first token (v0.2.0: 0.35 and 0.45 s;
  `--low-mem`: 0.15 and 0.39 s). Fresh prompts of 57, 225 and 630 tokens take 0.10, 0.16 and
  0.36 s (v0.2.0: 0.34, 0.56 and 1.28 s; `--low-mem`: 0.35, 0.46 and 0.95 s).
- **The 100K prompt figures in the README are the last step of a sequence** that had already
  heated the machine (550–576 tok/s). Run on its own, the same prompt went at 730–740 tok/s.
- **A second request that changes the end of a prompt shorter than about 8K tokens re-processes
  the whole prompt** (2.3K tokens: 1.3 s), because no snapshot lies before the change. llama.cpp
  re-processes about 500 tokens there.
- **macOS 27 is required in every mode,** `--low-mem` included: all kernels are compiled as
  Metal 4.1. v0.2.0 is the last version that runs on macOS 26.

What sets these numbers:

- **A generation pass reads every weight once**, so its time follows the size of the weights:
  about 58 ms for the 8-bit files, 37 ms for Q4_K_M, 18 ms for the ternary file.
- **What an extra token in a pass costs depends on the file.** The 8-bit files go through the
  matrix multiply primitive (see below): a pass of 16 tokens takes 65 ms against 58 ms for one.
  The Q4_K_M and ternary files use the older kernel for most of their weights, where an extra
  token costs 3–9 ms: 37 / 47 / 72 / 145 ms for 1 / 4 / 8 / 16 tokens with Q4_K_M, 18 / 32 / 62 /
  145 ms with the ternary file. That is why drafting more than doubles the speed of the 8-bit
  files and adds less to the others. At startup the engine measures passes of 1, 2, 4, 8, 9 and 16
  tokens and one run of the draft block (`--verbose` prints them) and from that sets how
  confident a draft must be to be worth adding.
- **Attention over the cache is the same work for every file** and grows with the context, so
  the files move closer together at 100K tokens.
- **The GPU slows under sustained load**, from about 59 to 48 TFLOPS within seconds, which is
  part of why long prompts are slower per token, in both programs.
- Through the API with the model's default sampling (temperature 1) the Q8_K_XL file generated
  at 30–47 tok/s, and the ternary file at 49 tok/s on one short request.

## Model files and memory

The weights are read in the bit width they are stored in, so lower-bit files use less memory
and generate faster. Process footprint after a 2.3K-token request:

| File | Size on disk | Default, 80 GB Macs and up | `--low-mem`, and smaller Macs |
|---|---|---|---|
| `Qwen3.8-27B-UD-Q8_K_XL.gguf` | 31.5 GB | 54 GB | 32 GB |
| `Qwen3.8-27B-Uncensored-Q8_0.gguf` | 29 GB | 52 GB | 30 GB |
| `Qwen3.8-27B-UD-Q4_K_M.gguf` | 16.6 GB | 44 GB | 22 GB |
| `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` | 7.9 GB | 33 GB | 11 GB |

- The difference between the two columns is the 8-bit copy of the weights used for prompts
  ("8-bit prompt processing" below); it has the same size whatever the model file.
- Memory grows with the conversation: 70 KB per token of context (4.5 GB at 40K tokens, 9 GB
  measured at 100K) and up to 1.3 GB of prompt-cache snapshots.
- Hadamard-folded files (`prism.hadamard` metadata, as in the Ternary-Bonsai files) are
  supported.
- Generation is fastest with a file that contains the model's draft block. A file without one,
  such as `Ternary-Bonsai-2.5-27B-Q2_0.gguf`, generates without drafting unless `--mtp-model`
  names a file that has one.
- Start-up takes about 25 seconds (loading the weights, making their 8-bit copies, building GPU
  kernels and timing them), 6–8 with `--low-mem`.

## Output and the prompt cache

- **Generation uses the file's weights, unmodified.** Drafting does not change which token is
  most likely, but its logits are no longer bit-identical to undrafted ones: a pass of several
  tokens may run in a different kernel from a pass of one. Over 128 teacher-forced steps the two
  differed by a mean KL of 1.6e-6 (Q8_K_XL).
- **Prompts are processed in 8 bits by default**, which is not exact; see "8-bit prompt
  processing" below.
- **Prompt cache.** The engine holds one conversation and reuses the longest matching prefix.
  The recurrent layers of this model cannot be rewound, so reuse works from snapshots: one per
  prompt end, one 8 tokens before it (the chat template rewrites the last tokens of a prompt on
  the next turn), and one about every 8K tokens of a long prompt. An edit deep inside a long
  conversation therefore re-processes from the nearest earlier snapshot. When a prompt ends in
  a batch followed by a few tokens that go through generation passes, a snapshot is taken between
  the two as well, so that the next turn does not start from the previous 8K boundary.
- **No grammar-constrained output**; `tool_choice: "required"` behaves like `"auto"`. Video
  parts return 400.

## Running the server

Endpoints: `/v1/chat/completions` (streaming, tools, `reasoning_content`), `/v1/completions`,
`/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/apply-template`. Responses carry a
llama.cpp-style `timings` object. One request runs at a time; others queue.

The server listens on localhost only by default. `--api-key` adds a bearer-token check, but it
is a plain HTTP server meant for local use: put it behind a proxy before exposing it to a network.

`./run.sh [options]` rebuilds if sources changed and then starts the server. Without `--model`
the server looks at `$QWEN_MODEL`, then for `Qwen3.8-27B-UD-Q8_K_XL.gguf` in `./models/` or next
to this folder.

## Images

Start the server with the model's image encoder (`--mmproj models/Qwen3.8-27B-mmproj-BF16.gguf`;
the F16 file and the encoders published with the Uncensored and Ternary-Bonsai models load too)
and send images as base64 `data:` URLs in the usual OpenAI form:

```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
  {"type": "text", "text": "What is in this picture?"}]}
```

Anthropic-style parts (`{"type": "image", "source": {"type": "base64", "data": "..."}}`) are
accepted as well, in user messages and in tool results. Any format macOS can decode works (JPEG,
PNG, HEIC, WebP, …). An image costs one token per 32 × 32 pixels plus two, so 302 tokens for
640 × 480; images above `--image-max-tokens` (default 2116, about 1472 × 1472) are scaled down
first. Encoding takes 40 ms for 300 tokens, 0.4 s for 1,200 and 1.25 s for 2,100; after that the
image is part of the cached conversation, so follow-up turns do not pay for it again.

## 8-bit prompt processing

On Macs with 80 GB or more, prompts are processed with a second copy of the weights rounded to
8 bits, and with activations rounded to 8 bits too ("How it works" has the mechanics). It is on
by default; this is what it costs.

- **What is affected:** the attention cache and the recurrent state that a prompt leaves behind
  are slightly different from the exact ones, and everything generated afterwards starts from
  them. Generation itself always uses the weights of the model file as they are, and the last
  tokens of a prompt (up to 16) are processed exactly.
- **How much, against llama.cpp** (Q8_K_XL): after a 2.3K-token prompt the logits differ by
  8.8% RMS (KL divergence 0.02); at full precision the same comparison gives 0.2% (KL 0.0002).
  After a 40K-token prompt: 2.2% against 0.2%.
- **How much, against full precision:** over 128 teacher-forced steps after the 2.3K-token
  prompt, the mean KL divergence from v0.2.0 was 0.0017 (largest 0.07) and the most likely token
  changed in one step. At full precision this version differs from v0.2.0 by 0.000003, in no
  step.
- **What it does to the text:** after the 2.3K-token prompt the first 48 greedy tokens were
  llama.cpp's. After the 40K-token prompt the text parted from llama.cpp's after 9 tokens, where
  full precision gave the same 64 tokens. So expect a different continuation on long prompts;
  whether it is a worse one was not measured.
- **It is less repeatable:** the same conversation gives slightly different logits depending on
  how much of it was already cached. An extended prompt and an edited one differed from a fresh
  evaluation by 1.6% and 1.9% RMS (the most likely token was the same); at full precision they
  are identical and 0.04% apart.
- **To turn it off** start the server with `--low-mem` (or set `QW_LOW_MEM=1`): prompts run at
  full precision at the speed of v0.2.0 and the server takes 24 GB less memory. Macs with less
  than 80 GB always run this way.

## Limitations in detail

- One model architecture, one request at a time. Text and images only: video parts return 400.
- Images must be sent inline (base64); remote URLs are refused. EXIF rotation is not applied.
  Large settings of `--image-max-tokens` are slow to encode (5 s for 4,000 tokens).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- The engine holds one conversation. The recurrent layers of this model cannot be rewound, so an
  edit inside a conversation re-processes from the nearest earlier snapshot (one about every 8K
  tokens, and one near the end of each prompt).
- Output follows llama.cpp closely but not bit for bit: logits differ by 0.05–1% RMS at full
  precision (`--low-mem`) and by 2–9% with the default
  [8-bit prompt processing](#8-bit-prompt-processing).
- Not done: an 8-bit attention cache for long contexts, and cheap multi-token passes for the
  K-quant and ternary formats.

## How it works

The model (GGUF architecture `qwen35`) has 64 blocks. Every fourth is full attention; the other
48 are gated delta-net layers that carry a 128x128 state per head instead of a KV cache. A 65th
block is the model's own next-token-prediction ("MTP") draft head.

- **Prompt processing** is compute-bound and runs on the Metal Performance Primitives matrix
  multiply, in one of two ways.
  - *8 bits (default on Macs with 80 GB or more).* At load every matrix of the 64 blocks gets a
    second copy: each row is rotated by two passes of a 128-wide Hadamard transform with random
    signs, which spreads large weights over their neighbours, and rounded to 8-bit integers with
    its own scale. For a batch, the inputs of each multiply are rotated and rounded the same
    way, with a scale per token, and the product is the int8 × int8 → int32 multiply that Metal 4.1
    added. Norms, the activation function, attention and the delta-net recurrence stay in
    floating point. The copies take 24 GB and about 19 s to make at start-up.
  - *Full precision (`--low-mem`, and always below 80 GB).* FP16 weights, expanded from the
    packed weights one layer at a time into a scratch buffer, as in v0.2.0.

  In both, the FFN down-projection is split into four slices along its 17,408-wide inner
  dimension, and the delta-net recurrence, which is sequential in the tokens, runs with eight
  state columns per SIMD group, all held in registers. The last tokens of a prompt (up to 16
  with the 8-bit path, up to 48 otherwise) go through generation passes instead of a batch.
- **Generation** is memory-bandwidth-bound: every token reads all the weights, about 58 ms for
  the 30 GB of the 8-bit files. A pass evaluates the new token plus up to 15 drafted ones.
  `append()` only uses a drafted row when the caller's token equals the draft, so sampling is
  untouched. Delta-net states are committed only for accepted tokens: the next pass first
  replays them from the saved per-token inputs.
- **Two kernels for a pass.** The mat-vec kernel applies each weight to the input vectors of all
  tokens of the pass while reading it once; an extra token costs 3–9 ms. Matrices stored as
  plain 8-bit or plain 4-bit rows are laid out in tiles of 32 weights by 64 rows, and a second
  kernel hands those tiles to the matrix multiply primitive together with the 16-bit inputs of
  8 or 16 tokens. The primitive reads 8-bit and packed 4-bit integer tensors as they are stored,
  so nothing is decoded, and an extra token is almost free. The start-up measurement picks the cheaper kernel for
  each pass size. The 5-bit, codebook and sub-scaled 8-bit rows of the
  K-quant files are not tiled by default; `QW_TILE_ALL=1` tiles them too, which makes every pass
  of the Q4_K_M file cost 52–68 ms. That is slower for passes of up to four tokens and faster
  above, and paid off only on very predictable text (70 against 67 tok/s in one test), so it is
  off.
- **Drafts come from two places.** The model's draft block proposes the next tokens one after
  the other, up to `--draft N` of them (3 at most when a pass of 8 tokens costs over 10% more
  than one of 4, as with the Q4_K_M and ternary files). The engine also keeps a hash of every
  4 consecutive tokens of the context: when the text being generated repeats an earlier stretch,
  the tokens that followed there are added to the pass, after the draft block's own or, once a
  long copy is under way, instead of them, up to 15 tokens. `QW_LOOKUP=0` turns the copying off.
- **Weight formats.** Every matrix is kept in one of a few row formats that the generation kernel
  reads in place (FP16, two 8-bit layouts, 5-bit, 4-bit linear, 4-bit codebook, 2-bit;
  `src/weights.h`) and that prompt processing expands to FP16 per layer. A pass over the Q4_K_M file reads 18 GB instead of
  30 GB, the ternary file 7 GB.
- **In the mat-vec kernel**, passes with more than one token multiply in 16-bit floats, eight
  products per sum, and accumulate in 32-bit: that took the cost of an extra token down from
  6–10 ms without a measurable change in the logits. The largest activation seen feeding those
  products was about 400, far from the 16-bit limit. Single-token passes multiply in 32-bit,
  which is as fast there.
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
- **Multi-token passes through the floating-point matrix primitive**, on weight tiles decoded
  into threadgroup memory: twice the cost per extra token of the plain kernel. Multiplying the
  stored 8-bit tiles directly later made the same idea work for 8-bit and plain 4-bit rows.
- **Relaxed-precision matrix multiplies** (the `relaxed_precision` flag of the primitive): no
  change in speed or in the logits on this GPU, in either direction.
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

- **Engine at full precision** (v0.2.0, and `--low-mem` now): for the Q8_K_XL file, logits
  compared against llama.cpp at 52, 2.3K, 13.8K and 40K tokens: greedy continuations are
  identical (48–128 tokens each) and logits differ by about 0.2–0.3% RMS. All four files were
  also compared at 2.3K, 40K and 100K tokens on a chat prompt (128–160 greedy tokens): logits
  differ by 0.05–0.5% RMS, about 1% for Q4_K_M, and the continuations are identical except for
  Q4_K_M at 40K, which diverged after 59 tokens. That divergence was not investigated further.
- **This version** (Q8_K_XL unless noted), against llama.cpp and against v0.2.0:

  | | `--low-mem` | default (8-bit prompts) |
  |---|---|---|
  | 2.3K tokens, logits vs llama.cpp | 0.22% RMS, KL 0.0002 | 8.8% RMS, KL 0.02 |
  | 2.3K tokens, greedy tokens as llama.cpp | 48 of 48 | 48 of 48 |
  | 40K tokens, logits vs llama.cpp | 0.2% RMS | 2.2% RMS, KL 0.00003 |
  | 40K tokens, greedy tokens as llama.cpp | 64 of 64 | 9 of 64 |
  | 128 teacher-forced steps vs v0.2.0, mean KL (largest) | 0.000003 (0.0002) | 0.0017 (0.07) |
  | ... steps where the most likely token changed | 0 | 1 |
  | Ternary file, 64 steps vs v0.2.0, mean KL | 0.00002 | 0.0002 |

  The first column confirms that the full-precision path still computes what v0.2.0 did.
- **Drafting:** with and without it the logits differ by a mean KL of 1.6e-6 over 128
  teacher-forced steps; in v0.2.0 they were bit-identical (single- and multi-token passes may
  now run in different kernels).
- **Image encoder:** against llama.cpp (`libmtmd`) on the same pixels, output embeddings differ by
  0.1% RMS for a 12-token image and 2–3% for 160–300 tokens. llama.cpp's own GPU and CPU
  backends differ by 3% on the 300-token image: a few tokens of this encoder carry very large
  activations and are sensitive to rounding. The four encoder files give the same result.
- **Image prompts:** on the Q4_K_M file, a 321-token prompt with one image and a 485-token
  prompt with two images of different shapes give the same greedy continuation as llama.cpp
  (48 and 32 tokens). Logits differ by 0.9% and 1.7% RMS when both run on llama.cpp's
  embeddings, which isolates the position handling, and by 2.8% and 4.4% with this encoder. A
  deliberately wrong image grid gives 16%.
- **Prompt cache:** at full precision, bit-identical logits against fresh evaluation for a
  repeated prompt, an extended prompt and a deep edit, and 0.04% RMS for an edited tail
  (`build/qw-test … --cachetest --low-mem`). With 8-bit prompts the extended and the edited
  prompt differ from a fresh evaluation by 1.6% and 1.9% RMS, with the same most likely token:
  cached and new parts of a prompt may have gone through different arithmetic.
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
./build/qw-test models/Qwen3.8-27B-UD-Q8_K_XL.gguf ref/data/p_med.tok --ref ref/data/p_med.ref --greedy 48 --low-mem
```

Options go after the token file. `--low-mem` selects full-precision prompt processing as in the
server; `--tf-dump FILE` / `--tf-ref FILE` write and compare teacher-forced logits between two
builds.
