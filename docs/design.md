# Design, measurements and validation

Background for [README.md](../README.md): what limits the speed, how the engine works, where the
code is, and how it was checked against llama.cpp. All numbers are from one machine, an M5 Max
with 128 GB.

## Measurements

The tables in the README were measured on 2026-12-23 through the chat API (`reasoning_effort: low`,
greedy): llama.cpp source code of the given length with one of two requests (write a function in the
same style; list the first ten functions), 256 tokens each, one server after the other. At 2.3K tokens
the two requests were run twice, at 40K and 100K once. A prompt range covers every prompt of that length
that was evaluated whole. llama.cpp is build `f863e4313`, `llama-server`, all layers on the GPU: with
`--spec-type draft-mtp` measured on the same day up to 40K tokens; without drafting (the brackets, the
upper prompt speeds and all of 100K) measured on 2026-12-20 on prompts of the same kind and length with 160
tokens. Drafting costs llama.cpp up to 18% of its prompt speed. To spare the machine this version ran 100K
tokens only with the two `UD` files.

**Against v0.3.0**, generation over eight requests (1.1K, 2.3K, 5K and 9K tokens of context, 256 tokens each,
harmonic mean), then the README's requests, whose generation figures are one run each for v0.3.0:

| File | Eight requests | 2.3K context | 40K context | 40K prompt |
|---|---|---|---|---|
| `UD-Q8_K_XL`, v0.3.0 | 47.7 tok/s | 48–50 tok/s | 51–52 tok/s | 1,150 tok/s |
| `UD-Q8_K_XL` | 51.8 tok/s | 48–51 tok/s | 50–51 tok/s | 1,210–1,250 tok/s |
| `UD-Q4_K_M`, v0.3.0 | 55.4 tok/s | 49–56 tok/s | 47–49 tok/s | 1,160 tok/s |
| `UD-Q4_K_M` | 63.4 tok/s | 57–60 tok/s | 56–63 tok/s | 1,360–1,390 tok/s |

So generation is about 9% faster with Q8_K_XL and 14% with Q4_K_M, though on single requests the gain can
disappear in the variation of what gets accepted. Uncensored-Q8_0 gained 7% in one test of 400 tokens, the
ternary file nothing.

**Modes**, `UD-Q8_K_XL`, one run each:

| | Prompt, 2.3K / 40K tokens | Generation, 2.3K | Generation, 40K |
|---|---|---|---|
| default | 1,740–1,960 / 1,210–1,250 tok/s | 48–51 tok/s | 50–51 tok/s |
| `--low-mem` | 1,640–1,650 / 1,290 tok/s | 48–52 tok/s | 54–55 tok/s |
| `--precise` | 1,020–1,030 / 730 tok/s | 49–52 tok/s | 55–56 tok/s |
| `--kv8` | 1,950–1,960 / 1,420 tok/s | 48–51 tok/s | 54–59 tok/s |

- **How far to trust single figures:** they move by 10–20% with the text and with how warm the machine is.
  Prompt speed does not depend on the file, yet the 40K prompts ranged from 1,210 to 1,390 tok/s over the
  runs of the default mode.
- **`--kv8`** halves the attention cache. Against the default-mode runs of all files, 40K-token prompts were
  2–18% faster (1,420 against 1,210–1,390 tok/s) and the 100K-token prompt 4–19% (956 against 800–920, one run);
  at 2.3K tokens there is no difference, and generation is not measurably faster.
- **`--gen8`** (Q8_K_XL) brings a pass from 53–59 to 52–57 ms.
- **Copying.** Asked to print the first 40 lines of the 2.3K-token file back (300 tokens), Q8_K_XL,
  Uncensored-Q8_0, Q4_K_M and the ternary file ran at 340, 370, 230 and 120 tok/s (v0.3.0 on a similar
  request: 199, 213, 97 and 113), at 40K tokens 260, 300, 210 and 100.
- **Short prompts and follow-up turns** (Q8_K_XL): adding 27 and 131 tokens to a cached 2.1K-token
  conversation takes 0.09 and 0.17 s before the first token. Fresh prompts of 53, 213 and 549 tokens take 0.18,
  0.19 and 0.33 s. With `--low-mem` a batch takes at least 0.4 s, since the 8-bit weights of every layer are made
  for each one; up to 32 new tokens need no batch.
- **A second request that changes the end of a prompt shorter than about 4K tokens re-processes
  the whole prompt** (2.3K tokens: 1.2 s), because no snapshot lies before the change; at 40K tokens it
  re-processed 5K (4.4 s). llama.cpp re-processes about 500 tokens there. An ordinary next turn is not
  affected.
- **macOS 27 is required in every mode,** `--precise` included: all kernels are compiled as
  Metal 4.1. v0.2.0 is the last version that runs on macOS 26.

What sets these numbers:

- **A generation pass reads every weight once**, so its time follows the size of the weights:
  49–53 ms for the 8-bit files, 37 ms for Q4_K_M, 18 ms for the ternary file.
- **What an extra token in a pass costs depends on the file.** All but the ternary file go
  through the matrix multiply primitive (see below). For 1 / 2 / 4 / 8 / 16 / 32 tokens a pass takes
  53 / 54 / 57 / 58 / 59 / 70 ms with Q8_K_XL, 49 / 50 / 50 / 51 / 52 / 63–66 with Uncensored-Q8_0 and
  37 / 50 / 50 / 50 / 52–60 / 62–85 with Q4_K_M. The ternary file uses the older kernel, where an extra token costs
  4–9 ms: 18 / 22 / 31 / 59 / 147 / 280 ms. That is why drafting more than doubles the speed of the other
  files and adds less to this one. At startup the engine measures passes of 1, 2, 4, 8, 9, 16, 17, 24, 25 and 32
  tokens and one run of the draft block (`--verbose` prints them) and from that sets how
  confident a draft must be to be worth adding.
- **Attention over the cache is the same work for every file** and grows with the context, so
  the files move closer together at 100K tokens.
- **The GPU slows under sustained load**, from about 59 to 48 TFLOPS within seconds, which is
  part of why long prompts are slower per token, in both programs.
- Through the API with the model's default sampling (temperature 1) the Q8_K_XL file generated
  at 30–47 tok/s, and the ternary file at 49 tok/s on one short request (v0.3.0).

## Model files and memory

The weights are read in the bit width they are stored in, so lower-bit files use less memory
and generate faster. Process footprint after a 2.3K-token request:

| File | Size on disk | Default, 80 GB Macs and up | `--low-mem`, and smaller Macs |
|---|---|---|---|
| `Qwen3.8-27B-UD-Q8_K_XL.gguf` | 31.5 GB | 56 GB | 34 GB |
| `Qwen3.8-27B-Uncensored-Q8_0.gguf` | 29 GB | 52 GB | 30 GB |
| `Qwen3.8-27B-UD-Q4_K_M.gguf` | 16.6 GB | 42 GB | 19 GB |
| `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` | 7.9 GB | 33 GB | 11 GB |

- The difference between the two columns is the 8-bit copy of the weights used for prompts
  ("8-bit prompt processing" below); it has the same size whatever the model file.
- Memory grows with the conversation: 70 KB per token of context (4.5 GB at 40K tokens, 9 GB
  measured at 100K) and 0.16 GB for each of up to 12 prompt-cache
  snapshots. `--kv8` halves the first.
- Conversations set aside for other requests take the same again, up to an eighth of the machine's memory
  and at most 16 GB, or 4 GB with `--low-mem`. `--kv-sessions 1` turns them off.
- Hadamard-folded files (`prism.hadamard` metadata, as in the Ternary-Bonsai files) are
  supported.
- Generation is fastest with a file that contains the model's draft block. A file without one,
  such as `Ternary-Bonsai-2.5-27B-Q2_0.gguf`, generates without drafting unless `--mtp-model`
  names a file that has one.
- Start-up takes about 9 seconds with Q8_K_XL when macOS still has the file in memory (loading the weights,
  making their 8-bit copies, building GPU kernels and timing them), longer the first time.

## Output and the prompt cache

- **Generation uses the file's weights, unmodified.** Drafting does not change which token is
  most likely, but its logits are no longer bit-identical to undrafted ones: a pass of several
  tokens may run in a different kernel from a pass of one. Over 128 teacher-forced steps the two
  differed by a mean KL of 1.6e-6 (Q8_K_XL).
- **Prompts are processed in 8 bits by default**, which is not exact; see "8-bit prompt
  processing" below.
- **Prompt cache.** The engine reuses the longest matching prefix of the current conversation or of
  one it has set aside. When a request shares less than half of the current conversation, that one (if it has at
  least 256 tokens) is copied aside, with its snapshots, up to `--kv-sessions` in all and within the memory
  limit, least recently used dropped first. Returning to a 13.8K-token conversation took 0.02–0.06 s.
  The recurrent layers of this model cannot be rewound, so reuse works from snapshots: one per
  prompt end, one 8 tokens before it (the chat template rewrites the last tokens of a prompt on
  the next turn), and one about every 4K tokens of the first 16K of a long prompt, every 8K after that. An edit deep inside a long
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

Prompts are processed with a second copy of the weights rounded to 8 bits (kept in memory on Macs with
80 GB or more, made layer by layer with `--low-mem` and on smaller ones, with identical results), and with
activations rounded to 8 bits too ("How it works" has the mechanics). It is on
by default; this is what it costs.

- **What is affected:** the attention cache and the recurrent state that a prompt leaves behind
  are slightly different from the exact ones, and everything generated afterwards starts from
  them. Generation itself always uses the weights of the model file as they are, and the last
  tokens of a prompt (up to 32) are processed exactly.
- **How much, against llama.cpp**: after a 2.3K-token prompt the logits differ by 3.8% RMS with Q8_K_XL, 4.7%
  with Uncensored-Q8_0, 10.9% with Q4_K_M and 1.8% with the ternary file (KL divergence below 0.007); at full
  precision by 0.1–0.8%. After 13.8K and 40K tokens (Q8_K_XL): 3.2% and 3.9% against 0.35% and 0.3%.
- **How much, over longer text:** mean KL divergence from v0.3.0 at full precision over 128
  teacher-forced steps (Q8_K_XL), and in brackets the steps in which the most likely token changed:

  | | after 2.3K tokens | after 13.8K tokens |
  |---|---|---|
  | default, `--low-mem` | 0.0016 (2) | 0.0015 (2) |
  | `--kv8` | 0.0040 (3) | 0.0012 (2) |
  | `--precise` | 0.00001 (0) | 0.00001 (0) |
  | `--precise --kv8` | 0.0005 (0) | 0.0006 (1) |
  | `--precise --gen8` | 0.0015 (0) | not run |
  | v0.3.0 default | 0.0016 (1) | 0.0021 (3) |

  With Q4_K_M after 2.3K tokens the default gives 0.0045 (1), v0.3.0 gave 0.0021 (1), `--precise` 0.00002 (0).
- **What it does to the text:** the greedy text parts from llama.cpp's early on most prompts: after 3–9
  tokens in the runs with the 8-bit and Q4_K_M files, not within 48 tokens with the ternary file. At full
  precision the first 48 tokens were llama.cpp's in every run. So expect a different continuation;
  whether it is a worse one was not measured.
- **It is less repeatable:** the same conversation gives slightly different logits depending on
  how much of it was already cached. An extended prompt and an edited one differed from a fresh
  evaluation by 2.0% and 2.6% RMS (Q4_K_M with `--kv8`; the most likely token was the same); at full
  precision by 0.1%.
- **To turn it off** start the server with `--precise`: prompts run at about half the speed and the server
  takes 24 GB less memory. Up to v0.3.0 that was what `--low-mem` did.

## Limitations in detail

- One model architecture, one request at a time. Text and images only: video parts return 400.
- Images must be sent inline (base64); remote URLs are refused. EXIF rotation is not applied.
  Large settings of `--image-max-tokens` are slow to encode (5 s for 4,000 tokens).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- The recurrent layers of this model cannot be rewound, so an edit inside a conversation re-processes from
  the nearest earlier snapshot (one every 4–8K tokens, and one near the end of each prompt).
- Output follows llama.cpp closely but not bit for bit: logits differ by 0.05–1% RMS at full
  precision (`--precise`) and by 2–11% with the default
  [8-bit prompt processing](#8-bit-prompt-processing).
- Not done: cheap multi-token passes for the ternary format.

## How it works

The model (GGUF architecture `qwen35`) has 64 blocks. Every fourth is full attention; the other
48 are gated delta-net layers that carry a 128x128 state per head instead of a KV cache. A 65th
block is the model's own next-token-prediction ("MTP") draft head.

- **Prompt processing** is compute-bound and runs on the Metal Performance Primitives matrix
  multiply, in one of two ways.
  - *8 bits (default).* At load, or with `--low-mem` right before each use, every matrix of the 64 blocks gets a
    second copy: each row is rotated by two passes of a 128-wide Hadamard transform with random
    signs, which spreads large weights over their neighbours, and rounded to 8-bit integers with
    its own scale. For a batch, the inputs of each multiply are rotated and rounded the same
    way, with a scale per token, and the product is the int8 × int8 → int32 multiply that Metal 4.1
    added. Norms, the activation function, attention and the delta-net recurrence stay in
    floating point; with `--kv8` attention multiplies 8-bit queries, keys and values. The copies take 24 GB
    and are made on the GPU (`k_xhad`), except for Hadamard-folded files.
  - *Full precision (`--precise`, and `--low-mem` with Hadamard-folded files).* FP16 weights, expanded from the
    packed weights one layer at a time into a scratch buffer, as in v0.2.0.

  In both, the FFN down-projection is split into four slices along its 17,408-wide inner
  dimension. The delta-net recurrence is sequential in the tokens; it is evaluated in chunks of 32 tokens, whose
  updates are combined into matrix products (`k_gdn_wy`, `k_gdn_scan`; `QW_GDN_CHUNK=0` turns that off), and token by
  token for what is left over. Attention serves the six query heads of ten tokens at a time. The last tokens of a
  prompt (up to 32 with the 8-bit path, up to 96 otherwise) go through generation passes instead of a batch.
- **Generation** is memory-bandwidth-bound: every token reads all the weights, 49–53 ms for
  the 30 GB of the 8-bit files. A pass evaluates the new token plus up to 31 drafted ones.
  Kernels that do not depend on each other overlap, with barriers between those that do (`QW_SERIAL=1`
  turns that off).
  `append()` only uses a drafted row when the caller's token equals the draft, so sampling is
  untouched. Delta-net states are committed only for accepted tokens: the next pass first
  replays them from the saved per-token inputs.
- **Two kernels for a pass.** The mat-vec kernel applies each weight to the input vectors of all
  tokens of the pass while reading it once; an extra token costs 3–9 ms. All formats but
  the ternary one are laid out in tiles of 64 rows, and a second kernel hands those tiles to the matrix
  multiply primitive together with the 16-bit inputs of 8, 16, 24 or 32 tokens. The primitive reads 8-bit
  and packed 4-bit integers as they are stored; Q5_K, Q6_K and codebook tiles are first unpacked to
  16-bit floats in threadgroup memory. Q4_K, Q5_K and Q6_K rows keep the two-level scales of the file (4.6, 5.6
  and 6.6 bits per weight). An extra token is almost free. The start-up measurement picks the cheaper kernel
  for each pass size, and single tokens have a kernel of their own for each tiled format (`d_mv1_*`).
- **Drafts come from two places.** The model's draft block proposes the next tokens one after
  the other, up to `--draft N` of them (3 at most when a pass of 8 tokens costs over 10% more
  than one of 4, as with the ternary file). The engine also keeps a hash of every
  4 consecutive tokens of the context: when the text being generated repeats an earlier stretch,
  the tokens that followed there are added to the pass, after the draft block's own or, once a
  long copy is under way, instead of them, up to 31 tokens. `QW_LOOKUP=0` turns the copying off.
- **Weight formats.** Every matrix is kept in one of a few row formats that the generation kernel
  reads in place (FP16, two 8-bit layouts, 5-bit, 4-bit linear, 4-bit codebook, 2-bit;
  `src/weights.h`) and that prompt processing expands to FP16 per layer. A pass over the Q4_K_M file reads about 17 GB instead of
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

`QW_SERIAL=1` runs the kernels one after the other, `QW_SK_ATTN=0` does not split the attention output matrices.
`QW_PROF=1` prints a per-stage time breakdown (it forces GPU syncs, so totals are inflated);
`--verbose` logs batches and, at exit, how many drafts were accepted. `QW_VPROF=1` gives the
breakdown for the image encoder.

## Validation

- **Engine at full precision** (measured with v0.2.0): for the Q8_K_XL file, logits
  compared against llama.cpp at 52, 2.3K, 13.8K and 40K tokens: greedy continuations are
  identical (48–128 tokens each) and logits differ by about 0.2–0.3% RMS. All four files were
  also compared at 2.3K, 40K and 100K tokens on a chat prompt (128–160 greedy tokens): logits
  differ by 0.05–0.5% RMS, about 1% for Q4_K_M, and the continuations are identical except for
  Q4_K_M at 40K, which diverged after 59 tokens. That divergence was not investigated further.
- **This version** against llama.cpp: RMS difference of the logits (KL divergence) after the prompt, and how many
  of 48 greedy tokens were the same:

  | File, prompt | `--precise` | default (8-bit prompts) |
  |---|---|---|
  | Q8_K_XL, 2.3K tokens | 0.22% (0.00008), 48 | 3.8% (0.007), 4 |
  | Q8_K_XL, 13.8K tokens | 0.35% (0.00009), 48 | 3.2% (0.011), 3 |
  | Q8_K_XL, 40K tokens | 0.30% (0.000002), 48 | 3.9% (0.0006), 9 |
  | Uncensored-Q8_0, 2.3K tokens | 0.33% (0.00004), 48 | 4.7% (0.004), 8 |
  | Q4_K_M, 2.3K tokens | 0.80% (0.00009), 48 | 10.9% (0.006), 8 |
  | Ternary file, 2.3K tokens | 0.12% (0.0000008), 48 | 1.8% (0.0002), 48 |

  `--low-mem` gives the default's figures exactly (full precision's for the ternary file).
- **Overlapping kernels:** without drafts, logits over 64 steps after 13.8K tokens are bit-identical with
  `QW_SERIAL=1`.
- **Several conversations:** going back and forth between four conversations gives the logits and the greedy
  text of a fresh run exactly, also with 8-bit prompts and `--kv8`.
- **Drafting:** with and without it the logits differ by a mean KL of 1.6e-6 over 128
  teacher-forced steps (v0.3.0); in v0.2.0 they were bit-identical (single- and multi-token passes may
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
- **Prompt cache** (`build/qw-test … --cachetest`, Q4_K_M): at full precision, bit-identical logits against
  fresh evaluation for a repeated prompt and a deep edit, and 0.1% RMS for an extended prompt and an edited
  tail. With 8-bit prompts and `--kv8` the last two differ by 2.0% and 2.6%, with the same most likely token:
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
./build/qw-test models/Qwen3.8-27B-UD-Q8_K_XL.gguf ref/data/p_med.tok --ref ref/data/p_med.ref --greedy 48 --precise
```

Options go after the token file. `--precise` selects full-precision prompt processing as in the
server; `--tf-dump FILE` / `--tf-ref FILE` write and compare teacher-forced logits between two
builds.
