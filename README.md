# qwen38-27B-metal

A single-model inference server for [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
on Apple silicon, with an OpenAI-compatible API and image input.
It is written from scratch for this one model and for Metal: it does not link llama.cpp or ggml.

On the machine it was built on (M5 Max, 128 GB) it processes prompts at 440–980 tokens per second
and generates at 31–72 tokens per second (or up to 2.6x faster than llama.cpp), depending on the model file and context length. On the
same files llama.cpp does 390–750 and 14–46.

> **Experimental.** It runs one model architecture only, and has only ever been run on one
> machine, an M5 Max. Other Apple silicon Macs should work but are untested, and the kernels are
> tuned for that GPU.

## Requirements

- An Apple silicon Mac with macOS 27 (Metal 4.1) for the Neural Accelerator kernels.
- Xcode command-line tools (`clang++`, `make`) and `python3`.
- Memory: roughly 10–33 GB free depending on the model file (plus ~24 GB for persistent INT8 prefill weights on ≥80 GB machines unless `--low-mem` is set), plus the context cache.
- A GGUF file of Qwen3.8-27B (GGUF architecture `qwen35`).

## Quick start

```sh
git clone https://github.com/timtaranov/qwen38-27B-metal && cd qwen38-27B-metal
make                                              # builds ./qwen-server

mkdir -p models                                   # put these files here, for example
#   Qwen3.8-27B-UD-Q4_K_M.gguf     the model   (https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
#   Qwen3.8-27B-mmproj-BF16.gguf   its image encoder, 0.9 GB (optional)

./qwen-server --verbose --model models/Qwen3.8-27B-UD-Q4_K_M.gguf \
              --mmproj models/Qwen3.8-27B-mmproj-BF16.gguf
```

The image encoder is optional: `--mmproj` lets chat requests carry images (see [Images](#images));
without it the server is text-only.

```sh
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Hello"}],
  "reasoning_effort": "low", "stream": true}'
```

Any OpenAI-compatible client works with base URL `http://127.0.0.1:8080/v1` and any API key.

### Images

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

Endpoints: `/v1/chat/completions` (streaming, tools, `reasoning_content`), `/v1/completions`,
`/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/apply-template`. Responses carry a
llama.cpp-style `timings` object. One request runs at a time; others queue.

The server listens on localhost only by default. `--api-key` adds a bearer-token check, but it
is a plain HTTP server meant for local use: put it behind a proxy before exposing it to a network.

`./run.sh [options]` rebuilds if sources changed and then starts the server. Without `--model`
the server looks at `$QWEN_MODEL`, then for `Qwen3.8-27B-UD-Q8_K_XL.gguf` in `./models/` or next
to this folder. Startup takes 2–5 seconds.

## Model files

Any quantization of the model should load. The weights are read in the bit width they are stored
in, so lower-bit files use less memory and generate faster.

| File | Size on disk |
|---|---|
| `Qwen3.8-27B-UD-Q8_K_XL.gguf` | 31.5 GB |
| `Qwen3.8-27B-Uncensored-Q8_0.gguf` | 29 GB |
| `Qwen3.8-27B-UD-Q4_K_M.gguf` | 16.6 GB |
| `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` | 7.9 GB |

These four files were tested. The `UD-*` files come from
[unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF); the other two are a
fine-tune and a ternary version of the same model.

Memory use is about the file size plus 2–5 GB (an estimate from the loaded weights and working
buffers, not a measured process size). It grows with the conversation: 70 KB per token of context
(4.5 GB at 40K tokens) and up to 1.3 GB of prompt-cache snapshots.

- Supported tensor formats: F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q5_0, Q4_0, Q2_0, IQ4_XS,
  IQ4_NL, IQ3_S. A file that uses any other format is refused.
- Hadamard-folded files (`prism.hadamard` metadata, as in the Ternary-Bonsai files) are supported.
- Generation is fastest with a file that contains the model's draft block (see Speed). A file
  without one, such as `Ternary-Bonsai-2.5-27B-Q2_0.gguf`, generates without drafting unless `--mtp-model` names a file that has one.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | see above | Model file |
| `--mtp-model PATH` | none | Take the draft block from this GGUF, for model files without one |
| `--mmproj PATH` | none | Image encoder of the model: accept images in chat requests |
| `--image-max-tokens N` | 2116 | Scale larger images down to N tokens (4–4096); more tokens keep more detail |
| `--image-min-tokens N` | 8 | Scale smaller images up to N tokens |
| `--draft N` | 6 | Max tokens drafted per generation pass (0–15; MTP + 4-gram). Drafts are verified, so the output is the same for any N; 0 turns drafting off |
| `--low-mem` | off | Skip persistent INT8 prefill weights (~24 GB) and fall back to on-the-fly FP16 prefill |
| `--ctx N` | 262144 | Context limit in tokens |
| `--batch N` | 4096 | Prompt-processing batch size |
| `--host`, `--port` | 127.0.0.1, 8080 | Listen address |
| `--alias`, `--api-key`, `--verbose` | | Model id in the API, required bearer token, engine logging |
| `--keep-warm S`, `--keep-wired S` | 600, 1800 | Keep the GPU awake / its memory wired after a request |

Thinking is on by default, so a short `max_tokens` can be used up before any answer text.
`"enable_thinking": false` (or `"reasoning_effort": "none"`) turns it off; `reasoning_effort`
accepts `low` … `xhigh`.

## Speed

Measured on an M5 Max against llama.cpp on the same file: a chat prompt of the given length, then
128–160 tokens of greedy generation. Expect less on smaller chips, and 10–20% variation with how
warm the machine is.

Prompt processing, by prompt length in tokens:

| File | 2.3K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **977 tok/s** | 745 tok/s | **604 tok/s** | 522 tok/s | **449 tok/s** | 403 tok/s |
| `Uncensored-Q8_0` | **980 tok/s** | 746 tok/s | **623 tok/s** | 537 tok/s | **443 tok/s** | 403 tok/s |
| `UD-Q4_K_M` | **983 tok/s** | 697 tok/s | **637 tok/s** | 533 tok/s | **451 tok/s** | 393 tok/s |
| `Ternary-Bonsai-Q2_0-mtp` | **979 tok/s** | 703 tok/s | **638 tok/s** | 542 tok/s | **439 tok/s** | 399 tok/s |

Generation after that prompt:

| File | 2.3K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **41.8 tok/s** | 17.0 tok/s | **35.5 tok/s** | 15.2 tok/s | **30.8 tok/s** | 13.5 tok/s |
| `Uncensored-Q8_0` | **49.0 tok/s** | 18.7 tok/s | **41.6 tok/s** | 16.7 tok/s | **36.6 tok/s** | 14.5 tok/s |
| `UD-Q4_K_M` | **51.2 tok/s** | 29.2 tok/s | **42.5 tok/s** | 24.5 tok/s | **39.2 tok/s** | 19.7 tok/s |
| `Ternary-Bonsai-Q2_0-mtp` | **71.5 tok/s** | 45.8 tok/s | **63.7 tok/s** | 35.2 tok/s | **44.8 tok/s** | 26.1 tok/s |

- **Generation is 1.6–2.6x llama.cpp**, and it varies with the text. Each pass evaluates the new
  token plus up to three tokens guessed by the model's own draft block, and the gain comes from
  guesses being accepted, which happens more on predictable text. With `--draft 0` the four
  files generate at a steady 18, 19, 27 and 52 tok/s at short context.
- **Prompt processing is 1.1–1.4x llama.cpp** and the same for every file. This model is dense,
  so the work is a fixed amount of matrix multiplication that both programs run on the same
  Apple GPU primitive.
- **Follow-up turns:** adding ~100 tokens to a cached conversation takes about 0.35 s before the
  first token. Sending the same prompt again takes a millisecond.

## Limitations

- One model architecture, one request at a time. Text and images only: video parts return 400.
- Images must be sent inline (base64); remote URLs are refused. EXIF rotation is not applied.
  Large settings of `--image-max-tokens` are slow to encode (5 s for 4,000 tokens).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- The engine holds one conversation. The recurrent layers of this model cannot be rewound, so an
  edit deep inside a long conversation re-processes from the nearest earlier snapshot (one about
  every 8K tokens).
- Output follows llama.cpp closely but not bit for bit: logits differ by 0.05–0.5% RMS, about 1%
  for the Q4_K_M file. Greedy continuations were identical to llama.cpp's in 11 of 12 runs; the
  Q4_K_M file at 40K tokens diverged after 59 tokens.
- Not done: an 8-bit attention cache for long contexts, and a cheaper way to evaluate drafted
  tokens (each costs 5–8 ms of GPU arithmetic for every file, so low-bit files gain least).

## More

- [docs/design.md](docs/design.md): measurements in more detail, how the engine works, what was
  tried and dropped, code layout, and how it was validated against llama.cpp.
- Tests, which need a model file for its vocabulary:
  - `sh tests/build_server_mock.sh && python3 tests/server_test.py` runs the API tests against a
    mock engine, with no GPU work.
  - `tests/tok_compare.sh` compares the tokenizer with llama.cpp's and so also needs a built
    llama.cpp checkout (`LLAMA_DIR`).
  - `build/vision-test MMPROJ IMAGE` (built by `make`) runs the image encoder alone and can
    compare its output with a dump made by `ref/tools/ref_mtmd.cpp`, which links llama.cpp.
  - `build/qw-test` (built by `make`) times the engine and compares logits with reference dumps
    made by `ref/tools/ref_logits.cpp`, which links llama.cpp.

## License

MIT, see [LICENSE](LICENSE). Third-party components and data are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model files are not part of this
repository and have their own licenses.
