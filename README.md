# qwen38-27B-metal

A single-model inference server for [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
on Apple silicon, with an OpenAI-compatible API and image input.
It is written from scratch for this one model and for Metal: it does not link llama.cpp or ggml.

On the machine it was built on (M5 Max, 128 GB) it processes prompts at 800–1,970 tokens per
second and generates at 44–78 tokens per second, depending on the model file, the context length
and the text. On the same files llama.cpp does 360–720 and, drafting with the same block, 31–52.

![Speed on an M5 Max by model file, with llama.cpp in brackets. UD-Q8_K_XL: prompt processing 800–1,960 tok/s (380–720), generation 44–59 (31–36). Uncensored-Q8_0: 1,370–1,960 (540–720), 50–78 (39–43). UD-Q4_K_M: 910–1,970 (360–670), 49–63 (34–51). Ternary-Bonsai-Q2_0-mtp: 1,370–1,950 (540–700), 61–76 (45–52).](docs/speed.png)

*Lowest to highest figure over 2.3K–100K tokens of context, with drafting on both sides. 100K was
run only with the two `UD` files; for the other two, and for llama.cpp's generation, the figures stop
at 40K. The full tables are under [Speed](#speed).*

> **Experimental.** It runs one model architecture only, and has only ever been run on one
> machine, an M5 Max. Other Apple silicon Macs should work but are untested, and the kernels are
> tuned for that GPU.

## Requirements

- An Apple silicon Mac with macOS 27 or later: the kernels are built for Metal 4.1, which older
  systems do not have.
- Xcode command-line tools (`clang++`, `make`) and `python3`.
- Memory: 33–56 GB depending on the model file on a Mac with 80 GB or more, 11–34 GB on smaller
  Macs and with `--low-mem`, plus the context cache and saved conversations
  ([by file](docs/design.md#model-files-and-memory)).
- A GGUF file of Qwen3.8-27B (GGUF architecture `qwen35`).

## Quick start

```sh
git clone https://github.com/timtaranov/qwen38-27B-metal && cd qwen38-27B-metal
make                                              # builds ./qwen-server

mkdir -p models                                   # put these files here, for example
#   Qwen3.8-27B-UD-Q8_K_XL.gguf     the model   (https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
#   Qwen3.8-27B-mmproj-BF16.gguf   its image encoder, 0.9 GB (optional)

./qwen-server --verbose --model models/Qwen3.8-27B-UD-Q8_K_XL.gguf \
              --mmproj models/Qwen3.8-27B-mmproj-BF16.gguf
```

The image encoder is optional: `--mmproj` lets chat requests carry images, sent as base64
`data:` URLs in the usual OpenAI form (see [docs/design.md](docs/design.md#images)); without it
the server is text-only.

```sh
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Hello"}],
  "reasoning_effort": "low", "stream": true}'
```

Any OpenAI-compatible client works with base URL `http://127.0.0.1:8080/v1` and any API key.
[docs/design.md](docs/design.md#running-the-server) lists the endpoints and the other ways to
start the server.

## Model files

Any quantization of the model should load. These four files were tested:

| File | Size on disk |
|---|---|
| `Qwen3.8-27B-UD-Q8_K_XL.gguf` | 31.5 GB |
| `Qwen3.8-27B-Uncensored-Q8_0.gguf` | 29 GB |
| `Qwen3.8-27B-UD-Q4_K_M.gguf` | 16.6 GB |
| `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` | 7.9 GB |

The `UD-*` files come from
[unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF); the other two are a
fine-tune and a ternary version of the same model.

Supported tensor formats: F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q5_0, Q4_0, Q2_0, IQ4_XS,
IQ4_NL, IQ3_S. A file that uses any other format is refused.
[docs/design.md](docs/design.md#model-files-and-memory) has memory use by file and the notes on
Hadamard-folded files and draft blocks.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | see above | Model file |
| `--mtp-model PATH` | none | Take the draft block from this GGUF, for model files without one |
| `--mmproj PATH` | none | Image encoder of the model: accept images in chat requests |
| `--image-max-tokens N` | 2116 | Scale larger images down to N tokens (4–4096); more tokens keep more detail |
| `--image-min-tokens N` | 8 | Scale smaller images up to N tokens |
| `--draft N` | 6 | Tokens the model's draft block may guess per generation pass (0–31; no more than 3 are used with files whose longer passes are costly, such as the ternary one). A copy of earlier context can extend a pass to 31 tokens for any N above 0. Guesses are verified, so they change the speed, not the text; 0 turns drafting off |
| `--low-mem` | off | Make the 8-bit weight copies for prompts layer by layer instead of keeping them: 24 GB less memory, same output, prompts of 2.3K tokens 15–20% slower and very short ones about 0.2 s. Macs with less than 80 GB always run this way. The ternary file runs at full precision then |
| `--precise` | off | Process prompts at full precision instead of [in 8 bits](docs/design.md#8-bit-prompt-processing): output closer to llama.cpp's, 24 GB less memory, prompts about half as fast |
| `--kv8` | off | 8-bit attention cache: half the memory per token of context, less accurate. Long prompts run faster (by 4–19% at 100K tokens); short prompts and generation do not |
| `--gen8` | off | Generate with 8-bit copies of the weights that `UD-Q8_K_XL` stores in 16 bits: passes 3–5% faster, less accurate |
| `--kv-sessions N` | 4 | Conversations kept in memory, the current one included, so that returning to one is fast (1 = only the current one) |
| `--ctx N` | 262144 | Context limit in tokens |
| `--batch N` | 4096 | Prompt-processing batch size |
| `--host`, `--port` | 127.0.0.1, 8080 | Listen address |
| `--alias`, `--api-key`, `--verbose` | | Model id in the API, required bearer token, engine logging |
| `--keep-warm S`, `--keep-wired S` | 600, 1800 | Keep the GPU awake / its memory wired after a request |

Thinking is on by default, so a short `max_tokens` can be used up before any answer text.
`"enable_thinking": false` (or `"reasoning_effort": "none"`) turns it off; `reasoning_effort`
accepts `low` … `xhigh`.

## Speed

Measured on an M5 Max against llama.cpp on the same files, through the chat API: source code of the
given length with one of two requests, then 256 tokens of greedy generation. Expect less on smaller
chips, and 10–20% variation with the text and with how warm the machine is.
[docs/design.md](docs/design.md#measurements) has the method, the comparison with earlier versions and
what sets these numbers.

Prompt processing, by prompt length in tokens:

| File | 2.3K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **1,740–1,960 tok/s** | 590–720 tok/s | **1,210–1,250 tok/s** | 500–540 tok/s | **800–820 tok/s** | 380 tok/s |
| `Uncensored-Q8_0` | **1,760–1,960 tok/s** | 630–720 tok/s | **1,370–1,380 tok/s** | 540–550 tok/s | not run | 390 tok/s |
| `UD-Q4_K_M` | **1,850–1,970 tok/s** | 550–670 tok/s | **1,360–1,390 tok/s** | 500–510 tok/s | **910–920 tok/s** | 360 tok/s |
| `Ternary-Bonsai-Q2_0-mtp` | **1,830–1,950 tok/s** | 610–700 tok/s | **1,370–1,390 tok/s** | 540–550 tok/s | not run | 380 tok/s |

Generation after that prompt (range over the two requests). The llama.cpp column is with its drafting
on (`--spec-type draft-mtp`, which uses the same draft block); its default is in brackets.

| File | 2.3K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **48–51 tok/s** | 34–36 (17) tok/s | **50–51 tok/s** | 31–32 (14) tok/s | **44–59 tok/s** | not run (12) |
| `Uncensored-Q8_0` | **50–60 tok/s** | 40–43 (19) tok/s | **61–78 tok/s** | 39–40 (15) tok/s | not run | not run (12) |
| `UD-Q4_K_M` | **57–60 tok/s** | 44–51 (30) tok/s | **56–63 tok/s** | 34–44 (21–22) tok/s | **49–50 tok/s** | not run (15) |
| `Ternary-Bonsai-Q2_0-mtp` | **71–76 tok/s** | 47–50 (47) tok/s | **61–69 tok/s** | 45–52 (29–30) tok/s | not run | not run (19) |

- **Prompt processing is 2.1–3.6x llama.cpp** and much the same for every file. It runs in 8 bits, which
  is not exact; `--precise` selects full precision at about 1,000 tok/s for short prompts and 730 at 40K
  ([details](docs/design.md#8-bit-prompt-processing)).
- **Generation is 1.2–2x llama.cpp with its drafting on, and 1.5–4.9x its default.** Each pass
  evaluates the new token plus guesses for the ones after it, and the gain comes from guesses being
  accepted, so it varies with the text. With `--draft 0` UD-Q8_K_XL generates at 18 tok/s at short
  context, UD-Q4_K_M at 24–26 and the ternary file at 51, about as llama.cpp does.
- **Copying is fastest:** text that repeats a stretch of the context comes back at 330–370 tok/s with
  the 8-bit files, 230 with UD-Q4_K_M and 120 with the ternary file.
- **Follow-up turns:** adding 30–130 tokens to a cached conversation takes 0.09–0.17 s before the first
  token (0.09–0.4 s with `--low-mem`). Sending the same prompt again takes a few milliseconds, and
  conversations set aside for other requests come back in under 0.1 s.

## Limitations

- One model architecture, one request at a time.
- Text and images only; images must be sent inline (base64).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- An edit inside a long conversation re-processes from the nearest earlier snapshot.
- Conversations set aside take up to an eighth of the Mac's memory, at most 16 GB (4 GB with
  `--low-mem`), on top of the rest; `--kv-sessions 1` turns them off.
- Output is close to llama.cpp's but not bit for bit, and prompts are processed in 8 bits by
  default, which is not exact (`--precise` selects full precision).

[docs/design.md](docs/design.md#limitations-in-detail) has the details and the measurements.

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
