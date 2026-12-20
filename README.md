# qwen38-27B-metal

A single-model inference server for [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
on Apple silicon, with an OpenAI-compatible API and image input.
It is written from scratch for this one model and for Metal: it does not link llama.cpp or ggml.

On the machine it was built on (M5 Max, 128 GB) it processes prompts at 550–1,830 tokens per
second and generates at 29–70 tokens per second, depending on the model file, the context length
and the text. On the same files llama.cpp does 360–720 and 12–47.

> **Experimental.** It runs one model architecture only, and has only ever been run on one
> machine, an M5 Max. Other Apple silicon Macs should work but are untested, and the kernels are
> tuned for that GPU.

## Requirements

- An Apple silicon Mac with macOS 27 or later: the kernels are built for Metal 4.1, which older
  systems do not have.
- Xcode command-line tools (`clang++`, `make`) and `python3`.
- Memory: 33–54 GB depending on the model file on a Mac with 80 GB or more, 11–32 GB on smaller
  Macs and with `--low-mem`, plus the context cache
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
              --mtp-model models/Qwen3.8-27B-mtp-Q4_0.gguf \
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
| `--draft N` | 6 | Tokens the model's draft block may guess per generation pass (0–15; no more than 3 are used with files whose longer passes are costly, such as Q4_K_M). A copy of earlier context can extend a pass to 15 tokens for any N above 0. Guesses are verified, so they change the speed, not the text; 0 turns drafting off |
| `--low-mem` | off | Process prompts at full precision instead of [in 8 bits](docs/design.md#8-bit-prompt-processing): 24 GB less memory, output closer to llama.cpp's, prompts about half as fast. Macs with less than 80 GB always run this way |
| `--ctx N` | 262144 | Context limit in tokens |
| `--batch N` | 4096 | Prompt-processing batch size |
| `--host`, `--port` | 127.0.0.1, 8080 | Listen address |
| `--alias`, `--api-key`, `--verbose` | | Model id in the API, required bearer token, engine logging |
| `--keep-warm S`, `--keep-wired S` | 600, 1800 | Keep the GPU awake / its memory wired after a request |

Thinking is on by default, so a short `max_tokens` can be used up before any answer text.
`"enable_thinking": false` (or `"reasoning_effort": "none"`) turns it off; `reasoning_effort`
accepts `low` … `xhigh`.

## Speed

Measured on an M5 Max against llama.cpp on the same file: a chat prompt of source code of the
given length, then 160 tokens of greedy generation. Expect less on smaller chips, and 10–20%
variation with how warm the machine is. [docs/design.md](docs/design.md) has the method, the
comparison with earlier versions and what sets these numbers.

Prompt processing, by prompt length in tokens:

| File | 2.3K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **1,810 tok/s** | 720 tok/s | **1,150 tok/s** | 543 tok/s | **576 tok/s** | 383 tok/s |
| `Uncensored-Q8_0` | **1,820 tok/s** | 723 tok/s | **1,150 tok/s** | 548 tok/s | **561 tok/s** | 388 tok/s |
| `UD-Q4_K_M` | **1,830 tok/s** | 669 tok/s | **1,140 tok/s** | 509 tok/s | **549 tok/s** | 361 tok/s |
| `Ternary-Bonsai-Q2_0-mtp` | **1,820 tok/s** | 697 tok/s | **1,150 tok/s** | 552 tok/s | **551 tok/s** | 376 tok/s |

Generation after that prompt (range over two requests):

| File | 2.3K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **36–47 tok/s** | 17 tok/s | **38–56 tok/s** | 14 tok/s | **29–42 tok/s** | 12 tok/s |
| `Uncensored-Q8_0` | **41–42 tok/s** | 19 tok/s | **57–60 tok/s** | 15 tok/s | **31–44 tok/s** | 12 tok/s |
| `UD-Q4_K_M` | **53–57 tok/s** | 30 tok/s | **41–51 tok/s** | 21–22 tok/s | **30–34 tok/s** | 15 tok/s |
| `Ternary-Bonsai-Q2_0-mtp` | **68 tok/s** | 47 tok/s | **51–70 tok/s** | 29–30 tok/s | **33–48 tok/s** | 19 tok/s |

- **Prompt processing is 1.5–2.7x llama.cpp** and the same for every file. On Macs with 80 GB or
  more it runs in 8 bits, which is not exact; `--low-mem` selects full precision at about half
  the speed ([details](docs/design.md#8-bit-prompt-processing)).
- **Generation is 2–4x llama.cpp on the 8-bit files and 1.5–2.5x on the other two.** Each pass
  evaluates the new token plus guesses for the ones after it, and the gain comes from guesses
  being accepted, so it varies with the text. With `--draft 0` the four files generate at a
  steady 17, 18, 27 and 54 tok/s at short context.
- **Copying is fastest:** text that repeats a stretch of the context comes back at about 200
  tok/s with the 8-bit files and 100 with the other two.
- **Follow-up turns:** adding 30–150 tokens to a cached conversation takes 0.11–0.18 s before the
  first token (0.15–0.39 s with `--low-mem`). Sending the same prompt again takes a millisecond.

## Limitations

- One model architecture, one conversation, one request at a time.
- Text and images only; images must be sent inline (base64).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- An edit inside a long conversation re-processes from the nearest earlier snapshot.
- Output is close to llama.cpp's but not bit for bit, and prompts are processed in 8 bits by
  default, which is not exact (`--low-mem` selects full precision).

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
