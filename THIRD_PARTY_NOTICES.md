# Third-party notices

This project is MIT-licensed (see `LICENSE`). It includes or derives from the following
third-party work, all under the MIT license.

| Component | Where | Copyright | License text |
|---|---|---|---|
| cpp-httplib | `vendor/cpp-httplib/` | (c) 2017 yhirose | `vendor/cpp-httplib/LICENSE` |
| JSON for Modern C++ 3.12.0 | `vendor/nlohmann/` | (c) 2013-2025 Niels Lohmann | `vendor/nlohmann/LICENSE.MIT` |
| ggml / llama.cpp | `src/quant_tables.h` | (c) 2023-2026 The ggml authors | below |

## ggml / llama.cpp

The codebook tables of the GGUF IQ3_S and IQ4 weight formats in `src/quant_tables.h` are generated
by `tools/gen_quant_tables.py` from `ggml/src/ggml-common.h` of llama.cpp. The readers for the
GGUF weight formats in `src/weights.h` and `src/kernels.metal`, and the handling of
Hadamard-folded weights (`prism.hadamard` metadata), were written for this project but follow the
format definitions and behaviour of llama.cpp. The small test prompts in `ref/data/` quote
llama.cpp's README. No other llama.cpp or ggml code is used; `ref/tools/ref_logits.cpp` links
llama.cpp only as an external reference for validation and is not part of the server.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
