#!/bin/sh
# Builds tests/tok_test and compares qw::Tokenizer against llama.cpp's llama-tokenize (ids must be identical).
#
#   tests/tok_compare.sh [extra tok_compare.py arguments, e.g. --random 20000 --seed 7]
#
# Environment overrides:
#   LLAMA_DIR   llama.cpp checkout with build/bin/llama-tokenize   (default: ../llama.cpp)
#   REF_MODEL   GGUF that llama.cpp can load (vocab only)           (default: ../Qwen3.8-27B-UD-Q8_K_XL.gguf)
#   MODEL       GGUF for our tokenizer                              (default: $REF_MODEL)
#   TOK_BUILD   where to put the test binary                        (default: tests/tok_build)
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$ROOT/../llama.cpp}"
REF_MODEL="${REF_MODEL:-$ROOT/../Qwen3.8-27B-UD-Q8_K_XL.gguf}"
MODEL="${MODEL:-$REF_MODEL}"
TOK_BUILD="${TOK_BUILD:-$ROOT/tests/tok_build}"

mkdir -p "$TOK_BUILD"
clang++ -std=c++17 -O2 -Wall -Wextra -o "$TOK_BUILD/tok_test" \
    "$ROOT/tests/tok_test.cpp" "$ROOT/src/tokenizer.cpp" "$ROOT/src/gguf.cpp"

"$TOK_BUILD/tok_test" "$MODEL" info

exec python3 "$ROOT/tests/tok_compare.py" \
    --tok-test "$TOK_BUILD/tok_test" \
    --ref-bin "$LLAMA_DIR/build/bin/llama-tokenize" \
    --ref-model "$REF_MODEL" \
    --model "$MODEL" \
    --llama-src "$LLAMA_DIR" \
    "$@"
