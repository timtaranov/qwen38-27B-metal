#!/bin/sh
# Builds tests/tok_test and compares qw::Tokenizer against llama.cpp's llama-tokenize (ids must be identical).
#
#   tests/tok_compare.sh [extra tok_compare.py arguments, e.g. --random 20000 --seed 7]
#
# Environment overrides:
#   LLAMA_DIR   llama.cpp checkout with build/bin/llama-tokenize   (default: ../llama.cpp)
#   REF_MODEL   GGUF that llama.cpp can load (only the vocabulary is used)  (default: $QWEN_MODEL, else the
#               first Qwen3.8-27B-*.gguf found in ./models or next to this folder)
#   MODEL       GGUF for our tokenizer                              (default: $REF_MODEL)
#   TOK_BUILD   where to put the test binary                        (default: tests/tok_build)
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$ROOT/../llama.cpp}"
if [ -z "${REF_MODEL:-}" ]; then
    for cand in "${QWEN_MODEL:-}" "$ROOT"/models/Qwen3.8-27B-*.gguf "$ROOT"/../Qwen3.8-27B-*.gguf; do
        if [ -n "$cand" ] && [ -f "$cand" ]; then REF_MODEL="$cand"; break; fi
    done
fi
if [ -z "${REF_MODEL:-}" ]; then
    echo "no model file found: set QWEN_MODEL (or REF_MODEL) to a Qwen3.8-27B GGUF file" >&2
    exit 1
fi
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
