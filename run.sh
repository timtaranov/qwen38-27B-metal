#!/bin/sh
# Build (if needed) and start the Qwen3.8-27B server on http://127.0.0.1:8080
cd "$(dirname "$0")" || exit 1
make qwen-server >/dev/null || exit 1
exec ./qwen-server "$@"
