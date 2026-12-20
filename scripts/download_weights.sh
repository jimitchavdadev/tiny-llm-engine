#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$DIR/weights"

if [ ! -f "$DIR/weights/stories15M.bin" ]; then
  echo "Downloading stories15M.bin (~58 MB)..."
  curl -fL "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin" -o "$DIR/weights/stories15M.bin"
fi

if [ ! -f "$DIR/weights/tokenizer.bin" ]; then
  echo "Downloading tokenizer.bin (~424 KB)..."
  curl -fL "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin" -o "$DIR/weights/tokenizer.bin"
fi

ls -lh "$DIR/weights/stories15M.bin" "$DIR/weights/tokenizer.bin"
