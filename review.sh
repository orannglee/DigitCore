#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
clang -std=c17 -O3 -Isrc review.c src/engine.c src/core.c -lm -o build/review
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
echo 'Скопируйте обе матрицы в браузере и нажмите здесь Enter'
read -r unused
pbpaste > "$tmp"
./build/review "$tmp"
