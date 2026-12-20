#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
clang -std=c17 -O3 -ffp-contract=off -Isrc pen.c src/engine.c src/core.c -lm -o build/pen
open pen.html
while true; do
    printf '\nНарисуйте и скопируйте матрицы. Enter — распознать, q — выйти: '
    read -r cmd || break
    [ "$cmd" != q ] || break
    pbpaste | ./build/pen || echo 'Нажмите «Копировать обе матрицы» в pen.html и повтори.'
done
