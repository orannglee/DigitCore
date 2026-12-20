#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
clang -std=c17 -O3 -ffp-contract=off -Isrc compare.c src/engine.c src/core.c -lm -o build/compare
echo "Рисуй в pen.html. Если страница закрыта, открой её двойным щелчком."
while true; do
    printf '\nНарисуйте и скопируйте матрицы. Enter — распознать, q — выйти: '
    read -r cmd || break
    [ "$cmd" != q ] || break
    pbpaste | ./build/compare || echo 'Нажмите «Копировать обе матрицы» в pen.html и повторите.'
done
