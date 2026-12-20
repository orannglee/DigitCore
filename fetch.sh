#!/bin/sh
set -eu
mkdir -p data
cd data
for split in t10k train; do
  for part in images-idx3-ubyte labels-idx1-ubyte; do
    f=$split-$part
    if ! test -s "$f.gz"; then
      curl -fL --retry 3 "https://storage.googleapis.com/cvdf-datasets/mnist/$f.gz" -o "$f.tmp"
      mv "$f.tmp" "$f.gz"
    fi
  done
done
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c ../mnist.sha256
else
  shasum -a 256 -c ../mnist.sha256
fi
for f in t10k-images-idx3-ubyte t10k-labels-idx1-ubyte train-images-idx3-ubyte train-labels-idx1-ubyte; do
  gzip -dc "$f.gz" > "$f.tmp"
  mv "$f.tmp" "$f"
done
