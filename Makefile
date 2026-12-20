.DEFAULT_GOAL := all
CC = gcc
WARN = -std=c17 -Wall -Wextra -Wpedantic -Werror -Isrc
OPT = -O3 -ffp-contract=off
.PHONY: data train clean
build:
	mkdir -p build
data:
	sh fetch.sh
build/train: src/train.c src/core.c src/core.h | build
	$(CC) $(WARN) $(OPT) src/train.c src/core.c -lm -o $@
train: build/train
	./build/train
clean:
	rm -rf build

CORE = src/core.c src/engine.c
HEADERS = src/core.h src/engine.h
APP = $(CORE) src/main.c
MODEL ?= model.bin
TESTSET = data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte
INDEX ?= 0
.PHONY: all demo eval ref bench debug
all: build/digit
build/digit: $(APP) $(HEADERS) | build
	$(CC) $(WARN) $(OPT) $(APP) -lm -o $@
demo: all
	./build/digit $(MODEL) samples/images.idx samples/labels.idx show $(INDEX)
eval ref bench: all
	./build/digit $(MODEL) $(TESTSET) $@
debug: | build
	$(CC) $(WARN) -Og -g3 $(APP) -lm -o build/debug

.PHONY: test verify sanitize
build/test: tests/test.c $(CORE) $(HEADERS) | build
	$(CC) $(WARN) $(OPT) tests/test.c $(CORE) -lm -o $@
test: build/test
	./build/test
verify: build/test
	./build/test full
sanitize: | build
	$(CC) $(WARN) -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all tests/test.c $(CORE) -lm -o build/sanitize
	ASAN_OPTIONS=detect_leaks=1 ./build/sanitize

.PHONY: live
live: build/live
build/live: src/live.c $(CORE) $(HEADERS) | build
	$(CC) $(WARN) $(OPT) src/live.c $(CORE) -lm -o $@
