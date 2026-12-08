SEGMENT ?= 10203656353524179475_7625_000_7645_000
DATA    ?= data
OUT     ?= out
PYTHON  ?= .venv/bin/python
# Matches binaryDir in CMakePresets.json.
BUILD   ?= build/release
LOG     ?= $(DATA)/staged/$(SEGMENT).mcap
DETECTIONS ?= $(DATA)/casa/data/waymo/detections/val/result.pkl
TRACKS  ?= $(OUT)/tracks.csv
MCAP    ?= $(OUT)/demo.mcap
PORT    ?= 8765

RUFF       ?= .venv/bin/ruff
CLANG_TIDY ?= clang-tidy
CPP_FILES  := $(wildcard src/*.cpp src/*.hpp tests/*.cpp tests/*.hpp)
TIDY_FLAGS := --quiet -p $(BUILD)
RUFF_FLAGS := --line-length 80 --select E,F,W,I,N,UP,B \
  --extend-exclude eval/generated

.PHONY: help setup build test check stage live run record official clean

help:
	@echo "make setup     install the Python packages, fetch the C++ libraries"
	@echo "make build     compile the tracker and the tests"
	@echo "make test      build, then run the tests"
	@echo "make check     clang-format, clang-tidy, ruff and one-line headers"
	@echo "make stage     parquet + CasA detections -> $(LOG)"
	@echo "make live      track the segment live on ws://127.0.0.1:$(PORT)"
	@echo "make run       track the segment flat out, write $(TRACKS)"
	@echo "make record    track the segment live, also write $(MCAP)"
	@echo "make official  Waymo's evaluator on $(TRACKS) (needs Docker)"
	@echo "make clean     remove compiled objects, keep fetched dependencies"

setup:
	uv sync --locked
	cmake --preset release -B $(BUILD)

$(BUILD)/CMakeCache.txt:
	$(MAKE) setup

build: $(BUILD)/CMakeCache.txt
	cmake --build $(BUILD)

$(OUT):
	mkdir -p $@

test: build stage/tracker_pb2.py
	$(BUILD)/tracker_tests

check: build
	clang-format --dry-run --Werror $(CPP_FILES) eval/*.cc
	$(CLANG_TIDY) $(TIDY_FLAGS) src/*.cpp
	$(RUFF) check $(RUFF_FLAGS) stage eval
	@! grep -nE '^[A-Za-z].*\(.*[,(]$$' $(CPP_FILES) || \
	  (echo "function header spans lines" && false)
	@! grep -nE '^  [A-Za-z].*\(.*[,(]$$' src/*.hpp tests/*.hpp || \
	  (echo "member header spans lines" && false)
	@! grep -nE '^ *def .*[^:]$$' stage/*.py eval/*.py || \
	  (echo "python header spans lines" && false)

stage/tracker_pb2.py: proto/tracker.proto
	protoc --python_out=stage -I proto proto/tracker.proto

$(LOG): stage/tracker_pb2.py
	mkdir -p $(dir $(LOG))
	$(PYTHON) stage/stage_segment.py --parquet-root $(DATA)/parquet \
	  --segment $(SEGMENT) --detections $(DETECTIONS) --out $(LOG)

stage: $(LOG)

live: build $(LOG)
	$(BUILD)/tracker --segment $(LOG) --live $(PORT)

run: build $(LOG) | $(OUT)
	$(BUILD)/tracker --segment $(LOG) --export $(TRACKS)

record: build $(LOG) | $(OUT)
	$(BUILD)/tracker --segment $(LOG) --live $(PORT) --record $(MCAP)

official:
	PYTHON=$(PYTHON) PARQUET_ROOT=$(DATA)/parquet \
	  eval/run_official.sh $(SEGMENT) $(TRACKS)

clean:
	cmake --build $(BUILD) --target clean
