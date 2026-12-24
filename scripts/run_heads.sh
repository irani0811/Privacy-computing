#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data}"
OUTPUT_DIR="${OUTPUT_DIR:-results/reproduction}"
"$PYTHON_BIN" src/train_head.py --data-dir "$DATA_DIR" --output-dir "$OUTPUT_DIR" "$@"
"$PYTHON_BIN" src/summarize_head.py --root "$OUTPUT_DIR"
