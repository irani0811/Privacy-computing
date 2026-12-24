#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
DATASETS=(mnist cifar10 cifar100)
METHODS=(fedavg global_dp local_dp)
SEED="${SEED:-2026}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-10}"
LEARNING_RATE="${LEARNING_RATE:-0.03}"
CLIP_NORM="${CLIP_NORM:-0.002}"
EPSILON="${EPSILON:-5}"
DELTA="${DELTA:-1e-5}"
DATA_DIR="${DATA_DIR:-$PWD/data}"
OUTPUT_DIR="${OUTPUT_DIR:-$PWD/results/cnn_reproduction}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

for dataset in "${DATASETS[@]}"; do
  for method in "${METHODS[@]}"; do
    "${PYTHON_BIN:-python}" src/train.py \
      --dataset "$dataset" \
      --method "$method" \
      --clients "$CLIENTS" \
      --rounds "$ROUNDS" \
      --learning-rate "$LEARNING_RATE" \
      --clip-norm "$CLIP_NORM" \
      --epsilon "$EPSILON" \
      --delta "$DELTA" \
      --seed "$SEED" \
      --data-dir "$DATA_DIR" \
      --output-dir "$OUTPUT_DIR"
  done
done

"${PYTHON_BIN:-python}" src/summarize.py --input-dir "$OUTPUT_DIR/raw" --output-dir "$OUTPUT_DIR"
