#!/usr/bin/env bash
set -euo pipefail

DATASETS=(mnist cifar10 cifar100)
METHODS=(fedavg global_dp local_dp)
SEED="${SEED:-2026}"
CLIENTS="${CLIENTS:-2}"
ROUNDS="${ROUNDS:-5}"
LEARNING_RATE="${LEARNING_RATE:-0.01}"
CLIP_NORM="${CLIP_NORM:-0.0001}"
EPSILON="${EPSILON:-5}"
DELTA="${DELTA:-1e-5}"
DATA_DIR="${DATA_DIR:-$HOME/data/dp-fl}"
OUTPUT_DIR="${OUTPUT_DIR:-$HOME/results/dp-fl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

for dataset in "${DATASETS[@]}"; do
  for method in "${METHODS[@]}"; do
    python src/train.py \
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

python src/summarize.py --input-dir "$OUTPUT_DIR/raw" --output-dir "$OUTPUT_DIR"
