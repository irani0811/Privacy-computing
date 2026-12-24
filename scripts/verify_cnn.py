"""Re-evaluate the nine single-seed CNN controls on local test data."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torchvision.datasets import CIFAR10, CIFAR100, MNIST

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train import evaluate

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data-dir", type=Path, default=Path("data"))
p.add_argument("--root", type=Path, default=Path("results/cnn_control"))
args = p.parse_args()
with (args.root / "tables/final_metrics.csv").open() as file:
    final = list(csv.DictReader(file))
if len(final) != 9:
    raise ValueError("expected nine CNN controls")
for name, cls, channels, classes in [("mnist", MNIST, 1, 10), ("cifar10", CIFAR10, 3, 10),
                                      ("cifar100", CIFAR100, 3, 100)]:
    ds = cls(str(args.data_dir), train=False, download=False)
    for method in ["fedavg", "global_dp", "local_dp"]:
        row, = [r for r in final if r["dataset"] == name and r["method"] == method]
        stem = f"{name}_{method}_seed{row['seed']}_{row['run_id']}"
        config = json.loads((args.root / "raw" / (stem + ".json")).read_text())
        with (args.root / "raw" / (stem + ".csv")).open() as f:
            raw = list(csv.DictReader(f))
        if [int(r["round"]) for r in raw] != list(range(1, config["rounds"] + 1)):
            raise ValueError(f"missing rounds for {stem}")
        state = torch.load(args.root / "checkpoints" / (stem + ".pt"), weights_only=True, map_location="cpu")
        loss, accuracy = evaluate(state, np.asarray(ds.data), np.asarray(ds.targets), channels, classes,
                                  2 * config["batch_size"], "cpu")
        for rec, prefix in [(row, "final_"), (raw[-1], "")]:
            if accuracy != float(rec[prefix + "accuracy"]) or abs(loss - float(rec[prefix + "loss"])) > 1e-5:
                raise ValueError(f"checkpoint mismatch for {stem}")
        print(stem, accuracy, loss)
