"""Public MNIST validation diagnostics. Never loads test images or labels."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from head import aggregate, client_batch, mechanism, metrics

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", type=Path, default=Path("data"))
parser.add_argument("--out", type=Path, default=Path("results/validation.csv"))
args = parser.parse_args()
with np.load(args.data_dir / "mnist_resnet18.npz") as data:
    order = np.random.default_rng(2025).permutation(60000)
    x = data["x_train"][order].astype(np.float64)
    y = data["y_train"][order]
args.out.parent.mkdir(parents=True, exist_ok=True)
with args.out.open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["clients", "radius", "method", "round", "validation_loss", "validation_accuracy"])
    for k in (200, 1000):
        shards = x[:54000].reshape(k, -1, 512), y[:54000].reshape(k, -1)
        for c in (.25, .75, 1.5):
            for method in ("clip_only", "global_dp", "local_dp"):
                cfg = mechanism(method, k, 12, c, 5, 1e-5)
                w = np.zeros((512, 10))
                for step in range(1, 13):
                    u = client_batch(shards, w, 2, 4., method, c, cfg["noise_std"])
                    w += aggregate(u, method, c, cfg["noise_std"])
                    if step in (4, 8, 12):
                        values = [k, c, method, step, *metrics(x[54000:], y[54000:], w)]
                        writer.writerow(values)
                        print(*values, flush=True)
