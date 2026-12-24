"""Full-participation SecretFlow runs with a federated, bias-free softmax head."""
import argparse
import csv
import hashlib
import json
import math
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from head import (METHODS, PRIVATE, client_group_mean, epsilon_bound, mechanism,
                  metrics, server_update)

DATASETS = {"mnist": (60000, 10), "cifar10": (50000, 10), "cifar100": (50000, 100)}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    parser.add_argument("--budgets", nargs="+", type=float, default=[2., 5., 10.])
    parser.add_argument("--clients", type=int, default=1000)
    parser.add_argument("--pyus", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=4.)
    parser.add_argument("--clip", type=float, default=.75)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def validate(args):
    if args.pyus < 2 or args.clients % args.pyus:
        raise ValueError("equal groups require at least two PYUs and clients divisible by PYUs")
    if args.epochs < 1 or not 0 < args.lr < math.inf:
        raise ValueError("invalid local optimizer settings")
    for values in (args.datasets, args.seeds, args.methods, args.budgets):
        if len(set(values)) != len(values):
            raise ValueError("duplicate experiment selection")
    for eps in args.budgets:
        mechanism("local_dp", args.clients, args.rounds, args.clip, eps, args.delta)
    for name in args.datasets:
        if DATASETS[name][0] % args.clients:
            raise ValueError(f"{name}: client shards must be equal and nonempty")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cached(root, name):
    path = root / f"{name}_resnet18.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["dataset"] != name or digest(path) != meta["features_sha256"]:
        raise ValueError("cache mismatch, rebuild with features.py")
    with np.load(path) as arrays:
        x, y, xt, yt = [arrays[key] for key in ("x_train", "y_train", "x_test", "y_test")]
    size, classes = DATASETS[name]
    for features, labels, n in ((x, y, size), (xt, yt, 10000)):
        if (features.shape != (n, 512) or labels.shape != (n,) or
                not np.isfinite(features).all() or set(np.unique(labels)) != set(range(classes))):
            raise ValueError("invalid cached dataset")
    return x, y, xt.astype(np.float64), yt, meta


def place(devices, x, y, seed, clients):
    groups = np.random.default_rng(seed).permutation(len(y)).reshape(len(devices), clients // len(devices), -1)
    return [device(lambda a, b: (a, b), num_returns=1)(x[idx].astype(np.float64), y[idx])
            for device, idx in zip(devices, groups)]


def run_one(sf, devices, shards, test, out, cfg, resume):
    name, method, eps = cfg["dataset"], cfg["method"], cfg["epsilon"]
    run_id = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    stem = f"{name}_{method}_{eps or 'na'}_seed{cfg['seed']}_{run_id}"
    raw = out / "raw"
    dest = raw / (stem + ".csv")
    config_file = dest.with_suffix(".json")
    checkpoint = out / "checkpoints" / (stem + ".npy")
    if dest.exists():
        if resume and config_file.exists() and checkpoint.exists():
            saved = json.loads(config_file.read_text())
            if (saved["config"] == cfg and saved["csv_sha256"] == digest(dest)
                    and saved["checkpoint_sha256"] == digest(checkpoint)):
                return
        raise FileExistsError(f"existing run {stem}: use a new output directory or --resume")

    model = np.zeros((512, DATASETS[name][1]), dtype=np.float64)
    mech = mechanism(method, cfg["clients"], cfg["rounds"], cfg["clip"], eps, cfg["delta"])
    private = method in PRIVATE
    rows = []
    started = datetime.now(timezone.utc).isoformat()
    for r in range(1, cfg["rounds"] + 1):
        t0 = time.perf_counter()
        futures = [device(client_group_mean)(data, model, cfg["epochs"], cfg["lr"], method,
                                             cfg["clip"], mech["noise_std"])
                   for device, data in zip(devices, shards)]
        means = sf.reveal(futures)
        model = model + server_update(means, method, mech["noise_std"])
        loss, accuracy = metrics(*test, model)
        seconds = time.perf_counter() - t0
        if not np.isfinite(loss):
            raise RuntimeError("non-finite loss")
        rho = r * mech["rho_step"] if private else None
        rows.append(dict(run_id=run_id, dataset=name, method=method, seed=cfg["seed"],
                         round=r, configured_rounds=cfg["rounds"], clients=cfg["clients"],
                         participation=1, train_examples=DATASETS[name][0], test_examples=len(test[1]),
                         loss=loss, accuracy=accuracy, clip_norm=cfg["clip"] if method != "fedavg" else None,
                         **mech, rho_cumulative=rho,
                         epsilon_cumulative=epsilon_bound(rho, cfg["delta"]) if private else None,
                         epsilon_total=eps, delta_total=cfg["delta"], round_seconds=seconds))
    # Publish CSV last so interrupted runs never enter summaries.
    np.save(checkpoint, model)
    temp = dest.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    info = dict(run_id=run_id, config=cfg, started_at_utc=started, mechanism=mech,
                csv_sha256=digest(temp), checkpoint_sha256=digest(checkpoint))
    config_file.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    temp.replace(dest)
    print(f"{stem} acc={accuracy:.4f} loss={loss:.4f} s={sum(a['round_seconds'] for a in rows):.2f}", flush=True)


def main():
    args = parse_args()
    validate(args)
    import secretflow as sf
    out = args.output_dir
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    versions = {m: version(m) for m in ["secretflow", "numpy", "ray", "scipy"]}
    versions["python"] = platform.python_version()
    source = {n: digest(Path(__file__).with_name(n)) for n in ("head.py", "train_head.py", "features.py")}
    parties = [f"site{i:02d}" for i in range(args.pyus)]
    sf.init(parties=parties, address="local", num_cpus=args.pyus, omp_num_threads=1)
    try:
        devices = [sf.PYU(party) for party in parties]
        for name in args.datasets:
            x, y, xt, yt, meta = load_cached(args.data_dir, name)
            for seed in args.seeds:
                shards = place(devices, x, y, seed, args.clients)
                sf.wait(shards)
                for method in args.methods:
                    for eps in (args.budgets if method in PRIVATE else [None]):
                        cfg = dict(dataset=name, method=method, epsilon=eps, delta=args.delta if eps else None,
                                   seed=seed, clients=args.clients, pyus=args.pyus, rounds=args.rounds,
                                   epochs=args.epochs, lr=args.lr, clip=args.clip, protection_unit="fixed_shard",
                                   participation=1, model="zero_init_linear_no_bias", batch_size=len(y)//args.clients,
                                   accelerator="cpu", versions=versions, sources=source, cache=meta)
                        run_one(sf, devices, shards, (xt, yt), out, cfg, args.resume)
    finally:
        sf.shutdown()


if __name__ == "__main__":
    main()
