"""Audit and summarize one homogeneous SecretFlow matrix. No training required."""
import argparse
from collections import defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
import statistics as st

import numpy as np
from head import METHODS, PRIVATE, epsilon_bound, mechanism, metrics
from train_head import DATASETS, digest, load_cached

LABELS = dict(mnist="MNIST", cifar10="CIFAR-10", cifar100="CIFAR-100",
              fedavg="FedAvg", clip_only="Clip only", global_dp="Global DP", local_dp="Local DP")
COLORS = dict(fedavg="#193557", clip_only="#8974B0", global_dp="#00877C", local_dp="#DA572E")


def collect(root, verify_data=None):
    result, settings, caches = {}, set(), {}
    test = {}
    for path in sorted((root / "raw").glob("*.csv")):
        info = json.loads(path.with_suffix(".json").read_text())
        cfg = info["config"]
        ds, method, seed, eps = [cfg[k] for k in ("dataset", "method", "seed", "epsilon")]
        key = (ds, method, eps, seed)
        if digest(path) != info["csv_sha256"] or key in result:
            raise ValueError(f"damaged or duplicate run: {path}")
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        rounds = cfg["rounds"]
        if rounds <= 0 or [int(r["round"]) for r in rows] != list(range(1, rounds + 1)):
            raise ValueError(f"invalid round sequence in {path}")
        if cfg["batch_size"] * cfg["clients"] != DATASETS[ds][0]:
            raise ValueError(f"inconsistent shard sizes in {path}")
        settings.add(json.dumps({k: v for k, v in cfg.items() if k not in
                     {"dataset", "method", "epsilon", "seed", "batch_size", "cache", "delta"}}, sort_keys=True))
        if len(settings) != 1 or caches.setdefault(ds, cfg["cache"]) != cfg["cache"]:
            raise ValueError("mixed training settings or feature caches; use separate output directories")
        mech = mechanism(method, cfg["clients"], rounds, cfg["clip"], eps, cfg["delta"])
        if mech != info["mechanism"]:
            raise ValueError(f"incorrect calibration {path}")
        for t, row in enumerate(rows, start=1):
            expected = dict(dataset=ds, method=method, run_id=info["run_id"], seed=seed,
                            clients=cfg["clients"], configured_rounds=rounds,
                            train_examples=DATASETS[ds][0], test_examples=10000,
                            participation=1, epsilon_total=eps, delta_total=cfg["delta"],
                            clip_norm=cfg["clip"] if method != "fedavg" else None, **mech)
            rho = t * mech["rho_step"] if method in PRIVATE else None
            expected["rho_cumulative"] = rho
            expected["epsilon_cumulative"] = epsilon_bound(rho, cfg["delta"]) if rho else None
            for k, v in expected.items():
                if isinstance(v, float):
                    same = math.isclose(float(row[k]), v, rel_tol=1e-12)
                else:
                    same = row[k] == ("" if v is None else str(v))
                if not same:
                    raise ValueError(f"{path}, round {t}: inconsistent {k}")
            if not (0 <= float(row["accuracy"]) <= 1 and 0 <= float(row["loss"]) < math.inf
                    and 0 < float(row["round_seconds"]) < math.inf):
                raise ValueError(f"invalid metrics {path}")
        if verify_data:
            ckpt = root / "checkpoints" / (path.stem + ".npy")
            if digest(ckpt) != info["checkpoint_sha256"]:
                raise ValueError(f"changed checkpoint {ckpt}")
            if ds not in test:
                _, _, xt, yt, meta = load_cached(verify_data, ds)
                if meta != cfg["cache"]:
                    raise ValueError("stale features")
                test[ds] = xt, yt
            loss, acc = metrics(*test[ds], np.load(ckpt, allow_pickle=False))
            if acc != float(rows[-1]["accuracy"]) or not math.isclose(loss, float(rows[-1]["loss"]), abs_tol=1e-8):
                raise ValueError(f"checkpoint metrics mismatch {ckpt}")
        result[key] = rows
    if not result:
        raise ValueError("no completed runs")
    if len({r[0]["delta_total"] for r in result.values() if r[0]["delta_total"]}) > 1:
        raise ValueError("mixed deltas")
    return result


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(result, root, strict=False):
    if strict:
        expected = {(d, m, e, s) for d, m, s in itertools.product(DATASETS, METHODS, (2026, 2027, 2028))
                    for e in ((2, 5, 10) if m in PRIVATE else (None,))}
        if set(result) != expected or any(len(rows) != 12 for rows in result.values()):
            raise ValueError("expected all 72 runs with 12 rounds each")
    final, curves, summary = [], [], []
    groups = defaultdict(list)
    for (ds, m, eps, seed), rows in result.items():
        rec = dict(dataset=ds, method=m, epsilon=eps, seed=seed, run_id=rows[0]["run_id"],
                   accuracy=float(rows[-1]["accuracy"]), loss=float(rows[-1]["loss"]),
                   seconds=sum(float(r["round_seconds"]) for r in rows))
        final.append(rec)
        groups[ds, m, eps].append((rec, rows))
    for (ds, m, eps), runs in groups.items():
        fields = dict(dataset=ds, method=m, epsilon=eps, n=len(runs))
        stats = {}
        for metric in ("accuracy", "loss", "seconds"):
            vals = [r[0][metric] for r in runs]
            stats[metric] = st.mean(vals)
            stats[metric + "_sd"] = st.stdev(vals) if len(vals) > 1 else None
        summary.append(dict(**fields, **stats))
        for i, batch in enumerate(zip(*(x[1] for x in runs)), start=1):
            row = dict(**fields, round=i)
            for k in ("accuracy", "loss"):
                vals = [float(b[k]) for b in batch]
                row[k] = st.mean(vals)
                row[k + "_sd"] = st.stdev(vals) if len(vals) > 1 else None
            curves.append(row)
    for name, rows in [("final", final), ("aggregate", summary), ("curves", curves)]:
        write_rows(root / "tables" / (name + ".csv"), rows)
    print(f"Verified {len(final)} runs, {sum(map(len, result.values()))} rounds, {len(summary)} settings")
    return summary, curves


def plots(root, summary, curves, budget=5):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter, MaxNLocator
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                          "axes.spines.left": False, "axes.edgecolor": "#BCCBD7",
                          "text.color": "#193557", "xtick.color": "#49617A", "ytick.color": "#49617A",
                          "axes.titleweight": "bold", "axes.titlecolor": "#193557",
                          "axes.titlepad": 11, "lines.linewidth": 2.4, "legend.frameon": False})
    figs = root / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    names = [ds for ds in DATASETS if any(x["dataset"] == ds for x in summary)]
    for kind in ("accuracy", "loss", "budgets"):
        fig, axes = plt.subplots(1, len(names), squeeze=False, figsize=(4.3 * len(names), 3.85))
        legend = {}
        for ax, ds in zip(axes[0], names):
            ax.set_title(LABELS[ds], loc="left")
            ax.grid(True, axis="y", color="#DFE7EC")
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=7)
            by_budget = kind == "budgets"
            measure = "loss" if kind == "loss" else "accuracy"
            for method in (PRIVATE if by_budget else METHODS):
                subset = [r for r in (summary if by_budget else curves)
                          if r["dataset"] == ds and r["method"] == method and
                          (by_budget or r["epsilon"] in (None, budget))]
                if not subset:
                    continue
                k = "epsilon" if by_budget else "round"
                subset.sort(key=lambda p: p[k])
                x = np.array([r[k] for r in subset])
                mean = np.array([r[measure] for r in subset])
                sd = np.array([r[measure + "_sd"] or 0 for r in subset])
                color = COLORS[method]
                line, = ax.plot(x, mean, color=color, label=LABELS[method],
                                ls="--" if method == "clip_only" else "-",
                                marker="o" if by_budget else None, ms=5)
                if by_budget:
                    ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=color, capsize=4, lw=1.5)
                    ax.set_xticks(x)
                else:
                    ax.fill_between(x, mean-sd, mean+sd, color=color, alpha=.13)
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
                legend[method] = line
            if measure == "accuracy":
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.set_ylim(0, min(1, ax.get_ylim()[1] + .025))
            ax.set_xlabel("Total ε" if by_budget else "Round", color="#49617A")
        if legend:
            fig.legend(handles=list(legend.values()), loc="lower center", ncol=4, bbox_to_anchor=(.5, -.01))
            fig.tight_layout(rect=(0, .09, 1, 1), w_pad=2)
            fig.savefig(figs / f"{kind}.png", dpi=190, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/heads"))
    p.add_argument("--verify-data", type=Path, help="re-evaluate all saved checkpoints on cached test data")
    p.add_argument("--strict", action="store_true", help="require the full course matrix")
    p.add_argument("--budget", type=float, default=5)
    args = p.parse_args()
    results = collect(args.root, args.verify_data)
    aggregates, series = summarize(results, args.root, args.strict)
    plots(args.root, aggregates, series, args.budget)
