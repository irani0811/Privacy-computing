"""Create summary tables and accuracy/loss curves from experiment CSV files."""

import argparse
import csv
import statistics
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_runs(input_dir: Path):
    rows = []
    for path in sorted(input_dir.glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            config_path = path.with_suffix(".json")
            if not config_path.exists():
                raise ValueError(f"missing configuration: {config_path}")
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            if "config" in cfg:
                raise ValueError("use summarize_head.py for the frozen feature experiment")
            signature = {k: v for k, v in cfg.items() if k not in
                         ("seed", "run_id", "started_at_utc", "data_dir", "output_dir", "dataset", "method")}
            for row in csv.DictReader(stream):
                if any(row[k] != str(cfg[k]) for k in ("seed", "dataset", "method", "run_id", "clients")) or int(row["configured_rounds"]) != cfg["rounds"]:
                    raise ValueError(f"CSV/JSON mismatch in {path}")
                row["_signature"] = json.dumps(signature, sort_keys=True)
                rows.append(row)
    return rows


def complete(rows, rounds):
    return (rounds > 0 and len(rows) == rounds and
            all(int(r["configured_rounds"]) == rounds for r in rows) and
            sorted(int(r["round"]) for r in rows) == list(range(1, rounds + 1)))


def summarize(rows, output_dir: Path):
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    grouped = {}
    for row in rows:
        key = (row["dataset"], row["method"], row["seed"], row["run_id"])
        grouped.setdefault(key, []).append(row)

    latest_run_ids = {}
    signatures = set()
    for key, run_rows in grouped.items():
        dataset, method, seed, run_id = key
        started = run_rows[0].get("started_at_utc", "")
        if not started:
            continue
        expected_rounds = int(run_rows[0]["configured_rounds"])
        if not complete(run_rows, expected_rounds):
            continue
        signatures.add(run_rows[0].get("_signature", tuple(run_rows[0].get(k) for k in ("clients", "clip_norm", "configured_rounds"))))
        if len(signatures) > 1:
            raise ValueError("mixed experiment settings: separate output directories required")
        family = (dataset, method, seed)
        previous = latest_run_ids.get(family)
        if previous is None or started > previous[0]:
            latest_run_ids[family] = (started, run_id)

    final_rows = []
    complete_runs = {}
    for (dataset, method, seed, run_id), run_rows in sorted(grouped.items()):
        if not run_rows[0].get("started_at_utc"):
            continue
        if latest_run_ids.get((dataset, method, seed), (None, None))[1] != run_id:
            continue
        final = max(run_rows, key=lambda item: int(item["round"]))
        final_rows.append({
            "dataset": dataset,
            "method": method,
            "seed": seed,
            "run_id": run_id,
            "rounds": final["round"],
            "final_loss": final["loss"],
            "final_accuracy": final["accuracy"],
            "epsilon_total": final["epsilon_total"],
            "delta_total": final["delta_total"],
            "total_seconds": sum(float(item["round_seconds"]) for item in run_rows),
        })
        complete_runs[(dataset, method, run_id)] = run_rows
    if not final_rows:
        raise ValueError("no complete experiment runs found")

    with (tables_dir / "final_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(final_rows[0].keys()))
        writer.writeheader()
        writer.writerows(final_rows)

    aggregate_rows = []
    final_by_method = {}
    for row in final_rows:
        key = (row["dataset"], row["method"])
        final_by_method.setdefault(key, []).append(row)
    for (dataset, method), method_rows in sorted(final_by_method.items()):
        accuracies = [float(row["final_accuracy"]) for row in method_rows]
        losses = [float(row["final_loss"]) for row in method_rows]
        durations = [float(row["total_seconds"]) for row in method_rows]
        aggregate_rows.append({
            "dataset": dataset,
            "method": method,
            "runs": len(method_rows),
            "final_accuracy_mean": statistics.mean(accuracies),
            "final_accuracy_stdev": statistics.stdev(accuracies) if len(accuracies) > 1 else None,
            "final_loss_mean": statistics.mean(losses),
            "final_loss_stdev": statistics.stdev(losses) if len(losses) > 1 else None,
            "total_seconds_mean": statistics.mean(durations),
            "total_seconds_stdev": statistics.stdev(durations) if len(durations) > 1 else None,
        })
    with (tables_dir / "aggregate_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aggregate_rows[0].keys()))
        writer.writeheader()
        writer.writerows(aggregate_rows)

    datasets = sorted({row["dataset"] for row in final_rows})
    methods = sorted({row["method"] for row in final_rows})
    for dataset in datasets:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for method in methods:
            method_runs = [
                run_rows for (run_dataset, run_method, _), run_rows in complete_runs.items()
                if run_dataset == dataset and run_method == method
            ]
            if not method_runs:
                continue
            rounds = sorted({int(row["round"]) for run_rows in method_runs for row in run_rows})
            mean_accuracy = []
            std_accuracy = []
            mean_loss = []
            std_loss = []
            for round_number in rounds:
                round_rows = [
                    row for run_rows in method_runs for row in run_rows
                    if int(row["round"]) == round_number
                ]
                accuracy_values = [float(row["accuracy"]) for row in round_rows]
                loss_values = [float(row["loss"]) for row in round_rows]
                mean_accuracy.append(statistics.mean(accuracy_values))
                std_accuracy.append(statistics.stdev(accuracy_values) if len(accuracy_values) > 1 else 0.0)
                mean_loss.append(statistics.mean(loss_values))
                std_loss.append(statistics.stdev(loss_values) if len(loss_values) > 1 else 0.0)
            accuracy_line = axes[0].plot(rounds, mean_accuracy, marker="o", label=method)[0]
            loss_line = axes[1].plot(rounds, mean_loss, marker="o", label=method)[0]
            axes[0].fill_between(
                rounds,
                [max(0.0, mean - std) for mean, std in zip(mean_accuracy, std_accuracy)],
                [min(1.0, mean + std) for mean, std in zip(mean_accuracy, std_accuracy)],
                color=accuracy_line.get_color(), alpha=0.15,
            )
            axes[1].fill_between(
                rounds,
                [mean - std for mean, std in zip(mean_loss, std_loss)],
                [mean + std for mean, std in zip(mean_loss, std_loss)],
                color=loss_line.get_color(), alpha=0.15,
            )
        axes[0].set_title(f"{dataset.upper()} test accuracy")
        axes[0].set_xlabel("Communication round")
        axes[0].set_ylabel("Accuracy")
        axes[0].set_ylim(0, 1)
        axes[1].set_title(f"{dataset.upper()} test loss")
        axes[1].set_xlabel("Communication round")
        axes[1].set_ylabel("Cross-entropy loss")
        axes[0].legend()
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(figures_dir / f"{dataset}_curves.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    summarize(read_runs(args.input_dir), args.output_dir)


if __name__ == "__main__":
    main()
