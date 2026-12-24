"""SecretFlow-simulated federated learning with FedAvg, Local DP and Global DP."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10, CIFAR100, MNIST

from model import SmallCNN
from privacy import global_dp_average, local_gaussian_update, non_private_average


DATASET_INFO = {
    "mnist": (1, 10),
    "cifar10": (3, 10),
    "cifar100": (3, 100),
}


def load_dataset(name: str, root: Path):
    root.mkdir(parents=True, exist_ok=True)
    if name == "mnist":
        train = MNIST(str(root), train=True, download=False)
        test = MNIST(str(root), train=False, download=False)
        train_images = train.data.numpy()
        test_images = test.data.numpy()
        channels = 1
    elif name == "cifar10":
        train = CIFAR10(str(root), train=True, download=False)
        test = CIFAR10(str(root), train=False, download=False)
        train_images = train.data
        test_images = test.data
        channels = 3
    elif name == "cifar100":
        train = CIFAR100(str(root), train=True, download=False)
        test = CIFAR100(str(root), train=False, download=False)
        train_images = train.data
        test_images = test.data
        channels = 3
    else:
        raise ValueError(f"unsupported dataset {name}")

    train_labels = np.asarray(train.targets, dtype=np.int64)
    test_labels = np.asarray(test.targets, dtype=np.int64)
    return train_images, train_labels, test_images, test_labels, channels


def partition_indices(sample_count: int, client_count: int, seed: int):
    if client_count < 2:
        raise ValueError("at least two clients are required")
    if client_count > sample_count:
        raise ValueError("each client must receive at least one example")
    indices = np.random.default_rng(seed).permutation(sample_count)
    return [part.astype(np.int64) for part in np.array_split(indices, client_count)]


def image_tensor(images: np.ndarray, channels: int) -> torch.Tensor:
    tensor = torch.as_tensor(np.array(images, copy=True))
    if channels == 1:
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(1)
    else:
        tensor = tensor.permute(0, 3, 1, 2)
    tensor = tensor.float().div_(255.0)
    if channels == 1:
        mean = torch.tensor([0.1307]).view(1, 1, 1, 1)
        std = torch.tensor([0.3081]).view(1, 1, 1, 1)
    else:
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
        std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
    return (tensor - mean) / std


def state_to_vector(state: Dict[str, torch.Tensor]) -> np.ndarray:
    return np.concatenate(
        [state[name].detach().cpu().numpy().reshape(-1) for name in sorted(state)]
    ).astype(np.float64)


def vector_to_state(vector: np.ndarray, template: Dict[str, torch.Tensor]):
    state = {}
    offset = 0
    for name in sorted(template):
        value = template[name]
        size = value.numel()
        chunk = vector[offset : offset + size].reshape(tuple(value.shape))
        state[name] = torch.as_tensor(chunk, dtype=value.dtype)
        offset += size
    if offset != vector.size:
        raise ValueError("model update length does not match model parameter count")
    return state


def client_train(
    initial_state: Dict[str, torch.Tensor],
    images: np.ndarray,
    labels: np.ndarray,
    channels: int,
    classes: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device_name: str,
    method: str,
    clip_norm: float,
    per_round_epsilon: float,
    per_round_delta: float,
):
    """Train one client's model and return its model delta as a flat vector."""
    torch.manual_seed(seed)
    model = SmallCNN(channels, classes)
    model.load_state_dict(initial_state)
    device = torch.device(device_name)
    model.to(device)
    features = image_tensor(images, channels)
    targets = torch.as_tensor(np.array(labels, copy=True), dtype=torch.long)
    loader = DataLoader(
        TensorDataset(features, targets),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.0)
    criterion = torch.nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_features), batch_targets)
            loss.backward()
            optimizer.step()
    trained_state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    initial_vector = state_to_vector(initial_state)
    trained_vector = state_to_vector(trained_state)
    update = trained_vector - initial_vector
    if method == "local_dp":
        # The PYU returns only the privatized update to the coordinator.
        update = local_gaussian_update(
            update, clip_norm, per_round_epsilon, per_round_delta,
        )
    return update


def evaluate(state: Dict[str, torch.Tensor], images, labels, channels, classes, batch_size, device_name):
    model = SmallCNN(channels, classes)
    model.load_state_dict(state)
    device = torch.device(device_name)
    model.to(device)
    features = image_tensor(images, channels)
    targets = torch.as_tensor(np.array(labels, copy=True), dtype=torch.long)
    loader = DataLoader(TensorDataset(features, targets), batch_size=batch_size, shuffle=False, num_workers=0)
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    count = 0
    model.eval()
    with torch.no_grad():
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            logits = model(batch_features)
            total_loss += float(criterion(logits, batch_targets).item())
            correct += int((logits.argmax(dim=1) == batch_targets).sum().item())
            count += int(batch_targets.numel())
    return total_loss / count, correct / count


def init_secretflow(client_count: int):
    try:
        import secretflow as sf
    except ImportError as error:
        raise RuntimeError(
            "SecretFlow is required for the course run. Install the pinned environment from requirements.txt."
        ) from error
    parties = [f"client_{index}" for index in range(client_count)]
    sf.init(
        parties=parties,
        address="local",
        num_cpus=client_count,
        omp_num_threads=1,
    )
    devices = [sf.PYU(party) for party in parties]
    return sf, devices


def place_client_data(devices, train_images, train_labels, shards):
    placed = []
    for device, indices in zip(devices, shards):
        x_obj = device(lambda x: x)(train_images[indices])
        y_obj = device(lambda y: y)(train_labels[indices])
        placed.append((x_obj, y_obj))
    return placed


def federated_client_train(sf, devices, client_data, initial_state, args, channels, classes, round_index):
    futures = []
    per_round_epsilon = args.epsilon / args.rounds
    per_round_delta = args.delta / args.rounds
    for client_index, (device, (x_obj, y_obj)) in enumerate(zip(devices, client_data)):
        result = device(client_train)(
            initial_state,
            x_obj,
            y_obj,
            channels,
            classes,
            args.local_epochs,
            args.batch_size,
            args.learning_rate,
            args.seed + round_index * args.clients + client_index,
            args.device,
            args.method,
            args.clip_norm,
            per_round_epsilon,
            per_round_delta,
        )
        futures.append(result)
    return [np.asarray(sf.reveal(result), dtype=np.float64) for result in futures]


def append_csv(path: Path, row: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run(args):
    if args.rounds < 1 or args.local_epochs < 1 or args.batch_size < 1:
        raise ValueError("rounds, local epochs and batch size must be positive")
    if args.clip_norm <= 0:
        raise ValueError("clip norm must be positive")
    if args.method != "fedavg" and (args.epsilon <= 0 or not 0 < args.delta < 1):
        raise ValueError("DP runs require epsilon > 0 and delta in (0, 1)")
    if args.method != "fedavg" and not 0 < args.epsilon / args.rounds <= 1:
        raise ValueError("classic Gaussian calibration requires 0 < epsilon / rounds <= 1")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and args.device == "auto":
        args.device = "cuda"
    elif args.device == "auto":
        args.device = "cpu"

    channels, classes = DATASET_INFO[args.dataset]
    data_root = Path(args.data_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    train_images, train_labels, test_images, test_labels, channels = load_dataset(args.dataset, data_root)
    shards = partition_indices(len(train_labels), args.clients, args.seed)
    initial_model = SmallCNN(channels, classes)
    initial_state = {name: value.detach().cpu() for name, value in initial_model.state_dict().items()}
    global_vector = state_to_vector(initial_state)
    run_id = uuid.uuid4().hex[:10]
    started_at_utc = datetime.now(timezone.utc).isoformat()
    result_path = output_root / "raw" / f"{args.dataset}_{args.method}_seed{args.seed}_{run_id}.csv"
    config = vars(args).copy()
    config["run_id"] = run_id
    config["started_at_utc"] = started_at_utc
    config_path = output_root / "raw" / f"{args.dataset}_{args.method}_seed{args.seed}_{run_id}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    sf, devices = init_secretflow(args.clients)
    try:
        client_data = place_client_data(devices, train_images, train_labels, shards)
        for round_index in range(args.rounds):
            round_start = time.perf_counter()
            current_state = vector_to_state(global_vector, initial_state)
            updates = federated_client_train(
                sf, devices, client_data, current_state, args, channels, classes,
                round_index
            )
            if args.method == "fedavg":
                aggregate = non_private_average(updates, [len(shard) for shard in shards])
            elif args.method == "global_dp":
                aggregate = global_dp_average(
                    updates, args.clip_norm, args.epsilon, args.delta,
                    args.rounds, sample_counts=[len(shard) for shard in shards]
                )
            elif args.method == "local_dp":
                aggregate = np.average(
                    np.stack(updates), axis=0,
                    weights=[len(shard) for shard in shards],
                )
            else:
                raise ValueError(f"unknown method {args.method}")

            global_vector = global_vector + aggregate
            updated_state = vector_to_state(global_vector, initial_state)
            test_loss, test_accuracy = evaluate(
                updated_state, test_images, test_labels, channels, classes,
                args.batch_size * 2, args.device
            )
            elapsed = time.perf_counter() - round_start
            row = {
                "dataset": args.dataset,
                "method": args.method,
                "run_id": run_id,
                "started_at_utc": started_at_utc,
                "seed": args.seed,
                "round": round_index + 1,
                "configured_rounds": args.rounds,
                "clients": args.clients,
                "train_examples": len(train_labels),
                "test_examples": len(test_labels),
                "loss": test_loss,
                "accuracy": test_accuracy,
                "epsilon_per_round": None if args.method == "fedavg" else args.epsilon / args.rounds,
                "delta_per_round": None if args.method == "fedavg" else args.delta / args.rounds,
                "epsilon_cumulative": None if args.method == "fedavg" else args.epsilon * (round_index + 1) / args.rounds,
                "delta_cumulative": None if args.method == "fedavg" else args.delta * (round_index + 1) / args.rounds,
                "epsilon_total": None if args.method == "fedavg" else args.epsilon,
                "delta_total": None if args.method == "fedavg" else args.delta,
                "clip_norm": args.clip_norm,
                "round_seconds": elapsed,
                "device": args.device,
            }
            append_csv(result_path, row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

        checkpoint_path = output_root / "checkpoints" / f"{args.dataset}_{args.method}_seed{args.seed}_{run_id}.pt"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(vector_to_state(global_vector, initial_state), checkpoint_path)
    finally:
        if hasattr(sf, "shutdown"):
            sf.shutdown()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_INFO, required=True)
    parser.add_argument("--method", choices=("fedavg", "global_dp", "local_dp"), required=True)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--clip-norm", type=float, default=0.002)
    parser.add_argument("--epsilon", type=float, default=5.0)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
