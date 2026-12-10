"""Client-level differential privacy mechanisms used by the project."""

from __future__ import annotations

import math
import secrets
from typing import Iterable

import numpy as np


def _gaussian_noise(shape, std: float, rng=None) -> np.ndarray:
    if rng is not None:
        return rng.normal(0.0, std, size=shape)
    secure_rng = secrets.SystemRandom()
    value_count = math.prod(shape)
    values = (secure_rng.gauss(0.0, std) for _ in range(value_count))
    return np.fromiter(values, dtype=np.float64, count=value_count).reshape(shape)


def clip_vector(vector: np.ndarray, max_norm: float) -> np.ndarray:
    """Clip a model update to an L2 ball of radius ``max_norm``."""
    flat = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm <= max_norm or norm == 0.0:
        return flat
    return flat * (max_norm / norm)


def gaussian_std(sensitivity: float, epsilon: float, delta: float) -> float:
    """Classic Gaussian calibration, valid for 0 < epsilon <= 1."""
    if sensitivity <= 0:
        raise ValueError("sensitivity must be positive")
    if not 0.0 < epsilon <= 1.0:
        raise ValueError("per-round epsilon must be in (0, 1] for this calibration")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0, 1)")
    return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon


def _round_budget(total_epsilon: float, total_delta: float, rounds: int):
    if rounds < 1:
        raise ValueError("rounds must be at least one")
    if total_epsilon <= 0 or total_delta <= 0:
        raise ValueError("privacy budgets must be positive")
    epsilon = total_epsilon / rounds
    delta = total_delta / rounds
    if epsilon > 1.0:
        raise ValueError(
            "total_epsilon / rounds exceeds 1. Increase rounds or use a smaller total epsilon"
        )
    return epsilon, delta


def local_gaussian_update(
    update: np.ndarray,
    max_norm: float,
    epsilon: float,
    delta: float,
    rng=None,
) -> np.ndarray:
    """Client-side vector Gaussian mechanism for a single communication round."""
    clipped = clip_vector(update, max_norm)
    std = gaussian_std(2.0 * max_norm, epsilon, delta)
    return clipped + _gaussian_noise(clipped.shape, std, rng)


def global_dp_average(
    updates: Iterable[np.ndarray],
    max_norm: float,
    total_epsilon: float,
    total_delta: float,
    rounds: int,
    rng=None,
    sample_counts: Iterable[int] | None = None,
) -> np.ndarray:
    """Clip and sample-weight client updates before trusted-aggregator noise."""
    update_list = [clip_vector(update, max_norm) for update in updates]
    if not update_list:
        raise ValueError("at least one client update is required")
    if sample_counts is None:
        weights = np.full(len(update_list), 1.0 / len(update_list))
    else:
        counts = np.asarray(list(sample_counts), dtype=np.float64)
        if counts.shape != (len(update_list),) or np.any(counts <= 0):
            raise ValueError("sample_counts must contain one positive count per client")
        weights = counts / counts.sum()
    per_round_epsilon, per_round_delta = _round_budget(
        total_epsilon, total_delta, rounds
    )
    sensitivity = 2.0 * max_norm * float(weights.max())
    std = gaussian_std(sensitivity, per_round_epsilon, per_round_delta)
    average = np.average(np.stack(update_list), axis=0, weights=weights)
    return average + _gaussian_noise(average.shape, std, rng)


def non_private_average(
    updates: Iterable[np.ndarray], sample_counts: Iterable[int] | None = None
) -> np.ndarray:
    update_list = [np.asarray(update, dtype=np.float64).reshape(-1) for update in updates]
    if not update_list:
        raise ValueError("at least one client update is required")
    if sample_counts is None:
        return np.mean(np.stack(update_list), axis=0)
    counts = np.asarray(list(sample_counts), dtype=np.float64)
    if counts.shape != (len(update_list),) or np.any(counts <= 0):
        raise ValueError("sample_counts must contain one positive count per client")
    return np.average(np.stack(update_list), axis=0, weights=counts)
