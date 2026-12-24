"""Federated softmax training on public, frozen representations.

A PYU may batch multiple virtual clients. The first array axis always indexes
clients; local losses, clipping norms and noise draws do not mix this axis.
"""
import math
import secrets

import numpy as np
from scipy.special import ndtri, softmax, logsumexp

METHODS = ("fedavg", "clip_only", "global_dp", "local_dp")
PRIVATE = ("global_dp", "local_dp")


def rho_budget(epsilon, delta):
    """Invert epsilon = rho + 2 sqrt(rho log(1/delta)) for Gaussian zCDP."""
    if not (math.isfinite(epsilon) and epsilon > 0 and 0 < delta < 1):
        raise ValueError("invalid DP budget")
    log_delta = -math.log(delta)
    return (epsilon / (math.sqrt(log_delta + epsilon) + math.sqrt(log_delta))) ** 2


def epsilon_bound(rho, delta):
    return rho + 2 * math.sqrt(rho * (-math.log(delta)))


def mechanism(method, clients, rounds, radius, epsilon, delta):
    if method not in METHODS or clients < 2 or rounds < 1 or not 0 < radius < math.inf:
        raise ValueError("invalid mechanism settings")
    if method not in PRIVATE:
        return dict(accountant="none", rho_step=None, sensitivity=None, multiplier=None,
                    noise_std=None, aggregate_std=None)
    rho = rho_budget(epsilon, delta) / rounds
    multiplier = 1 / math.sqrt(2 * rho)
    sensitivity = 2 * radius / (clients if method == "global_dp" else 1)
    std = sensitivity * multiplier
    return dict(accountant="zCDP", rho_step=rho, sensitivity=sensitivity,
                multiplier=multiplier, noise_std=std,
                aggregate_std=std / (math.sqrt(clients) if method == "local_dp" else 1))


def normal(shape, std):
    # Open-interval uniform values from independent OS bytes. The half-bin
    # offset is representable even at the top bin with a 52-bit mantissa.
    bits = np.frombuffer(secrets.token_bytes(8 * math.prod(shape)), dtype=np.uint64)
    u = ((bits >> 12).astype(np.float64) + 0.5) * (2.0 ** -52)
    return (ndtri(u, out=u) * std).reshape(shape)


def clip_clients(updates, radius):
    if not 0 < radius < math.inf or not np.isfinite(updates).all():
        raise ValueError("clipping requires a positive radius and finite updates")
    u = updates.astype(np.float64, copy=False)
    lengths = np.linalg.norm(u.reshape(len(u), -1), axis=1)
    return u * (radius / np.maximum(lengths, radius))[:, None, None]


def client_batch(data, model, epochs, lr, method, radius, noise_std):
    """Full-batch softmax SGD on each shard. Return a separate delta per shard."""
    x, labels = data
    count, n, d = x.shape
    if d != model.shape[0] or labels.shape != (count, n) or n == 0:
        raise ValueError("invalid client shards")
    local = np.broadcast_to(model, (count, *model.shape)).copy()
    for _ in range(epochs):
        residuals = softmax(x @ local, axis=-1)
        residuals[np.arange(count)[:, None], np.arange(n), labels] -= 1
        local -= (lr / n) * (x.transpose(0, 2, 1) @ residuals)
    updates = local - model
    if method == "local_dp":
        # Neither raw updates nor their norms cross the client boundary.
        private = clip_clients(updates, radius)
        return private + normal(private.shape, noise_std)
    return updates


def aggregate(updates, method, radius, noise_std):
    """Equal-size shards only. Global DP trusts the coordinator with raw deltas."""
    if method in ("global_dp", "clip_only"):
        updates = clip_clients(updates, radius)
    elif method not in ("fedavg", "local_dp"):
        raise ValueError("unknown method")
    return server_update(updates, method, noise_std)


def metrics(x, y, model):
    logits = x @ model
    loss = (logsumexp(logits, axis=1) - logits[np.arange(len(y)), y]).mean()
    return float(loss), float(np.mean(logits.argmax(axis=1) == y))


def client_group_mean(data, model, epochs, lr, method, radius, noise_std):
    """One PYU, many equal-size shards. Local noise precedes any averaging."""
    u = client_batch(data, model, epochs, lr, method, radius, noise_std)
    if method in ("clip_only", "global_dp"):
        u = clip_clients(u, radius)
    return np.mean(u, axis=0, dtype=np.float64)


def server_update(group_means, method, noise_std):
    """Trusted coordinator: only Global DP perturbs the mean here."""
    avg = np.mean(group_means, axis=0, dtype=np.float64)
    if method == "global_dp":
        avg += normal(avg.shape, noise_std)
    return avg
