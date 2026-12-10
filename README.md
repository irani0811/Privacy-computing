# SecretFlow Differentially Private Federated Learning

This project implements three horizontal federated learning methods for MNIST,
CIFAR-10 and CIFAR-100 using SecretFlow's local simulation cluster:

- FedAvg without differential privacy
- Client-level Global DP with update clipping and Gaussian noise at the trusted
  aggregation point
- Client-level Local DP with update clipping and Gaussian noise applied inside
  each client's PYU before the update is returned to the coordinator

No built-in DP-FL algorithm API is used. The clipping, Gaussian mechanism,
round-wise composition and server aggregation are implemented in this project.

## Environment

SecretFlow 1.14 moved its federated-learning module into the separate `sfl`
distribution. This project pins SecretFlow 1.13.0b0, which retains the
SecretFlow FL simulation APIs used here. Python 3.10 is used for the WSL
environment and pinned dependencies.

After enabling WSL and Virtual Machine Platform and restarting Windows, install
Ubuntu 22.04 from an Administrator PowerShell with `wsl --install -d Ubuntu-22.04`.
On first launch, create the Linux user account. Then enter the project from WSL at
`/mnt/d/privacy-computing` or copy it into the Linux filesystem if preferred.
Keep datasets and outputs under the Linux home directory for faster I/O.

In WSL2 Ubuntu 22.04, from the project directory:

```bash
sudo apt update
sudo apt install -y python3.10-venv
python3.10 -m venv "$HOME/dp-fl-venv"
source "$HOME/dp-fl-venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c 'import secretflow, torch, torchvision; print(secretflow.__version__, torch.__version__, torchvision.__version__)'
python scripts/smoke_test.py
```

`environment.yml` is also provided for users who already use Conda. The
requirements include the official PyTorch CPU wheel index because this WSL
host has no visible NVIDIA GPU.

For a CPU-only smoke test, use one dataset/method and fewer rounds:

```bash
python src/train.py --dataset mnist --method fedavg --clients 2 --rounds 1 --batch-size 512 --device cpu --data-dir "$HOME/data/dp-fl" --output-dir results
python src/train.py --dataset mnist --method global_dp --clients 2 --rounds 1 --batch-size 512 --device cpu --data-dir "$HOME/data/dp-fl" --output-dir results
python src/train.py --dataset mnist --method local_dp --clients 2 --rounds 1 --batch-size 512 --device cpu --data-dir "$HOME/data/dp-fl" --output-dir results
```

## Main experiments

Run all nine dataset/method combinations from WSL2:

```bash
export DATA_DIR="$HOME/data/dp-fl"
export OUTPUT_DIR="/mnt/d/privacy-computing/results"
export CLIENTS=2
export ROUNDS=5
bash scripts/run_matrix.sh
```

The default experiment uses all official train/test examples, equally partitioned
among clients, one local epoch per round, two clients, and five rounds. This
client count is set for the current WSL limit of four CPU cores and about 3.7 GiB
of memory. The default learning rate is 0.01 after the initial 0.05 setting
caused the MNIST baseline to diverge. Override `CLIENTS`, `ROUNDS`,
`LEARNING_RATE`, or `SEED` to repeat or expand the experiment. To use a GPU, pass
`--device cuda` after confirming PyTorch sees the WSL GPU.

The private methods use a client-update clipping norm of `1e-4` and total
client-level budget `(ε=5, δ=1e-5)`, allocated equally across five rounds with
basic composition. These conservative settings are calibrated for the small
two-client simulation and should be stated alongside the observed privacy-
utility results.

CIFAR-10/100 archives are fetched from the BrainChip dataset mirror because
the original CIFAR host is slow from this WSL network. The files use the
original torchvision MD5 checksums, so a non-matching or truncated archive is
rejected during dataset loading.

## Differential privacy definition

For both private methods, the protected unit is one client's complete local
training shard. Each client update is clipped to L2 radius `C`. Replacement of
one client's update has sensitivity `2C` for the Local DP upload, and
`2C * max_i(n_i) / sum_i(n_i)` for the sample-weighted Global DP average, where
`n_i` is client `i`'s shard size. The implementation divides
the requested total budget equally over the fixed number of communication
rounds and uses basic sequential composition, so the reported total guarantee
is `(epsilon, delta)` under the stated client-level adjacency.

The code uses the classic Gaussian calibration
`sigma = sensitivity * sqrt(2 * ln(1.25 / delta_round)) / epsilon_round`, with
`epsilon_round <= 1`. The complete flattened client update is treated as one
L2-bounded vector, so the privacy budget is not multiplied by the parameter
count. This is a conservative approximate-DP calibration. Differential
privacy noise uses the operating system-backed `SystemRandom` source and is
independent of the experiment seed. The Local DP noise is generated on each
client's PYU. The Global DP noise is added to the clipped average at the
trusted coordinator. Client identities and participation are fixed/visible in
this simulator, so the reported privacy guarantee does not hide whether a
named client is selected in a round.

## Outputs

- `results/raw/*.csv` contains per-round metrics, including per-round and
  cumulative privacy budgets. Every run receives a unique ID.
- `results/raw/*.json` stores the command configuration for each run.
- `results/checkpoints/*.pt` stores final model states by run.
- `results/tables/final_metrics.csv` lists complete runs individually.
- `results/tables/aggregate_metrics.csv` reports mean and standard deviation
  across completed runs for each dataset/method pair, including total round
  runtime.
- `results/figures/*_curves.png` shows per-round mean accuracy/loss and the
  across-run standard-deviation band.

If a run is interrupted, rerun that dataset/method command. Each attempt gets a
new run ID, and the summarizer excludes runs that did not complete all configured
rounds.

## Verified run and tests

The checked-in result tables contain two completed seeds (2026 and 2027) for
each of the nine dataset/method combinations, with five rounds per run. The
aggregate CSV reports the mean and sample standard deviation across those two
seeds. These runs use a small CNN, two clients, one local epoch per round, a
batch size of 256, learning rate 0.01, and CPU execution. The limited number of
rounds and seeds is a resource-conscious course-project run, not a benchmark
claim.

| Dataset | FedAvg accuracy | Global DP accuracy | Local DP accuracy |
| --- | ---: | ---: | ---: |
| MNIST | 57.0% ± 22.6% | 8.4% ± 3.2% | 8.5% ± 3.3% |
| CIFAR-10 | 21.4% ± 3.9% | 8.7% ± 1.9% | 8.9% ± 1.8% |
| CIFAR-100 | 1.87% ± 0.16% | 0.99% ± 0.07% | 0.99% ± 0.04% |

The DP results are near the uniform-guessing reference for each dataset under
the selected clipping and privacy budget. Interpret them together with the
reported client-level `(ε=5, δ=1e-5)` guarantee and the five-round setup.

Recreate the result tables and figures, then run the unit tests with:

```bash
python src/summarize.py --input-dir results/raw --output-dir results
python -m unittest discover -s tests -v
```
