import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import head
import summarize
import train


class HeadTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[[1., 0.]], [[0., 2.]]])
        self.y = np.array([[0], [1]])
        self.w = np.zeros((2, 2))

    def test_gaussian_composition(self):
        for eps in (2, 5, 10):
            local, glob = [head.mechanism(m, 1000, 12, .75, eps, 1e-5)
                           for m in ("local_dp", "global_dp")]
            for mech in (local, glob):
                rho = mech["sensitivity"]**2 / (2 * mech["noise_std"]**2)
                self.assertAlmostEqual(head.epsilon_bound(12 * rho, 1e-5), eps)
            self.assertAlmostEqual(local["aggregate_std"] / glob["aggregate_std"], math.sqrt(1000))
        for e, d in [(0, .1), (float("nan"), .2), (1, 1), (1, 0)]:
            with self.assertRaises(ValueError):
                head.rho_budget(e, d)

    def test_distinct_shards_and_exact_gradient(self):
        u = head.client_batch((self.x, self.y), self.w, 1, 1., "fedavg", 1, None)
        np.testing.assert_allclose(u, [[[.5, -.5], [0, 0]], [[0, 0], [-1, 1]]])
        clipped = head.clip_clients(u, 1)
        np.testing.assert_allclose(np.linalg.norm(clipped, axis=(1, 2)), [math.sqrt(.5), 1])
        np.testing.assert_array_equal(self.w, 0.)

    def test_grouping_preserves_nonprivate_mean(self):
        for mode in ["fedavg", "clip_only"]:
            params = (self.w, 2, 1., mode, .3, None)
            grouped = head.client_group_mean((self.x, self.y), *params)
            separate = [head.client_group_mean((x[None], y[None]), *params)
                        for x, y in zip(self.x, self.y)]
            np.testing.assert_allclose(grouped, head.server_update(separate, mode, None))

    def test_noise_draws_before_or_after_aggregation(self):
        base = head.client_group_mean((self.x, self.y), self.w, 1, 1., "clip_only", .3, None)
        for mode in ("global_dp", "local_dp"):
            with patch.object(head, "normal", side_effect=lambda shape, std: np.full(shape, std)) as draw:
                group = head.client_group_mean((self.x, self.y), self.w, 1, 1., mode, .3, .25)
                np.testing.assert_allclose(group, base + (.25 if mode == "local_dp" else 0))
                final = head.server_update([group], mode, .25)
                np.testing.assert_allclose(final, base + .25)
                draw.assert_called_once_with((2, 2, 2) if mode == "local_dp" else (2, 2), .25)

    def test_random_endpoint_finiteness(self):
        for value in [0, 255]:
            with patch.object(head.secrets, "token_bytes", side_effect=lambda n: bytes([value]) * n):
                self.assertTrue(np.isfinite(head.normal((2, 3), 1)).all())


class LegacyTests(unittest.TestCase):
    def test_round_ids(self):
        def rows(numbers):
            return [dict(round=i, configured_rounds=3) for i in numbers]
        self.assertTrue(summarize.complete(rows([2, 1, 3]), 3))
        for ids in ([1, 1, 2, 3], [0, 1, 2], [1, 2]):
            self.assertFalse(summarize.complete(rows(ids), 3))

    def test_mixed_or_interrupted_families(self):
        def row(seed, rounds=1):
            return dict(seed=str(seed), run_id=str(seed), dataset="mnist", method="fedavg",
                        started_at_utc="2026", configured_rounds=str(rounds), round="1",
                        accuracy="0", loss="1", round_seconds="1", epsilon_total="", delta_total="")
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            summarize.summarize([row(1), row(2, 2)], out)
            self.assertEqual(len((out / "tables/final_metrics.csv").read_text().splitlines()), 2)
            with self.assertRaisesRegex(ValueError, "mixed"):
                summarize.summarize([row(1), row(2, 2), dict(row(2, 2), round="2")], out)

    def test_invalid_budget_before_loading_data(self):
        for mode in ("global_dp", "local_dp"):
            with patch.object(sys, "argv", ["train", "--dataset", "mnist", "--method", mode, "--rounds", "1"]):
                with self.assertRaisesRegex(ValueError, "epsilon / rounds"):
                    train.run(train.parse_args())
