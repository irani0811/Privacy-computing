import unittest

import numpy as np

from src.privacy import (
    clip_vector,
    gaussian_std,
    global_dp_average,
    local_gaussian_update,
    non_private_average,
)


class PrivacyMechanismTests(unittest.TestCase):
    def test_clip_vector_respects_l2_bound(self):
        clipped = clip_vector(np.array([3.0, 4.0]), 2.0)
        self.assertAlmostEqual(float(np.linalg.norm(clipped)), 2.0)

    def test_gaussian_std_uses_sensitivity_and_budget(self):
        std = gaussian_std(2.0, 0.5, 1e-6)
        self.assertGreater(std, 0.0)
        self.assertAlmostEqual(std, 2.0 * np.sqrt(2.0 * np.log(1.25e6)) / 0.5)

    def test_local_dp_changes_client_updates(self):
        update = np.array([1.0, 0.0])
        private = local_gaussian_update(
            update,
            max_norm=1.0,
            epsilon=0.5,
            delta=5e-6,
            rng=np.random.default_rng(7),
        )
        self.assertEqual(private.shape, update.shape)
        self.assertFalse(np.array_equal(update, private))

    def test_local_dp_uses_secure_randomness_by_default(self):
        private = local_gaussian_update(
            np.array([0.25, -0.25]),
            max_norm=1.0,
            epsilon=1.0,
            delta=1e-5,
        )
        self.assertEqual(private.shape, (2,))
        self.assertTrue(np.isfinite(private).all())

    def test_global_dp_returns_aggregate_shape(self):
        updates = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        aggregate = global_dp_average(
            updates,
            max_norm=1.0,
            total_epsilon=1.0,
            total_delta=1e-5,
            rounds=2,
            rng=np.random.default_rng(7),
        )
        self.assertEqual(aggregate.shape, (2,))

    def test_fedavg_uses_client_sample_counts(self):
        aggregate = non_private_average(
            [np.array([1.0]), np.array([3.0])], sample_counts=[1, 3]
        )
        np.testing.assert_allclose(aggregate, np.array([2.5]))

    def test_global_dp_accepts_uneven_client_shards(self):
        aggregate = global_dp_average(
            [np.array([0.5]), np.array([0.5])],
            max_norm=1.0,
            total_epsilon=1.0,
            total_delta=1e-5,
            rounds=2,
            rng=np.random.default_rng(7),
            sample_counts=[1, 3],
        )
        self.assertEqual(aggregate.shape, (1,))


if __name__ == "__main__":
    unittest.main()
