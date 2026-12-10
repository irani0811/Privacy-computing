import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE_ROOT))

from train import state_to_vector, vector_to_state  # noqa: E402


class ModelStateCodecTests(unittest.TestCase):
    def test_state_vector_is_stable_across_dictionary_order(self):
        first = {
            "layer_b": torch.tensor([3.0, 4.0]),
            "layer_a": torch.tensor([1.0, 2.0]),
        }
        second = {
            "layer_a": torch.tensor([1.0, 2.0]),
            "layer_b": torch.tensor([3.0, 4.0]),
        }
        np_first = state_to_vector(first)
        np_second = state_to_vector(second)

        self.assertTrue((np_first == np_second).all())
        restored = vector_to_state(np_first, second)
        self.assertTrue(torch.equal(restored["layer_a"], second["layer_a"]))
        self.assertTrue(torch.equal(restored["layer_b"], second["layer_b"]))


if __name__ == "__main__":
    unittest.main()
