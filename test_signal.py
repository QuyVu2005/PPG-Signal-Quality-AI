import unittest
import numpy as np
from train import simulate


class TestSignals(unittest.TestCase):
    def test_dataset(self):
        x, y = simulate()
        self.assertEqual(x.shape, (1200, 100))
        self.assertEqual(set(y), {0, 1})
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x, simulate()[0])

    def test_noise(self):
        x, y = simulate()
        roughness = np.diff(x, axis=1).std(axis=1)
        self.assertGreater(roughness[y == 1].mean(), roughness[y == 0].mean())
