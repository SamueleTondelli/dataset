import unittest

import numpy as np

from experiments.seo.compare_xlmr_chunks import adjacent_distance, pool_windows


class ChunkChecks(unittest.TestCase):
    def test_window_boundaries_padding_and_tail(self):
        states = [np.array([[1., 0.], [3., 0.], [0., 2.], [999., 999.]]),
                  np.array([[0., 4.], [0., 99.]])]
        vectors = pool_windows(states, [3, 2], size=2)
        np.testing.assert_array_equal(vectors, [[2., 0.], [0., 3.]])
        self.assertEqual(adjacent_distance(vectors), 1.)
        self.assertIsNone(adjacent_distance(vectors[:1]))

    def test_distance_normalizes_and_rejects_invalid_vectors(self):
        self.assertEqual(adjacent_distance([[2., 0.], [3., 0.]]), 0.)
        for invalid in [[[0., 0.], [1., 0.]], [[float("nan"), 0.], [1., 0.]]]:
            with self.assertRaises(ValueError):
                adjacent_distance(invalid)


if __name__ == "__main__":
    unittest.main()
