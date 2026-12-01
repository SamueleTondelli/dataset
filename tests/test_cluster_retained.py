import unittest

import numpy as np
import pyarrow as pa

from experiments.seo.cluster_retained import align_vectors, stability


class ClusteringChecks(unittest.TestCase):
    def test_vector_join_checks_identity_text_and_order(self):
        table = pa.table(dict(sample_id=["a", "b"], original_id=["A", "B"], text=["uno", "due"],
            embedding=pa.FixedSizeListArray.from_arrays(pa.array([1., 0., 0., 1.], type=pa.float32()), 2)))
        rows = [dict(sample_id="b", original_id="B", text="due"), dict(sample_id="a", original_id="A", text="uno")]
        np.testing.assert_array_equal(align_vectors(rows, table), [[0., 1.], [1., 0.]])
        with self.assertRaises(ValueError):
            align_vectors([rows[0], rows[0]], table)
        with self.assertRaises(ValueError):
            align_vectors([rows[0] | {"text": "changed"}], table)

    def test_seed_matching_counts_noise_in_full_cluster_sizes(self):
        a = np.array([0, 0, 1, 1, -1])
        identical, _ = stability(a, np.array([5, 5, 6, 6, -1]))
        self.assertEqual(identical["weighted_best_jaccard"], 1.)
        self.assertEqual(identical["ari_all"], 1.)
        result, matches = stability(a, np.array([3, -1, 4, 4, 3]))
        self.assertAlmostEqual(result["weighted_best_jaccard"], 2 / 3)
        self.assertEqual(result["both_assigned_fraction"], .6)
        self.assertEqual(matches[0]["noise_in_other"], 1)


if __name__ == "__main__":
    unittest.main()
