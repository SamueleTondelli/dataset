import unittest

import pyarrow as pa

from experiments.seo.cluster_hq_subsets import top_indices


class TopSelectionChecks(unittest.TestCase):
    def test_exact_sizes_nested_selection_and_deterministic_ties(self):
        table = pa.table(dict(sample_id=["z", "b", "a", "d", "e"], hq_plus_score=[.1, .9, .9, .7, .2]))
        small = top_indices(table, .1)
        medium = top_indices(table, .25)
        large = top_indices(table, .5)
        self.assertEqual(small, [2])
        self.assertEqual(medium, [2, 1])
        self.assertEqual(large, [2, 1, 3])
        self.assertTrue(set(small) <= set(medium) <= set(large))

    def test_invalid_fractions_and_duplicate_ids_fail(self):
        table = pa.table(dict(sample_id=["a", "a"], hq_plus_score=[.2, .3]))
        with self.assertRaises(ValueError):
            top_indices(table, .5)
        for fraction in [0, -1, 1.1, float("nan")]:
            with self.assertRaises(ValueError):
                top_indices(table, fraction)


if __name__ == "__main__":
    unittest.main()
