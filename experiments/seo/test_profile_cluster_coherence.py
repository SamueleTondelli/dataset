"""Focused checks for scalable coherence and matched-cohort summaries."""

import unittest
import numpy as np
from chunk_coherence import pair_metrics
from profile_cluster_coherence import adjacent_stats, subset_rows, summary


class ClusterCoherenceTests(unittest.TestCase):
    def test_linear_adjacent_statistics_match_full_pair_calculation(self):
        rng = np.random.default_rng(42)
        vectors = rng.normal(size=(19, 12)) * rng.uniform(.5, 3, size=(19, 1))
        actual, distances = adjacent_stats(vectors)
        expected, matrix = pair_metrics(vectors)
        self.assertAlmostEqual(actual['distance'], expected['adjacent_distance'])
        self.assertAlmostEqual(actual['q90_distance'], expected['adjacent_q90_distance'])
        np.testing.assert_allclose(distances, 1 - np.diag(matrix, 1), atol=1e-14)

    def test_short_documents_have_missing_coherence_and_explicit_subsets(self):
        self.assertIsNone(adjacent_stats([])[0]['distance'])
        self.assertIsNone(adjacent_stats([[1., 0.]])[0]['distance'])
        rows = [{'chunk_distance': None, 'chunks': 1, 'gpt_fitting_domain': False},
                {'chunk_distance': .2, 'chunks': 2, 'gpt_fitting_domain': False},
                {'chunk_distance': .4, 'chunks': 5, 'gpt_fitting_domain': True}]
        self.assertEqual(len(subset_rows(rows, 'all')), 3)
        self.assertEqual(subset_rows(rows, 'eligible'), rows[1:])
        self.assertEqual(subset_rows(rows, 'unseen_domain'), rows[1:2])
        self.assertEqual(subset_rows(rows, 'four_chunks'), rows[2:])
        self.assertEqual(subset_rows(rows, 'four_to_seven'), rows[2:])

    def test_empty_summaries_do_not_create_nan_or_clean_scores(self):
        self.assertTrue(all(v is None for v in summary([]).values()))
        self.assertEqual(summary([1., 2., 3.])['median'], 2.)
        with self.assertRaises(ValueError):
            adjacent_stats([[0., 0.], [1., 0.]])


if __name__ == '__main__':
    unittest.main()
