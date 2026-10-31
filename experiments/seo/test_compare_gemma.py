"""Check reproducible paired sampling without an encoder download."""
import unittest
import numpy as np
from compare_gemma import choose_rows

class PairSamplingTests(unittest.TestCase):
    def test_source_balancing_is_seeded_without_duplicates(self):
        groups=['A']*30+['B']*34
        a=choose_rows(groups,20,42);b=choose_rows(groups,20,42)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(len(set(a)),20)
        self.assertEqual([sum(np.asarray(groups)[a]==c) for c in ['A','B']],[10,10])
        self.assertFalse(np.array_equal(a,choose_rows(groups,20,43)))
        np.testing.assert_array_equal(choose_rows(groups,64,42),np.arange(64))
    def test_oversized_and_empty_samples_fail(self):
        for size in [0,5]:
            with self.assertRaises(ValueError):choose_rows(['A','A','B','B'],size,42)

if __name__=='__main__':unittest.main()
