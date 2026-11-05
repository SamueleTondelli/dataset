"""Check the user's exhaustive whitelist import rule before updating labels."""
import unittest
from update_loan_labels import reviewed_labels


class LoanReviewTests(unittest.TestCase):
    def test_good_whitelist_and_complement(self):
        self.assertEqual(reviewed_labels(['a','b','c'],['b']),
                         {'a':'word_salad','b':'good_text','c':'word_salad'})
        for cluster,good in [(['a'],['x']),(['a','a'],[]),(['a'],['a','a']),([],[])]:
            with self.assertRaises(ValueError): reviewed_labels(cluster,good)


if __name__=='__main__': unittest.main()
