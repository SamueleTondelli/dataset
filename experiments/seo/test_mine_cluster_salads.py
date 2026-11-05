import hashlib
import unittest
from mine_cluster_salads import eligible_label, target_split


class MiningBoundaryTests(unittest.TestCase):
    def test_reference_and_reserved_domains_are_protected(self):
        row = {'split': 'train', 'split_group': 'example.it', 'source': None, 'label': None, 'reviewer': None}
        self.assertTrue(eligible_label(row, {'example.it': 'train'}))
        for split in ['test', 'validation']:
            self.assertFalse(eligible_label(row, {'example.it': split}))
        self.assertFalse(eligible_label(row | {'split': 'evaluation'}, {'example.it': 'train'}))

    def test_existing_user_and_individual_decisions_are_protected(self):
        row = {'split': 'train', 'split_group': 'example.it', 'source': None, 'label': None, 'reviewer': None}
        reference = {'example.it': 'train'}
        for change in [{'source': 'document'}, {'source': 'domain'}, {'reviewer': 'user'}, {'label': 'word_salad'}]:
            self.assertFalse(eligible_label(row | change, reference))
        self.assertTrue(eligible_label(row | {'source': 'cluster', 'reviewer': 'assistant', 'label': 'good_text'}, reference))

    def test_new_domain_assignment_matches_classifier_hash(self):
        row = {'split': 'train', 'split_group': 'nuovo.it'}
        fold = int.from_bytes(hashlib.sha256(b'42:nuovo.it').digest()[:8], 'big') % 5
        self.assertEqual(target_split(row, {}), {0: 'test', 1: 'validation'}.get(fold, 'train'))


if __name__ == '__main__': unittest.main()
