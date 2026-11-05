import unittest
import shutil
import pyarrow as pa
import pyarrow.parquet as pq
import test_labeling_app as fixtures
from add_mined_salads import validated_reviews, apply


class ReviewImportTests(unittest.TestCase):
    def test_only_full_text_confirmed_salads_are_imported(self):
        docs = [{'review_id': i, 'sample_id': str(i)} for i in range(4)]
        reviews = [{'review_id': i, 'writing': w, 'review_scope': 'full_text', 'rationale': 'Observed writing evidence.'}
                   for i, w in enumerate(['word_salad', 'coherent', 'legible_bad', 'uncertain'])]
        self.assertEqual([r['sample_id'] for r in validated_reviews(reviews, docs)], ['0'])
        with self.assertRaises(ValueError): validated_reviews(reviews + reviews[:1], docs)
        with self.assertRaises(ValueError): validated_reviews([reviews[0] | {'review_scope': 'excerpt'}], docs)
        with self.assertRaises(ValueError): validated_reviews([reviews[0] | {'review_id': 99}], docs)
        with self.assertRaises(ValueError): validated_reviews([reviews[0] | {'rationale': ''}], docs)

    def test_atomic_import_preserves_other_rows_and_survives_store_reload(self):
        fixture = fixtures.LabelingTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        store = fixture.store
        # Make this synthetic fixture uniformly training in its raw metadata too.
        rows = pq.read_table(store.path).to_pylist()
        for row in rows: row['split'] = 'train'
        pq.write_table(pa.Table.from_pylist(rows), store.path)
        store.persist()
        output = fixture.root / 'mining'
        output.mkdir()
        shutil.copyfile(store.labels_path, output / 'labels_initial.parquet')
        pq.write_table(pa.Table.from_pylist([{'review_id': 0, 'doc_id': '0:0', 'sample_id': 'sample:0:0',
            'cluster': 10, 'text': 'Synthetic fixture salad', 'url': 'https://site0.example.test/0'}]), output / 'review_documents.parquet')
        pq.write_table(pa.Table.from_pylist([{'review_id': 0, 'writing': 'word_salad',
            'review_scope': 'full_text', 'rationale': 'Synthetic fixture decision.'}]), output / 'review_decisions.parquet')
        pq.write_table(pa.Table.from_pylist([{'sample_id': 'sample:0:0', 'gpt_score': 1.,
            'chunk_distance': .2}]), output / 'review_selection.parquet')
        before = {r['doc_id']: r for r in pq.read_table(store.labels_path).to_pylist()}
        apply(output, fixture.workspace, {'example.test': 'train'})
        reloaded = fixtures.Store(fixture.workspace)
        after = {r['doc_id']: r for r in pq.read_table(reloaded.labels_path).to_pylist()}
        self.assertEqual(after['0:0']['label'], 'word_salad')
        self.assertEqual(after['0:0']['reviewer'], 'assistant')
        for key in before:
            if key != '0:0': self.assertEqual(after[key], before[key])
        self.assertEqual(reloaded.decision('document', '0:0')['reviewed_ids'], ['0:0'])


if __name__ == '__main__': unittest.main()
