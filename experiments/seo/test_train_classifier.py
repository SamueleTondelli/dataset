"""Focused checks for ID alignment, domain isolation and checkpoint inference."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import torch

from train_classifier import (align_labels, build_model, checkpoint, class_weights,
                              fit, load_model, make_splits, probabilities, training_candidates)


class ClassifierTests(unittest.TestCase):
    def test_reserved_domains_are_excluded_even_when_cluster_labeled(self):
        rows=[{'label':'good_text','split':'train'},
              {'label':'word_salad','split':'evaluation'},
              {'label':None,'split':'train'},
              {'label':'mixed','split':'train'},
              {'label':'legible_bad','split':'train'}]
        np.testing.assert_array_equal(training_candidates(rows),[True,False,False,False,True])

    def test_join_uses_ids_and_rejects_inconsistent_pairs(self):
        embeddings=pa.table({'original_id':['b','a'],'sample_id':['sb','sa']})
        labels=pa.table({'doc_id':['a','b'],'sample_id':['sa','sb']})
        np.testing.assert_array_equal(align_labels(labels,embeddings),[1,0])
        with self.assertRaises(ValueError):
            align_labels(pa.table({'doc_id':['a'],'sample_id':['sb']}),embeddings)
        with self.assertRaises(ValueError):
            align_labels(pa.table({'doc_id':['missing'],'sample_id':['x']}),embeddings)

    def test_split_is_reproducible_and_keeps_whole_domains_together(self):
        groups=np.repeat([f'domain{i}' for i in range(60)],4)
        y=np.repeat(np.arange(60)%3,4)
        a=make_splits(y,groups,42);b=make_splits(y,groups,42)
        np.testing.assert_array_equal(a,b)
        for group in set(groups):self.assertEqual(len(set(a[groups==group])),1)
        self.assertEqual(set(a),{'train','validation','test'})

    def test_class_weighting_uses_only_given_training_counts(self):
        y=torch.tensor([0]*2+[1]*8+[2]*32)
        np.testing.assert_allclose(class_weights(y,'none').numpy(),[1,1,1])
        weights=class_weights(y,'balanced')
        self.assertAlmostEqual(float(weights[0]/weights[2]),16)
        self.assertAlmostEqual(float(class_weights(y,'sqrt')[0]/class_weights(y,'sqrt')[2]),4)

    def test_reference_domain_partitions_remain_fixed(self):
        groups=np.repeat([f'domain{i}' for i in range(90)],3)
        y=np.tile(np.arange(3),90)
        reference={f'domain{i}':('test','validation','train')[i%3] for i in range(45)}
        a=make_splits(y,groups,42,reference)
        for i in range(45): self.assertEqual(set(a[groups==f'domain{i}']),{reference[f'domain{i}']})
        np.testing.assert_array_equal(a,make_splits(y,groups,42,reference))
        for group in set(groups): self.assertEqual(len(set(a[groups==group])),1)

    def test_fit_learns_and_checkpoint_roundtrip_preserves_predictions(self):
        torch.set_num_threads(1)
        x=torch.eye(3).repeat_interleave(20,dim=0);y=torch.arange(3).repeat_interleave(20)
        config={'hidden':[16],'dropout':0.,'lr':.02,'weight_decay':0.,'class_weight':'none'}
        result,_=fit(config,42,x,y,x,y.numpy(),60,10,60)
        self.assertGreater(result['validation']['macro_f1'],.95)
        model=build_model(3,config);model.load_state_dict(result['state_dict'])
        embedding={'id':'fixture','revision':'1','prefix':'','pooling':'mean'}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model.pt';torch.save(checkpoint(result,3,embedding),p)
            restored,saved=load_model(p,'cpu',embedding)
            np.testing.assert_allclose(probabilities(model,x),probabilities(restored,x),atol=1e-7)
            self.assertEqual(saved['classes'],['word_salad','legible_bad','good_text'])
            with self.assertRaises(ValueError):load_model(p,'cpu',embedding|{'revision':'different'})


if __name__=='__main__':unittest.main()
