"""Checks for held-out isolation, score units and threshold selection."""
import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from train_ngram import normalize,sketch,sketch_jaccard,exclude_copies,split_domain,score_ids,choose_threshold


class NgramTests(unittest.TestCase):
    def test_existing_domain_partition_is_preserved(self):
        self.assertEqual(split_domain('heldout.it',{'heldout.it':'test'}),'test')
        self.assertEqual(split_domain('new.it',{}),split_domain('new.it',{}))

    def test_copy_check_catches_exact_and_near_copies_without_labels(self):
        text=' '.join(f'word{i}' for i in range(200))
        near=text.replace('word100','changed100')
        def row(key,t):
            t=normalize(t)
            return {'sample_id':key,'normalized_text':t,'text_sha256':hashlib.sha256(t.encode()).hexdigest(),
                    'label':'word_salad','label_origin':'canonical'}
        held=[row('held',text)]
        training=[row('exact',text.upper()),row('near',near),row('other',' '.join(f'other{i}' for i in range(200)))]
        clean,removed=exclude_copies(training,held)
        self.assertEqual([r['sample_id'] for r in clean],['other'])
        self.assertEqual({r['sample_id'] for r in removed},{'exact','near'})
        self.assertGreaterEqual(sketch_jaccard(sketch(text),sketch(near)),.8)

    def test_model_loss_converts_log10_to_bits_and_counts_eos_once(self):
        class Dummy:
            def score(self,text,bos,eos):
                self.assertions=(text,bos,eos)
                return -3*np.log10(2)
        model=Dummy();s=score_ids([3,4],{'lm':model},{'u':np.array([0,0,1,1,1.])})
        self.assertAlmostEqual(s['lm'],1.)
        self.assertAlmostEqual(s['u_1'],1.)
        self.assertEqual(model.assertions,('3 4',True,True))

    def test_thresholds_respect_ties_and_false_positive_budget(self):
        y=np.array([0,0,0,1,1]);s=np.array([0.,1.,1.,2.,3.])
        cut=choose_threshold(y,s)
        self.assertEqual(f1_score(y,s>cut,average='macro'),1.)
        high=choose_threshold(y,s,True)
        self.assertFalse(((s>high)&(y==0)).any())
        tied=np.ones(5);t=choose_threshold(y,tied,True)
        self.assertFalse((tied>t).any())


if __name__=='__main__':unittest.main()
