"""Checks that unsupervised components do not invent labels or reverse ordering."""
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from profile_cluster_logits import fit_mixtures, low_component
from analyze_cluster_distributions import summary


class DistributionTests(unittest.TestCase):
    def test_unimodal_control_produces_no_low_component(self):
        x=np.random.default_rng(12).normal(15,2,800)
        model,_=fit_mixtures(x)
        self.assertEqual(model.n_components,1)
        self.assertFalse(low_component(model,x).any())

    def test_distinct_modes_are_recovered_without_quality_labels(self):
        rng=np.random.default_rng(9)
        x=np.r_[rng.normal(1,.12,200),rng.normal(8,.4,400)]
        model,_=fit_mixtures(x)
        self.assertEqual(model.n_components,2)
        np.testing.assert_array_equal(low_component(model,x),np.arange(600)<200)

    def test_mixed_writing_is_not_counted_as_word_salad(self):
        rows=[{'writing':'word_salad','quality':'word_salad'},
              {'writing':'coherent','quality':'content_bearing'},
              {'writing':'mixed','quality':'mixed'}]
        s=summary(rows,[True,True,True])
        self.assertEqual(s['word_salad_in_low'],1)
        self.assertEqual(s['coherent_in_low'],1)
        self.assertEqual(s['mixed'],1)
        self.assertEqual(s['content_bearing_in_low'],1)


if __name__=='__main__':
    with threadpool_limits(limits=1):unittest.main()
