"""Focused checks for max-logit filtering and ID-based cluster comparison."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from filter_classifier import align_assignments, retention_mask


class FilteringTests(unittest.TestCase):
    def test_max_logit_keeps_only_good_even_at_low_margin(self):
        logits=np.array([[7.,2.,6.],[1.,4.,3.],[0.,0.,.0001],[-5.,-2.,-1.]])
        assigned,keep=retention_mask(logits)
        np.testing.assert_array_equal(assigned,[0,1,2,2])
        np.testing.assert_array_equal(keep,[False,False,True,True])
        # No confidence threshold or probabilities enter this rule.
        np.testing.assert_array_equal(retention_mask(logits+100)[1],keep)
        self.assertFalse(retention_mask([[1.,1.,1.]])[1][0])

    def test_bad_logit_shape_and_nonfinite_values_are_rejected(self):
        for logits in ([[1.,2.]],[[1.,np.nan,3.]],[[np.inf,2.,3.]]):
            with self.assertRaises(ValueError):retention_mask(logits)

    def test_cluster_alignment_uses_sample_id_and_preserves_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'assignments.parquet'
            pq.write_table(pa.table({'sample_id':['b','a','c'],'cluster':[7,-1,3]}),path)
            np.testing.assert_array_equal(align_assignments(['a','c','b'],path),[-1,3,7])
            with self.assertRaises(ValueError):align_assignments(['missing'],path)
            pq.write_table(pa.table({'sample_id':['a','a'],'cluster':[1,2]}),path)
            with self.assertRaises(ValueError):align_assignments(['a'],path)


if __name__=='__main__':unittest.main()
