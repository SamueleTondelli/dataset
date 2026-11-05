from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).parent))
from report_fasttext import validation_cutoff, writing_metrics


class ReportTests(unittest.TestCase):
    def test_threshold_budget_and_conservative_ties(self):
        rows=[{'label':'good_text'} for _ in range(100)]+[{'label':'word_salad'}]*3
        risk=np.array([0.]*99+[4.,3.,4.,5.])
        gate=validation_cutoff(rows,risk)
        self.assertEqual(gate['cutoff'],0.)
        self.assertEqual(gate['validation_word_flagged'],3)
        self.assertEqual(gate['validation_non_word_flagged'],1)
        # With only 99 non-word pages, no false positive is allowed.
        gate=validation_cutoff(rows[1:],risk[1:])
        self.assertEqual(gate['cutoff'],4.)
        self.assertEqual(gate['validation_word_flagged'],1)
        self.assertEqual(gate['validation_non_word_flagged'],0)

    def test_word_flag_is_distinct_from_non_good_and_mixed_excluded(self):
        rows=[{'writing':'word_salad','quality':'word_salad'},
              {'writing':'coherent','quality':'content_bearing'},
              {'writing':'mixed','quality':'mixed'}]
        z=np.array([[0.,2.,1.],[2.,0.,1.],[9.,0.,0.]])
        p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        result=writing_metrics(rows,z,p,0.)
        self.assertEqual(result['documents'],2)
        self.assertEqual(result['argmax_word_salad']['word_salad_caught'],0)
        self.assertEqual(result['argmax_non_good']['word_salad_caught'],1)
        self.assertEqual(result['argmax_word_salad']['content_bearing_flagged'],1)


if __name__=='__main__':unittest.main()
