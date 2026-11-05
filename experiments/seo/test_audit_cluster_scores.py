"""Checks for score direction, tied confidence and binary-audit accounting."""
import unittest
import numpy as np
from audit_cluster_scores import apply_rule,select_rule,confusion


class ScoreAuditTests(unittest.TestCase):
    def test_frozen_rule_needs_only_scores_and_strictly_respects_boundary(self):
        rows=[{'good_word_margin':.2},{'good_word_margin':1.},{'good_word_margin':5.}]
        rule={'feature':'good_word_margin','risk_cutoff':-1.}
        np.testing.assert_array_equal(apply_rule(rows,rule),[True,False,False])

    def test_tied_scores_cannot_invent_discrimination(self):
        rows=[{'writing':w,'p_good':1.,'good_word_margin':20.,'good_next_margin':20.,'entropy':0.}
              for w in ['coherent']*20+['word_salad']*3]
        rule,_=select_rule(rows)
        self.assertEqual(rule['recall'],0)
        self.assertEqual(rule['coherent_false_rejects'],0)
        self.assertFalse(apply_rule(rows,rule).any())

    def test_discovery_false_reject_budget_and_label_accounting(self):
        rows=[]
        for p,w in [(x,'coherent') for x in np.linspace(.9,1.,20)]+[(.55,'word_salad'),(.7,'word_salad')]:
            rows.append({'writing':w,'quality':'word_salad' if w=='word_salad' else 'content_bearing',
                         'p_good':p,'good_word_margin':p*10,'good_next_margin':p*10,'entropy':1-p})
        rule,_=select_rule(rows);counts=confusion(rows,apply_rule(rows,rule))
        self.assertEqual(counts['word_salad_caught'],2)
        self.assertEqual(counts['coherent_false_rejects'],0)
        with self.assertRaises(ValueError):confusion([{'writing':'mixed','quality':'mixed'}],[False])


if __name__=='__main__':unittest.main()
