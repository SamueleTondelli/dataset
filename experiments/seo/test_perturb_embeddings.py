"""Focused checks for protected tokens and reproducible perturbations."""

import unittest
import numpy as np

from perturb_embeddings import METHODS, encode, make_variant, sentences, tokenizer


class PerturbTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok=tokenizer()
        text='Questa è una frase semplice. Oggi parliamo di libri e di musica. La lettura rende piacevole la giornata.'
        cls.unit={'unit_id':'test','sample_id':'test','scope':'test','writing':'coherent',
                  'cluster':0,'text':text,'sentences':sentences(text)}

    def test_zero_rate_is_identity_for_all_methods(self):
        original=encode(self.unit['text'],self.tok)
        for method in METHODS:
            v=make_variant(self.unit,method,0.,0,self.tok)
            for key in original:self.assertEqual(v[key],original[key],(method,key))
            self.assertEqual(v['removed_fraction'],0.)

    def test_pad_and_mask_share_positions_but_have_distinct_attention(self):
        original=encode(self.unit['text'],self.tok)
        pad=make_variant(self.unit,'pad_hide',.25,0,self.tok)
        mask=make_variant(self.unit,'mask_tokens',.25,0,self.tok)
        positions=[i for i,(a,b) in enumerate(zip(original['content_mask'],pad['content_mask'])) if a!=b]
        self.assertGreater(len(positions),0)
        self.assertEqual(pad['content_mask'],mask['content_mask'])
        for i in range(len(original['input_ids'])):
            if i in positions:
                self.assertEqual(pad['input_ids'][i],self.tok.pad_token_id)
                self.assertEqual(mask['input_ids'][i],self.tok.mask_token_id)
                self.assertEqual(pad['attention_mask'][i],0)
                self.assertEqual(mask['attention_mask'][i],1)
            else:
                self.assertEqual(pad['input_ids'][i],original['input_ids'][i])
                self.assertEqual(mask['input_ids'][i],original['input_ids'][i])

    def test_seeded_reproducibility_and_nonempty_content(self):
        for method in METHODS:
            a=make_variant(self.unit,method,.5,4,self.tok)
            b=make_variant(self.unit,method,.5,4,self.tok)
            self.assertEqual(a,b)
            self.assertGreater(sum(a['content_mask']),0)
            self.assertEqual(a['input_ids'][0],self.tok.bos_token_id)
            self.assertEqual(a['input_ids'][-1],self.tok.eos_token_id)

    def test_sentence_deletion_retains_complete_sentences(self):
        text=' '.join(['Questa è una frase semplice.']*12)
        unit=self.unit|{'text':text,'sentences':sentences(text)}
        v=make_variant(unit,'sentence_delete',.25,2,self.tok)
        self.assertEqual(v['variant_text'].count('Questa è una frase semplice.'),9)
        self.assertTrue(v['within_budget'])

    def test_cosine_drift_and_pairwise_dispersion_known_vectors(self):
        from report_semantic_stability import metrics
        result=metrics([1.,0.],[[1.,0.],[0.,1.]])
        self.assertAlmostEqual(result['drift'],.5)
        self.assertAlmostEqual(result['dispersion'],1.)
        self.assertAlmostEqual(result['similarity_std'],.5)
        same=metrics([1.,0.],[[2.,0.],[3.,0.]])
        self.assertAlmostEqual(same['drift'],0.)
        self.assertAlmostEqual(same['dispersion'],0.)


if __name__=='__main__':unittest.main()
