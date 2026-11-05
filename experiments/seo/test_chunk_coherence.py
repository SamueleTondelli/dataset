"""Checks for exact chunk boundaries and document pair statistics."""

import unittest
import numpy as np
from chunk_coherence import fixed_chunks, sentence_chunks, pair_metrics, tokenizer, encode


class ChunkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok=tokenizer()

    def test_fixed_chunks_preserve_exact_source_token_partition(self):
        text='Oggi parliamo di libri, musica e cultura. '*30
        original=encode(text,self.tok)
        content=[i for i,m in zip(original['input_ids'],original['content_mask']) if m]
        rows,total,tail=fixed_chunks(text,self.tok,64)
        actual=[i for r in rows for i,m in zip(r['input_ids'],r['content_mask']) if m]
        self.assertEqual(actual,content[:len(rows)*64])
        self.assertEqual(total,len(content))
        self.assertEqual(tail,len(content)%64)
        for r in rows:
            self.assertEqual(sum(r['content_mask']),64)
            self.assertEqual(r['input_ids'][0],self.tok.bos_token_id)
            self.assertEqual(r['input_ids'][-1],self.tok.eos_token_id)
        self.assertFalse(fixed_chunks('Ciao.',self.tok,64)[0])

    def test_sentence_groups_do_not_split_sentences_or_duplicate_tail(self):
        text='Prima frase. Seconda frase! Terza frase? Quarta frase. Quinta frase.'
        rows,total,tail=sentence_chunks(text,self.tok,3)
        self.assertEqual((total,tail,len(rows)),(5,2,1))
        self.assertEqual(rows[0]['text'],'Prima frase. Seconda frase! Terza frase?')

    def test_pair_statistics_distinguish_adjacent_and_distant(self):
        vectors=[[1.,0.],[1.,0.],[0.,1.]]
        metrics,cos=pair_metrics(vectors)
        self.assertAlmostEqual(metrics['adjacent_distance'],.5)
        self.assertAlmostEqual(metrics['all_pair_distance'],2/3)
        self.assertAlmostEqual(metrics['distant_distance'],1.)
        self.assertAlmostEqual(metrics['locality_contrast'],.5)
        self.assertEqual(metrics['pairs'],3)
        self.assertTrue(np.allclose(np.diag(cos),1.))
        scaled,_=pair_metrics([[2.,0.],[3.,0.],[0.,4.]])
        self.assertEqual(metrics,scaled)
        two,_=pair_metrics(vectors[:2])
        self.assertIsNone(two['distant_distance'])


if __name__=='__main__':
    unittest.main()
