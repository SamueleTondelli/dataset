"""Checks for likelihood accounting, causality, boundaries and checkpoint resume."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from train_gru import GRULM, collate, configs, losses, metrics, segments, threshold, train_model


class GRUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_segments_cover_every_target_once_and_no_cross_document(self):
        chunks = segments([[3, 4, 5, 6], [7], []], 2)
        self.assertEqual(chunks, [(0, [1, 3], [3, 4]), (0, [4, 5], [5, 6]),
                                  (0, [6], [2]), (1, [1, 7], [7, 2]), (2, [1], [2])])
        x, y = collate([chunks[0], chunks[-1]], 'cpu')
        self.assertEqual(y.tolist(), [[3, 4], [2, -100]])

    def test_uniform_logits_eos_and_padding_match_exact_loss(self):
        model = GRULM(8, embedding=4, hidden=6, dropout=0.)
        for parameter in model.parameters():
            parameter.data.zero_()
        np.testing.assert_allclose(losses(model, [[3, 4, 5], [6], []], 2, device='cpu'),
                                   [3., 3., 3.], rtol=1e-6)

    def test_causal_and_batch_invariant(self):
        torch.manual_seed(7)
        model = GRULM(8, embedding=4, hidden=6, dropout=0.).eval()
        a, b = torch.tensor([[1, 3, 4, 5]]), torch.tensor([[1, 3, 7, 6]])
        torch.testing.assert_close(model(a)[:, :2], model(b)[:, :2])
        docs = [[3, 4, 5], [], [7] * 8]
        np.testing.assert_allclose(losses(model, docs, 3, batch_size=1, device='cpu'),
                                   losses(model, docs, 3, batch_size=8, device='cpu'), rtol=1e-6)

    def test_threshold_matches_brute_f1_and_strict_ties(self):
        y, s = np.array([0, 0, 1, 1, 0, 1]), np.array([0., 1., 1., 2., 3., 4.])
        cut = threshold(y, s)
        possible = [-1., .5, 1.5, 2.5, 3.5, 4.]
        self.assertEqual(metrics(y, s, cut)['macro_f1'], max(metrics(y, s, c)['macro_f1'] for c in possible))
        high = threshold(y, s, True)
        self.assertEqual(metrics(y, s, high)['good_flagged'], 0)

    def test_resume_matches_uninterrupted_updates(self):
        cfg = configs()[0] | dict(id='test', embedding=4, hidden=6, context=3, batch_size=2, dropout=.2)
        docs = [[3, 4, 5, 6], [4, 6, 7], [5, 3]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            _, first = train_model(path / 'resume', cfg, 'good', docs, 9, 8, 42, 'cpu')
            target = first['seen_tokens'] + 9
            resumed, _ = train_model(path / 'resume', cfg, 'good', docs, target, 8, 42, 'cpu')
            direct, _ = train_model(path / 'direct', cfg, 'good', docs, target, 8, 42, 'cpu')
            for actual, expected in zip(resumed.parameters(), direct.parameters()):
                torch.testing.assert_close(actual, expected, atol=0., rtol=0.)


if __name__ == '__main__':
    unittest.main()
