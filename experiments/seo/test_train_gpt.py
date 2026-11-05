"""Verify GPT initialization, causal/padded likelihoods and scheduled resume."""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

import train_gru as shared
from train_gpt import GPTLM, configs, learning_rate, optimizer


class GPTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_initialization_scales_norms_biases_and_unique_tied_head(self):
        shared.seed_all(42)
        model = GPTLM(4096, width=128, layers=4, heads=4, context=32)
        self.assertAlmostEqual(float(model.token_embedding.weight.detach().std()), .02, delta=.0002)
        self.assertAlmostEqual(float(model.position_embedding.weight.detach().std()), .02, delta=.001)
        for block in model.blocks:
            for weight in [block.attention.out.weight, block.down.weight]:
                self.assertAlmostEqual(float(weight.detach().std()), .02 / math.sqrt(8), delta=.0003)
        for module in model.modules():
            if isinstance(module, nn.LayerNorm):
                torch.testing.assert_close(module.weight, torch.ones_like(module.weight))
                torch.testing.assert_close(module.bias, torch.zeros_like(module.bias))
            elif isinstance(module, nn.Linear):
                torch.testing.assert_close(module.bias, torch.zeros_like(module.bias))
        self.assertEqual(len(list(model.parameters())), len({id(p) for p in model.parameters()}))
        self.assertFalse(any('head' in name for name, _ in model.named_parameters()))
        model.eval()(torch.tensor([[1, 3, 4]])).sum().backward()
        # An embedding row absent from inputs receives output-head gradients.
        self.assertGreater(float(model.token_embedding.weight.grad[100].abs().sum()), 0.)

    def test_causality_right_padding_and_eval_dropout(self):
        shared.seed_all(7)
        model = GPTLM(16, width=16, layers=2, heads=4, context=8, dropout=.5).eval()
        a = torch.tensor([[1, 3, 4, 5]])
        b = torch.tensor([[1, 3, 7, 6]])
        torch.testing.assert_close(model(a)[:, :2], model(b)[:, :2])
        torch.testing.assert_close(model(a), model(a), atol=0., rtol=0.)
        docs = [[3, 4, 5], [], [7] * 12]
        np.testing.assert_allclose(shared.losses(model, docs, 8, batch_size=1, device='cpu'),
                                  shared.losses(model, docs, 8, batch_size=8, device='cpu'), rtol=1e-6)

    def test_eos_tail_padding_uniform_logits(self):
        model = GPTLM(8, width=8, layers=1, heads=2, context=3)
        for parameter in model.parameters():
            parameter.data.zero_()
        np.testing.assert_allclose(shared.losses(model, [[3] * 8, [4], []], 3, device='cpu'),
                                  [3., 3., 3.], rtol=1e-6)

    def test_context_and_head_constraints(self):
        with self.assertRaises(ValueError):
            GPTLM(8, width=7, heads=2)
        with self.assertRaises(ValueError):
            GPTLM(8, width=8, heads=2, context=3)(torch.ones(1, 4, dtype=torch.long))

    def test_decay_groups_and_token_schedule(self):
        cfg = configs()[0]
        model = GPTLM(16, width=16, heads=4, layers=1)
        opt = optimizer(model, cfg, 'cpu')
        seen = set()
        for group in opt.param_groups:
            for parameter in group['params']:
                self.assertNotIn(id(parameter), seen)
                seen.add(id(parameter))
                self.assertEqual(group['weight_decay'], cfg['weight_decay'] if parameter.ndim >= 2 else 0.)
        self.assertEqual(seen, {id(p) for p in model.parameters()})
        self.assertEqual(learning_rate(cfg, 0), 0.)
        self.assertEqual(learning_rate(cfg, cfg['warmup_tokens']), cfg['lr'])
        self.assertAlmostEqual(learning_rate(cfg, cfg['decay_tokens']), cfg['lr'] * .1)
        self.assertAlmostEqual(learning_rate(cfg, cfg['decay_tokens'] + 100), cfg['lr'] * .1)

    def test_resume_matches_uninterrupted_scheduled_updates(self):
        cfg = configs()[0] | dict(id='resume', width=8, heads=2, layers=2,
            context=3, batch_size=2, dropout=.2, warmup_tokens=6, decay_tokens=100)
        docs = [[3, 4, 5, 6], [4, 6, 7], [5, 3]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            def train(folder, budget):
                return shared.train_model(path / folder, cfg, 'good', docs, budget,
                    8, 42, 'cpu', GPTLM, optimizer, learning_rate)
            _, first = train('resume', 9)
            target = first['seen_tokens'] + 14
            resumed, _ = train('resume', target)
            direct, _ = train('direct', target)
            for actual, expected in zip(resumed.parameters(), direct.parameters()):
                torch.testing.assert_close(actual, expected, atol=0., rtol=0.)


if __name__ == '__main__':
    unittest.main()
