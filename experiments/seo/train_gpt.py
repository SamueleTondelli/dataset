"""Small, explicitly initialized paired causal transformers on frozen SP corpora."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil

import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

import train_gru as shared

ROOT = shared.ROOT
SOURCE = shared.DEFAULT
DEFAULT = ROOT / 'artifacts/seo-classifier/gpt-sentencepiece-v1'
SCHEDULE = [(1_000_000, 14), (4_000_000, 6), (12_000_000, 3), (24_000_000, 2)]


class CausalAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.head_dim, self.dropout = heads, width // heads, dropout
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = [part.view(b, t, self.heads, self.head_dim).transpose(1, 2)
                   for part in self.qkv(x).chunk(3, dim=-1)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                          dropout_p=self.dropout if self.training else 0.)
        return self.residual_dropout(self.out(y.transpose(1, 2).contiguous().view(b, t, c)))


class Block(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.ln_attention = nn.LayerNorm(width, eps=1e-5)
        self.attention = CausalAttention(width, heads, dropout)
        self.ln_mlp = nn.LayerNorm(width, eps=1e-5)
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(4 * width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.attention(self.ln_attention(x))
        return x + self.dropout(self.down(F.gelu(self.up(self.ln_mlp(x)), approximate='tanh')))


class GPTLM(nn.Module):
    def __init__(self, vocab, width=192, layers=2, heads=3, context=128,
                 dropout=.1, **unused):
        super().__init__()
        if width % heads or min(layers, heads, context, width) < 1:
            raise ValueError('Positive dimensions required; width must be divisible by heads')
        self.context, self.layers = context, layers
        self.token_embedding = nn.Embedding(vocab, width)
        self.position_embedding = nn.Embedding(context, width)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(width, heads, dropout) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(width, eps=1e-5)
        self.apply(self._initialize)
        # Each block adds two residual branches. Scale their output projections.
        for block in self.blocks:
            nn.init.normal_(block.attention.out.weight, mean=0., std=.02 / math.sqrt(2 * layers))
            nn.init.normal_(block.down.weight, mean=0., std=.02 / math.sqrt(2 * layers))
        # F.linear below shares this one parameter; no second head initialization.

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, mean=0., std=.02)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, ids):
        if ids.size(1) > self.context:
            raise ValueError('Sequence exceeds configured GPT context')
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.dropout(self.token_embedding(ids) + self.position_embedding(positions))
        for block in self.blocks:
            x = block(x)
        return F.linear(self.final_norm(x), self.token_embedding.weight)


def optimizer(model, cfg, device):
    # Decay matrix weights (including tied embeddings), never LayerNorm/biases.
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW([{'params': decay, 'weight_decay': cfg['weight_decay']},
                              {'params': no_decay, 'weight_decay': 0.}],
                             lr=cfg['lr'], betas=(.9, .95), eps=1e-8,
                             fused=device == 'cuda')


def learning_rate(cfg, seen):
    if seen <= cfg['warmup_tokens']:
        return cfg['lr'] * seen / cfg['warmup_tokens']
    progress = min(1., (seen - cfg['warmup_tokens']) /
                   (cfg['decay_tokens'] - cfg['warmup_tokens']))
    return cfg['lr'] * (.1 + .9 * .5 * (1 + math.cos(math.pi * progress)))


def configs():
    base = dict(pair='gold_large_good', width=192, layers=2, heads=3, dropout=.1,
                lr=.001, weight_decay=.1, batch_size=32, context=128,
                warmup_tokens=250_000, decay_tokens=24_000_000)
    changes = [{}, {'lr': .0003}, {'lr': .003}, {'dropout': 0.}, {'dropout': .2},
               {'weight_decay': .01}, {'batch_size': 16}, {'batch_size': 64},
               {'context': 256}, {'context': 512}, {'layers': 1}, {'layers': 4},
               {'width': 128, 'heads': 4, 'layers': 1},
               {'width': 256, 'heads': 4, 'layers': 4}]
    return [{'id': f'trial{i:02}', **base, **change} for i, change in enumerate(changes)]


def snapshot(output):
    paths = [Path(__file__), Path(__file__).with_name('train_gru.py'),
             Path(__file__).with_name('test_train_gpt.py'), Path(__file__).with_name('run_gpt_sweep.py'),
             Path(__file__).with_name('GPT.md'), ROOT / 'pyproject.toml', ROOT / 'uv.lock']
    for path in paths:
        if path.exists():
            shutil.copyfile(path, output / 'inputs' / path.name)
    return {str(p.relative_to(ROOT)): shared.digest(p) for p in paths if p.exists()}


def prepare(source, output):
    if output.exists():
        raise ValueError('Use a fresh output directory')
    original = json.loads((source / 'manifest.json').read_text())
    output.mkdir(parents=True)
    (output / 'inputs').mkdir()
    inputs = {}
    for name in ['sentencepiece.model', 'training_documents.parquet',
                 'evaluation_documents.parquet', 'tokens.parquet']:
        checksum = shared.digest(source / name)
        assert checksum == original['outputs'][name], name
        inputs[name] = {'path': str((source / name).resolve()), 'sha256': checksum}
        shutil.copyfile(source / name, output / name)
    shutil.copyfile(source / 'manifest.json', output / 'inputs/source_gru_manifest.json')
    inputs['source_manifest'] = {'path': str((source / 'manifest.json').resolve()),
                                 'sha256': shared.digest(source / 'manifest.json')}
    rows = pq.read_table(output / 'tokens.parquet').to_pylist()
    train = [r for r in rows if r['split'] == 'train']
    heldout = [r for r in rows if r['split'] == 'evaluation']
    assert all(r['classifier_split'] == 'train' and not r['audit_domain'] for r in train)
    assert not {r['split_group'] for r in train}.intersection(r['split_group'] for r in heldout)
    counts = []
    for cfg in configs():
        shared.seed_all(42)
        counts.append({'id': cfg['id'], 'parameters_per_lm': sum(p.numel() for p in GPTLM(original['vocab'], **cfg).parameters())})
    manifest = {'status': 'prepared', 'created_at': datetime.now(timezone.utc).isoformat(),
        'model_family': 'small_gpt', 'seed': 42, 'source': str(source.resolve()),
        'inputs': inputs, 'source_files': snapshot(output), 'vocab': original['vocab'],
        'tokenizer_sha256': original['tokenizer_sha256'], 'provenance': original['provenance'],
        'corpora': original['corpora'], 'tokens': original['tokens'],
        'packages': {p: version(p) for p in ['torch', 'sentencepiece', 'numpy', 'pyarrow', 'scikit-learn']},
        'parameter_counts': counts,
        'architecture': 'Decoder-only pre-LayerNorm, learned positions, causal SDPA, GELU MLP4x, tied input/output embeddings; no pretrained weights.',
        'initialization': 'Linear/embedding N(0,.02); zero linear/LN biases; LN gain1; attention-output/MLP-output N(0,.02/sqrt(2*layers)). One tied token/output parameter.',
        'optimizer': 'AdamW beta(.9,.95), eps1e-8; decay matrices only, no decay LN/bias; token-based250k warmup then cosine to10% at24M (fixed horizon across rungs); FP16+dynamic scaler, global clip1.',
        'protocol': {**original['protocol'],
            'context': 'Same GRU nonoverlapping within-document target chunks and all tails/EOS. Causal GPT attention within128/256/512 positions; positions reset per chunk. Padding on right, loss ignored; causal mask prevents valid queries seeing padded keys.',
            'selection': '14 settings, 1M targets/LM; top6 at4M; top3 at12M; top2 at24M. Validation AP, tie AUC then smaller budget. Other corpus pairs at12M/24M for best architecture. No test/audit tuning.',
            'threshold': 'Same validation diagnostic cutoffs for comparison; retain raw paired losses and scores. No global or cluster rejection policy applied.'}}
    shared.save(output / 'manifest.json', manifest)
    shared.save(output / 'search.json', {'configs': configs(), 'schedule': SCHEDULE,
        'corpus_comparison': 'Top validation architecture on other two corpus pairs at12M/24M.',
        'lr_horizon': 'Fixed24M targets per LM, not restarted/shortened at promotion.'})
    print(json.dumps({'parameter_counts': counts, 'tokenizer_sha256': manifest['tokenizer_sha256']}), flush=True)


def trial(output, cfg, budget, device):
    return shared.run_trial(output, cfg, budget, device=device, model_factory=GPTLM,
                            optimizer_factory=optimizer, lr_schedule=learning_rate)


def tune(output, device):
    if (output / 'classifier.json').exists():
        raise ValueError('Selection already frozen')
    plan = json.loads((output / 'search.json').read_text())
    assert plan['configs'] == configs() and plan['schedule'] == [list(r) for r in SCHEDULE]
    active, results = configs(), []

    def run_or_read(cfg, budget):
        path = output / 'trials' / cfg['id'] / f'result-{budget}.json'
        result = json.loads(path.read_text()) if path.exists() else trial(output, cfg, budget, device)
        results.append({k: v for k, v in result.items() if k != 'training'})
        shared.write(output / 'sweep.parquet', results)
        return result

    for budget, keep in SCHEDULE:
        rung = [run_or_read(cfg, budget) for cfg in active[:keep]]
        active = [{k: r[k] for k in configs()[0]} for r in sorted(rung, key=shared.rank, reverse=True)]
    best = max(results, key=shared.rank)
    for pair in ['gold_balanced', 'augmented_balanced']:
        cfg = {k: best[k] for k in configs()[0]}
        cfg.update(id=best['id'] + '-' + pair, pair=pair)
        for budget in [12_000_000, 24_000_000]:
            run_or_read(cfg, budget)
    winner = max(results, key=shared.rank)
    for corpus in shared.PAIRS[winner['pair']]:
        source = output / 'trials' / winner['id'] / f'{corpus}-{winner["budget"]}.pt'
        shutil.copyfile(source, output / f'{corpus}.pt')
    shared.save(output / 'classifier.json', {'model_family': 'small_gpt', 'selected': winner,
        'score': 'H_good-H_salad bits/token incl EOS; higher more salad-like',
        'threshold_use': 'Validation diagnostic only; raw scores intended for cluster-level inspection.'})
    manifest = json.loads((output / 'manifest.json').read_text())
    manifest.update(status='selected', selected=winner)
    shared.save(output / 'manifest.json', manifest)


def smoke(output, device):
    shared.seed_all(42)
    cfg = configs()[0]
    model = GPTLM(4096, **cfg).to(device).eval()
    ids = torch.randint(3, 4096, (8, cfg['context']), device=device)
    with torch.no_grad():
        logits = model(ids)
        initial_bits = float(F.cross_entropy(logits.flatten(0, 1), torch.roll(ids, -1, 1).flatten()) / math.log(2))
    assert 11.5 < initial_bits < 12.5, initial_bits
    del model
    # Exercise all configured architecture/context extremes in GPU forward/backward.
    probes = []
    for index in [7, 9, 11, 13]:
        config = configs()[index]
        net = GPTLM(4096, **config).to(device).train()
        x = torch.randint(3, 4096, (config['batch_size'], config['context']), device=device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
            loss = F.cross_entropy(net(x).flatten(0, 1), torch.roll(x, -1, 1).flatten())
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        probes.append({'trial': config['id'], 'loss': float(loss.detach())})
        del net
    # Judge learning after the warmup, rather than averaging only its first steps.
    result = trial(output, cfg | {'id': 'smoke'}, 250_000, device)
    training = json.loads((output / 'trials/smoke/result-250000.json').read_text())['training']
    assert all(r['train_bits'] < initial_bits - .5 for r in training), training
    shared.save(output / 'smoke.json', {'status': 'passed', 'initial_random_bits': initial_bits,
        'architecture_probes': probes, 'short_training': result,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'smoke', 'tune', 'evaluate', 'predict'])
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--input', type=Path)
    parser.add_argument('--predictions', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.action == 'prepare':
        prepare(args.source, args.output)
    else:
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable: run with GPU access')
        if args.action == 'smoke':
            smoke(args.output, args.device)
        elif args.action == 'tune':
            tune(args.output, args.device)
        elif args.action == 'evaluate':
            shared.evaluate(args.output, args.device, GPTLM)
        else:
            if args.input is None or args.predictions is None:
                parser.error('predict requires --input and --predictions')
            shared.predict(args.output, args.input, args.predictions, args.device, GPTLM)
