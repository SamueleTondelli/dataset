"""Paired GRU LMs using the frozen n-gram tokenizer and prepared domain splits."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import shutil
import time
import unicodedata

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'artifacts/seo-classifier/ngram-sentencepiece-v1'
DEFAULT = ROOT / 'artifacts/seo-classifier/gru-sentencepiece-v1'
PAIRS = {'gold_balanced': ('good_gold', 'salad_gold'),
         'gold_large_good': ('good_augmented', 'salad_gold'),
         'augmented_balanced': ('good_augmented', 'salad_augmented')}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path, compression='zstd')


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).lower().split())


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class GRULM(nn.Module):
    def __init__(self, vocab, embedding=128, hidden=256, layers=1, dropout=.1, **unused):
        super().__init__()
        self.embedding = nn.Embedding(vocab, embedding)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(embedding, hidden, layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.)
        self.projection = nn.Linear(hidden, embedding, bias=False)
        self.bias = nn.Parameter(torch.zeros(vocab))
        nn.init.normal_(self.embedding.weight, std=.05)

    def forward(self, x):
        h, _ = self.gru(self.dropout(self.embedding(x)))
        return F.linear(self.dropout(self.projection(h)), self.embedding.weight, self.bias)


def segments(documents, context):
    """Every target once, including EOS. No cross-document context or dropped tails.

    Each segment starts with BOS or its actual preceding token; the GRU state
    resets there. Identical finite-context scoring is used in train and inference.
    """
    result = []
    for doc, ids in enumerate(documents):
        seq = [1] + list(ids) + [2]
        for start in range(0, len(seq) - 1, context):
            end = min(start + context, len(seq) - 1)
            result.append((doc, seq[start:end], seq[start + 1:end + 1]))
    return result


def collate(rows, device):
    length = max(len(r[1]) for r in rows)
    x = torch.zeros((len(rows), length), dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, (_, inputs, targets) in enumerate(rows):
        x[i, :len(inputs)] = torch.tensor(inputs)
        y[i, :len(targets)] = torch.tensor(targets)
    return x.to(device), y.to(device)


@torch.inference_mode()
def losses(model, documents, context, batch_size=64, device='cuda'):
    model.eval()
    chunks = sorted(segments(documents, context), key=lambda r: len(r[1]))
    total = np.zeros(len(documents), dtype=np.float64)
    count = np.zeros(len(documents), dtype=np.int64)
    for offset in range(0, len(chunks), batch_size):
        rows = chunks[offset:offset + batch_size]
        x, y = collate(rows, device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
            logits = model(x)
        nll = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(),
                              reduction='none', ignore_index=-100).view_as(y)
        values = nll.sum(1).double().cpu().numpy()
        for r, value in zip(rows, values):
            total[r[0]] += value
            count[r[0]] += len(r[2])
    assert np.array_equal(count, np.array([len(d) + 1 for d in documents]))
    return total / count / math.log(2)


def metrics(y, score, cut):
    y = np.asarray(y, dtype=int)
    pred = score > cut
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    return {'documents': len(y), 'word_salad': int(y.sum()), 'good_text': int((y == 0).sum()),
            'average_precision': float(average_precision_score(y, score)),
            'roc_auc': float(roc_auc_score(y, score)),
            'macro_f1': float(f1_score(y, pred, average='macro')),
            'word_precision': tp / max(tp + fp, 1), 'word_recall': tp / max(int(y.sum()), 1),
            'good_false_positive_rate': fp / max(int((y == 0).sum()), 1),
            'word_caught': tp, 'good_flagged': fp}


def threshold(y, score, constrained=False):
    values = np.unique(score)
    cuts = np.r_[np.nextafter(values[0], -np.inf), (values[:-1] + values[1:]) / 2, values[-1]]
    order = np.argsort(score, kind='stable')
    stops = np.searchsorted(score[order], cuts, side='right')
    cum = np.r_[0, np.cumsum(y[order])]
    tp = y.sum() - cum[stops]
    fp = len(y) - y.sum() - (stops - cum[stops])
    fn, tn = y.sum() - tp, len(y) - y.sum() - fp
    if constrained:
        allowed = np.flatnonzero(fp / max(len(y) - y.sum(), 1) <= .01)
        i = max(allowed, key=lambda j: (int(tp[j]), -int(fp[j]), float(cuts[j])))
    else:
        f1 = tp / np.maximum(2 * tp + fp + fn, 1) + tn / np.maximum(2 * tn + fp + fn, 1)
        i = max(range(len(cuts)), key=lambda j: (float(f1[j]), -int(fp[j]), float(cuts[j])))
    return float(cuts[i])


def prepare(source, output):
    if output.exists():
        raise ValueError('Use a new output directory')
    output.mkdir(parents=True)
    (output / 'inputs').mkdir()
    prior = json.loads((source / 'manifest.json').read_text())
    inputs = {}
    for name in ['manifest.json', 'sentencepiece.model', 'training_documents.parquet',
                 'evaluation_documents.parquet']:
        path = source / name
        inputs[name] = {'path': str(path.resolve()), 'sha256': digest(path)}
        if name != 'manifest.json' and name in prior.get('outputs', {}):
            assert inputs[name]['sha256'] == prior['outputs'][name]
        shutil.copyfile(path, output / ('inputs/source_manifest.json' if name == 'manifest.json' else name))
    sp = spm.SentencePieceProcessor(model_file=str(output / 'sentencepiece.model'))
    rows = pq.read_table(output / 'training_documents.parquet').to_pylist()
    evaluation = pq.read_table(output / 'evaluation_documents.parquet').to_pylist()
    train_domains = {r['split_group'] for r in rows}
    assert all(r['classifier_split'] == 'train' and not r['reserved'] and not r['audit_domain'] for r in rows)
    assert not train_domains.intersection(r['split_group'] for r in evaluation)
    tokenized = []
    for split, data in [('train', rows), ('evaluation', evaluation)]:
        for r in data:
            tokenized.append({k: r[k] for k in ['sample_id', 'label', 'split_group', 'audit_domain']} |
                             {'split': split, 'classifier_split': r['classifier_split'],
                              'corpora': r.get('corpora', []), 'ids': sp.encode(r['normalized_text'])})
    write(output / 'tokens.parquet', tokenized)
    manifest = {'status': 'prepared', 'created_at': datetime.now(timezone.utc).isoformat(),
                'seed': 42, 'source': str(source.resolve()), 'inputs': inputs,
                'tokenizer_sha256': digest(output / 'sentencepiece.model'), 'vocab': sp.vocab_size(),
                'provenance': prior['provenance'], 'corpora': prior['corpora'],
                'tokens': {c: sum(len(r['ids']) + 1 for r in tokenized if c in r['corpora'])
                           for c in {v for pair in PAIRS.values() for v in pair}},
                'protocol': {
                    'target': 'Independent good/salad next-token LMs; H_good-H_salad bits/token including EOS.',
                    'context': 'Nonoverlapping within-document target segments; hidden state reset per segment; actual preceding token or BOS; all tails and EOS included. Same train/inference segmentation.',
                    'selection': 'Successive halving on full non-audit validation AP, then AUC. No test/audit labels used for tuning. Constant AdamW LR, FP16 autocast/scaler, global clip1; independent seeded segment permutations per corpus.',
                    'budgets': 'Cumulative real (non-padding) target tokens per LM; final minibatch overshoot retained. Repeated shuffled epochs when needed. No synthetic vocabulary sentences.',
                    'threshold': 'Freeze validation macro-F1 threshold and <=1% good-FPR threshold after model selection.',
                    'limits': 'Mostly propagated labels; domain split is not generator-family holdout. Existing targeted writing audit is diagnostic only.'},
                'packages': {p: version(p) for p in ['torch', 'sentencepiece', 'numpy', 'pyarrow', 'scikit-learn']}}
    save(output / 'manifest.json', manifest)
    snapshot(output)
    print(json.dumps({'prepared': manifest['tokens'], 'tokenizer': manifest['tokenizer_sha256']}), flush=True)


def snapshot(output):
    for path in [Path(__file__), Path(__file__).with_name('test_train_gru.py'),
                 Path(__file__).with_name('run_gru_sweep.py'), Path(__file__).with_name('GRU.md'),
                 ROOT / 'pyproject.toml', ROOT / 'uv.lock']:
        if path.exists():
            shutil.copyfile(path, output / 'inputs' / path.name)


def configs():
    base = dict(embedding=128, hidden=256, layers=1, dropout=.1, lr=.003,
                weight_decay=.01, batch_size=32, context=128)
    # One-factor contrasts around a common reference, plus a larger regularized net.
    changes = [{}, {'lr': .001}, {'lr': .01}, {'batch_size': 16}, {'batch_size': 64},
               {'context': 256}, {'dropout': .3}, {'weight_decay': 0.},
               {'hidden': 128}, {'embedding': 256, 'hidden': 512},
               {'layers': 2}, {'embedding': 256, 'hidden': 512, 'dropout': .3, 'lr': .001}]
    return [{'id': f'trial{i:02}', 'pair': 'gold_large_good', **base, **change}
            for i, change in enumerate(changes)]


def train_model(output, cfg, corpus, documents, budget, vocab, seed, device,
                model_factory=GRULM, optimizer_factory=None, lr_schedule=None):
    folder = output / 'trials' / cfg['id']
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{corpus}.pt'
    seed_all(seed)
    model = model_factory(vocab, **cfg).to(device)
    optimizer = (optimizer_factory(model, cfg, device) if optimizer_factory else
                 torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay']))
    scaler = torch.amp.GradScaler('cuda', init_scale=1024., enabled=device == 'cuda')
    seen = steps = epoch = cursor = 0
    ordering = None
    if path.exists():
        state = torch.load(path, map_location=device, weights_only=False)
        assert state['config'] == cfg and state['seed'] == seed
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        seen, steps, epoch, cursor = (state[k] for k in ['seen', 'steps', 'epoch', 'cursor'])
        ordering = state['ordering']
        torch.set_rng_state(state['torch_rng'].cpu())
        if device == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'].cpu())
    chunks = segments(documents, cfg['context'])
    rng = np.random.default_rng(seed + epoch)
    if ordering is None:
        ordering = rng.permutation(len(chunks)).tolist()
    started = time.monotonic()
    loss_sum = tokens = 0
    last_report = started
    model.train()
    while seen < budget:
        if cursor >= len(ordering):
            epoch += 1
            ordering = np.random.default_rng(seed + epoch).permutation(len(chunks)).tolist()
            cursor = 0
        indices = ordering[cursor:cursor + cfg['batch_size']]
        cursor += len(indices)
        rows = [chunks[i] for i in indices]
        x, y = collate(rows, device)
        n = int((y != -100).sum())
        if lr_schedule:
            for group in optimizer.param_groups:
                group['lr'] = lr_schedule(cfg, seen + n)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite loss: {cfg["id"]}, {corpus}')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        # GradScaler skips overflowing updates and lowers its scale automatically.
        # Do not let gradient clipping turn that recovery into a failed trial.
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous_scale:
            continue
        seen += n
        steps += 1
        loss_sum += float(loss.detach()) * n
        tokens += n
        now = time.monotonic()
        if now - last_report > 30:
            print(json.dumps({'trial': cfg['id'], 'corpus': corpus, 'tokens': seen, 'budget': budget,
                              'train_bits': loss_sum / tokens / math.log(2)}), flush=True)
            last_report = now
    elapsed = time.monotonic() - started
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                'config': cfg, 'seed': seed, 'seen': seen, 'steps': steps, 'epoch': epoch, 'cursor': cursor,
                'ordering': ordering, 'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state() if device == 'cuda' else None}, path)
    return model, {'corpus': corpus, 'seen_tokens': seen, 'steps': steps, 'epochs': seen / sum(len(d) + 1 for d in documents),
                   'seconds': elapsed, 'train_bits': loss_sum / max(tokens, 1) / math.log(2),
                   'parameters': sum(p.numel() for p in model.parameters()),
                   'peak_gpu_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else 0}


def rank(row):
    return row['validation_average_precision'], row['validation_roc_auc'], -row['budget']


def run_trial(output, cfg, budget, seed=42, device='cuda', model_factory=GRULM,
              optimizer_factory=None, lr_schedule=None):
    manifest = json.loads((output / 'manifest.json').read_text())
    rows = pq.read_table(output / 'tokens.parquet').to_pylist()
    val = [r for r in rows if r['classifier_split'] == 'validation' and not r['audit_domain']]
    docs = [r['ids'] for r in val]
    y = np.array([r['label'] == 'word_salad' for r in val], dtype=int)
    scores, training = [], []
    for i, corpus in enumerate(PAIRS[cfg['pair']]):
        model, details = train_model(output, cfg, corpus, [r['ids'] for r in rows if corpus in r['corpora']],
                                     budget, manifest['vocab'], seed + i, device,
                                     model_factory, optimizer_factory, lr_schedule)
        scores.append(losses(model, docs, cfg['context'], device=device))
        torch.save({'model': model.state_dict(), 'config': cfg, 'seed': seed + i,
                    'seen': details['seen_tokens']},
                   output / 'trials' / cfg['id'] / f'{corpus}-{budget}.pt')
        training.append(details)
        del model
    score = scores[0] - scores[1]
    cut = threshold(y, score)
    result = {**cfg, 'budget': budget, 'seed': seed, 'threshold': cut,
              'high_precision_threshold': threshold(y, score, True),
              **{'validation_' + k: v for k, v in metrics(y, score, cut).items()}}
    folder = output / 'trials' / cfg['id']
    save(folder / f'result-{budget}.json', result | {'training': training})
    write(folder / f'validation-{budget}.parquet', [
        {'sample_id': r['sample_id'], 'loss_good': float(g), 'loss_word_salad': float(b), 'score': float(s)}
        for r, g, b, s in zip(val, *scores, score)])
    print(json.dumps(result), flush=True)
    return result


def tune(output, device):
    if (output / 'classifier.json').exists():
        raise ValueError('Selection already frozen; use evaluate/predict or a new run')
    plan = output / 'search.json'
    schedule = [(500_000, 12), (2_000_000, 4), (6_000_000, 2), (12_000_000, 2)]
    if not plan.exists():
        save(plan, {'configs': configs(), 'schedule': schedule,
                    'corpus_comparison': 'Top architecture at 6M/12M per LM on other two pairs; compare validation only.'})
    results = []
    active = configs()
    for budget, keep in schedule:
        active = active[:keep]
        rung = []
        for cfg in active:
            path = output / 'trials' / cfg['id'] / f'result-{budget}.json'
            r = json.loads(path.read_text()) if path.exists() else run_trial(output, cfg, budget, device=device)
            results.append({k: v for k, v in r.items() if k != 'training'})
            rung.append(r)
            write(output / 'sweep.parquet', results)
        active = [{k: r[k] for k in configs()[0]} for r in sorted(rung, key=rank, reverse=True)]
    architecture = max(results, key=rank)
    for pair in ['gold_balanced', 'augmented_balanced']:
        cfg = {k: architecture[k] for k in configs()[0]}
        cfg.update(id=architecture['id'] + '-' + pair, pair=pair)
        for budget in [6_000_000, 12_000_000]:
            path = output / 'trials' / cfg['id'] / f'result-{budget}.json'
            r = json.loads(path.read_text()) if path.exists() else run_trial(output, cfg, budget, device=device)
            results.append({k: v for k, v in r.items() if k != 'training'})
            write(output / 'sweep.parquet', results)
    winner = max(results, key=rank)
    # Earlier-rung models may have been advanced; archive each rung's state below.
    for corpus in PAIRS[winner['pair']]:
        src = output / 'trials' / winner['id'] / f'{corpus}-{winner["budget"]}.pt'
        shutil.copyfile(src, output / f'{corpus}.pt')
    save(output / 'classifier.json', {'selected': winner, 'score': 'H_good-H_salad bits/token incl EOS',
                                     'prediction': 'word_salad iff score > threshold; negative is not a quality guarantee'})
    manifest = json.loads((output / 'manifest.json').read_text())
    manifest.update(status='selected', selected=winner)
    save(output / 'manifest.json', manifest)


def load_pair(output, device, model_factory=GRULM):
    selected = json.loads((output / 'classifier.json').read_text())['selected']
    vocab = spm.SentencePieceProcessor(model_file=str(output / 'sentencepiece.model')).vocab_size()
    models = []
    for corpus in PAIRS[selected['pair']]:
        state = torch.load(output / f'{corpus}.pt', map_location=device, weights_only=False)
        model = model_factory(vocab, **selected).to(device)
        model.load_state_dict(state['model'])
        models.append(model)
    return selected, models


def score_rows(rows, ids, selected, models, device):
    good, bad = [losses(m, ids, selected['context'], device=device) for m in models]
    return [r | {'tokens': len(d), 'loss_good': float(g), 'loss_word_salad': float(b),
                 'score': float(g - b), 'prediction': 'word_salad' if g - b > selected['threshold'] else 'not_word_salad'}
            for r, d, g, b in zip(rows, ids, good, bad)]


def evaluate(output, device, model_factory=GRULM):
    selected, models = load_pair(output, device, model_factory)
    rows = pq.read_table(output / 'tokens.parquet').to_pylist()
    rows = [r for r in rows if r['split'] == 'evaluation' and not r['audit_domain']]
    scored = score_rows([{k: v for k, v in r.items() if k not in ('ids', 'corpora')} for r in rows],
                        [r['ids'] for r in rows], selected, models, device)
    write(output / 'evaluation_scores.parquet', scored)
    evaluations = []
    for split in ['validation', 'test']:
        group = [r for r in scored if r['classifier_split'] == split]
        y = np.array([r['label'] == 'word_salad' for r in group], dtype=int)
        score = np.array([r['score'] for r in group])
        for point, cut in [('macro_f1', selected['threshold']), ('validation_1pct_good_fpr', selected['high_precision_threshold'])]:
            evaluations.append({'split': split, 'operating_point': point, 'threshold': cut, **metrics(y, score, cut)})
    write(output / 'evaluation.parquet', evaluations)
    # The archived audit texts and immutable writing labels are read only after freezing selection.
    audit = pq.read_table(SOURCE / 'residual_audit_scores.parquet').to_pylist()
    audit_root = ROOT / 'artifacts/seo-filtering'
    texts = {r['sample_id']: r for folder in [audit_root / 'gemma2-cluster-distributions-v1',
             audit_root / 'gemma2-cluster-score-audit-v1', audit_root / 'gemma2-cluster-score-audit-v1/fresh_transfer']
             for r in pq.read_table(folder / 'review_documents.parquet').to_pylist()}
    sp = spm.SentencePieceProcessor(model_file=str(output / 'sentencepiece.model'))
    metadata = [{k: r[k] for k in ['sample_id', 'cluster', 'writing', 'domain', 'quality']} for r in audit]
    ids = [sp.encode(normalize(texts[r['sample_id']]['text'])) for r in audit]
    audit_scores = score_rows(metadata, ids, selected, models, device)
    write(output / 'residual_audit_scores.parquet', audit_scores)
    clusters = []
    for cluster in [-1] + sorted({r['cluster'] for r in audit_scores}):
        group = [r for r in audit_scores if r['writing'] in ['coherent', 'word_salad'] and (cluster == -1 or r['cluster'] == cluster)]
        if len({r['writing'] for r in group}) < 2:
            continue
        y = np.array([r['writing'] == 'word_salad' for r in group], dtype=int)
        score = np.array([r['score'] for r in group])
        clusters.append({'cluster': cluster, **metrics(y, score, selected['threshold'])})
    write(output / 'audit_metrics.parquet', clusters)
    summary = {'selected': selected, 'evaluation': evaluations, 'audit': clusters,
               'ngram_reference': json.loads((SOURCE / 'classifier.json').read_text())['selected']}
    save(output / 'summary.json', summary)
    manifest = json.loads((output / 'manifest.json').read_text())
    manifest.update(status='evaluated', gpu=torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    manifest['outputs'] = {str(p.relative_to(output)): digest(p) for p in output.glob('*')
                           if p.is_file() and p.name != 'manifest.json'}
    save(output / 'manifest.json', manifest)
    print(json.dumps(summary), flush=True)


def predict(output, input_path, predictions, device, model_factory=GRULM):
    if predictions.exists():
        raise ValueError('Prediction destination already exists')
    selected, models = load_pair(output, device, model_factory)
    sp = spm.SentencePieceProcessor(model_file=str(output / 'sentencepiece.model'))
    source = pq.ParquetFile(input_path)
    if not {'sample_id', 'text'} <= set(source.schema_arrow.names):
        raise ValueError('Input needs sample_id and text')
    predictions.parent.mkdir(parents=True, exist_ok=True)
    with_writer = None
    try:
        for batch in source.iter_batches(batch_size=256):
            rows = batch.to_pylist()
            ids = [sp.encode(normalize(r['text'])) for r in rows]
            meta = [{k: r[k] for k in ['sample_id', 'doc_id', 'original_id'] if k in r} for r in rows]
            table = pa.Table.from_pylist(score_rows(meta, ids, selected, models, device))
            if with_writer is None:
                with_writer = pq.ParquetWriter(predictions, table.schema, compression='zstd')
            with_writer.write_table(table)
    finally:
        if with_writer:
            with_writer.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'smoke', 'tune', 'evaluate', 'predict'])
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--output', type=Path, default=DEFAULT)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--input', type=Path)
    p.add_argument('--predictions', type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if a.action == 'prepare':
        prepare(a.source, a.output)
    else:
        if a.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable; run with GPU access or explicitly use --device cpu')
        if a.action == 'smoke':
            cfg = configs()[0] | {'id': 'smoke'}
            run_trial(a.output, cfg, 50_000, device=a.device)
        elif a.action == 'tune':
            tune(a.output, a.device)
        elif a.action == 'evaluate':
            evaluate(a.output, a.device)
        else:
            if a.input is None or a.predictions is None:
                p.error('predict needs --input and --predictions')
            predict(a.output, a.input, a.predictions, a.device)
