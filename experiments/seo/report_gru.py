"""Verify the finished paired-GRU run and report its frozen comparison."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow.parquet as pq
import torch

from train_gru import (DEFAULT, SOURCE, PAIRS, digest, metrics, predict, rank,
                       save, threshold, write)


def report(output):
    manifest = json.loads((output / 'manifest.json').read_text())
    status = json.loads((output / 'status.json').read_text())
    assert status['status'] == 'completed'
    for name, source in manifest['inputs'].items():
        assert digest(Path(source['path'])) == source['sha256'], name
        copy = output / ('inputs/source_manifest.json' if name == 'manifest.json' else name)
        assert digest(copy) == source['sha256'], name
    # Verify archived training code, allowing later documentation/report additions.
    for path, expected in manifest['source_files'].items():
        assert digest(output / 'inputs' / Path(path).name) == expected, path
    sweep = pq.read_table(output / 'sweep.parquet').to_pylist()
    selected = json.loads((output / 'classifier.json').read_text())['selected']
    assert selected == max(sweep, key=rank)
    assert len(sweep) == 24
    for corpus in PAIRS[selected['pair']]:
        assert digest(output / f'{corpus}.pt') == digest(
            output / 'trials' / selected['id'] / f'{corpus}-{selected["budget"]}.pt')
    scored = pq.read_table(output / 'evaluation_scores.parquet').to_pylist()
    tokens = pq.read_table(output / 'tokens.parquet').to_pylist()
    fit_domains = {r['split_group'] for r in tokens if r['split'] == 'train'}
    assert not fit_domains.intersection(r['split_group'] for r in scored)
    assert all(not r['audit_domain'] for r in scored)
    assert len({r['sample_id'] for r in scored}) == len(scored) == 4464
    assert all(np.isfinite(r['score']) and abs(r['score'] - r['loss_good'] + r['loss_word_salad']) < 1e-12 for r in scored)
    evaluation = pq.read_table(output / 'evaluation.parquet').to_pylist()
    for split in ['validation', 'test']:
        group = [r for r in scored if r['classifier_split'] == split]
        y = np.array([r['label'] == 'word_salad' for r in group], dtype=int)
        score = np.array([r['score'] for r in group])
        frozen = next(r for r in evaluation if r['split'] == split and r['operating_point'] == 'macro_f1')
        for key, value in metrics(y, score, selected['threshold']).items():
            assert value == frozen[key], (split, key)
        if split == 'validation':
            assert threshold(y, score) == selected['threshold']
            assert threshold(y, score, True) == selected['high_precision_threshold']
    audit = pq.read_table(output / 'residual_audit_scores.parquet').to_pylist()
    assert not fit_domains.intersection(r['domain'] for r in audit)
    assert Counter(r['writing'] for r in audit) == {'coherent': 276, 'word_salad': 47, 'mixed': 5}
    # Exercise the public Parquet prediction path on both classes and near the cutoff.
    smoke = output / 'prediction_check'
    smoke.mkdir(exist_ok=True)
    nearest = sorted(scored, key=lambda r: abs(r['score'] - selected['threshold']))[:4]
    chosen = nearest + [next(r for r in scored if r['classifier_split'] == 'test' and r['label'] == label)
                        for label in ['good_text', 'word_salad']]
    ids = {r['sample_id'] for r in chosen}
    docs = pq.read_table(output / 'evaluation_documents.parquet').to_pylist()
    write(smoke / 'input.parquet', [{'sample_id': r['sample_id'], 'text': r['normalized_text']}
                                   for r in docs if r['sample_id'] in ids])
    if not (smoke / 'predictions.parquet').exists():
        predict(output, smoke / 'input.parquet', smoke / 'predictions.parquet', 'cpu')
    checks = pq.read_table(smoke / 'predictions.parquet').to_pylist()
    lookup = {r['sample_id']: r for r in scored}
    error = max(abs(r['score'] - lookup[r['sample_id']]['score']) for r in checks)
    assert error < .001, error
    assert all(r['prediction'] == lookup[r['sample_id']]['prediction'] for r in checks)
    validation = {'status': 'passed', 'checks': ['source and training-snapshot hashes',
                  '24 completed rungs and validation-only winner', 'winning checkpoint identity',
                  'disjoint fitting/evaluation/audit domains', 'frozen thresholds and recomputed metrics',
                  'finite score arithmetic', 'CPU Parquet inference agrees with saved GPU scores'],
                  'inference_documents': len(checks), 'max_cpu_gpu_score_difference': error,
                  'unit_tests': '5 passed: causal model, EOS/padding, segment boundaries, threshold ties, exact checkpoint resume',
                  'unit_test_command': 'uv --cache-dir /tmp/dataset-uv-cache run --no-sync python -m unittest discover -s experiments/seo -p test_train_gru.py -v'}
    save(output / 'validation.json', validation)

    baseline = pq.read_table(SOURCE / 'evaluation.parquet').to_pylist()
    ngram = next(r for r in baseline if r['pair'] == 'gold_large_good' and r['order'] == 3
                 and r['split'] == 'test' and r['operating_point'] == 'macro_f1')
    augmented = next(r for r in baseline if r['pair'] == 'augmented_balanced' and r['order'] == 3
                     and r['split'] == 'test' and r['operating_point'] == 'macro_f1')
    test = next(r for r in evaluation if r['split'] == 'test' and r['operating_point'] == 'macro_f1')
    training = json.loads((output / 'trials' / selected['id'] / f'result-{selected["budget"]}.json').read_text())['training']
    duration = (datetime.fromisoformat(status['finished_at']) - datetime.fromisoformat(status['started_at'])).total_seconds()
    false_flags = [r for r in audit if r['writing'] == 'coherent' and r['prediction'] == 'word_salad']
    lines = ['# Paired GRU language models: finished sweep', '',
             'The GRU improves recall at the frozen diagnostic threshold but is not a clear overall replacement for the n-gram model. Validation improves; test average precision falls. The harder writing audit gains download/dating catches with more coherent-page flags.', '',
             '## Selected model', '',
             f"- Two independent {training[0]['parameters']:,}-parameter LMs: embedding {selected['embedding']}, GRU hidden {selected['hidden']}, {selected['layers']} layer, tied embedding/output weights.",
             f"- AdamW LR {selected['lr']}, weight decay {selected['weight_decay']}, dropout {selected['dropout']}, batch {selected['batch_size']}, context {selected['context']} tokens, gradient clip 1, FP16; seeds 42/43.",
             '- Shared original 4,096-piece SentencePiece tokenizer, verified byte-identical; original domain-separated corpora and audit exclusions.',
             '- Validation-selected augmented_balanced: 3,205 good documents and 1,347 salad documents, including 989 eligible teacher-predicted salads. Training labels and text are inherited unchanged.',
             f"- Budget {selected['budget']:,} target tokens per LM. Actual good/salad targets: {training[0]['seen_tokens']:,}/{training[1]['seen_tokens']:,}, or {training[0]['epochs']:.2f}/{training[1]['epochs']:.2f} corpus passes.",
             f"- Validation AP {selected['validation_average_precision']:.4f}; frozen macro-F1 cutoff {selected['threshold']:.6f} bits/token. Score H_good-H_salad includes EOS.",
             f'- Entire detached sweep plus evaluation: {duration:.1f} seconds on {manifest["gpu"]}.', '',
             '## Held-out test comparison', '',
             'Same 2,317 non-audit-domain documents: 114 word salads and 2,203 good pages. Each model uses its own frozen validation threshold.', '',
             '| Model | Test AP | ROC AUC | Macro F1 | Precision | Recall | Word caught | Good flagged |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, row in [('Selected n-gram', ngram), ('Augmented n-gram diagnostic', augmented), ('Selected GRU', test)]:
        lines.append(f"| {name} | {row['average_precision']:.4f} | {row['roc_auc']:.4f} | {row['macro_f1']:.4f} | {row['word_precision']:.1%} | {row['word_recall']:.1%} | {row['word_caught']}/114 | {row['good_flagged']}/2203 |")
    lines += ['', 'The selected GRU uses augmentation whereas the selected n-gram uses gold salads with the larger good reference. The augmented n-gram comparison helps separate this corpus choice from the model family. Its test AP is essentially equal to the GRU (0.9112 versus 0.9110); the GRU catches two more salads with one extra good-page flag at the independently frozen thresholds. This does not isolate architecture under equal training objectives.', '',
              '## Harder archived writing audit', '',
              'All 288 audit domains were excluded from fitting and calibration. These are known targeted observations conditioned on Gemma retention, not a fresh random evaluation.', '',
              '| Model | Word caught /47 | Coherent flagged /276 | Audit AP |',
              '|---|---:|---:|---:|', '| Selected n-gram | 23 | 0 | 0.6470 |',
              '| Augmented n-gram diagnostic | 28 | 2 | 0.7638 |',
              '| Selected GRU | 29 | 7 | 0.7488 |', '',
              'GRU catches: 23/24 loans, 5/6 downloads, 1/5 dating; no catches among the reviewed anime, betting, gambling or Windows/code salads at this threshold. Seven coherent flags: six loan-cluster pages and one trading page. Six are archived as legible promotion and one as functional/fragmentary; none as content-bearing. They remain binary word-salad false positives.', '',
              '## Tuning evidence and limits', '',
              'Twelve initial settings at 500k targets/LM; four promoted to 2M, two to 6M/12M. The best architecture then compared the other two corpus pairs at 6M/12M. There are 24 completed paired checkpoints across 14 configurations. Validation AP alone selected promotion and final model; test and writing annotations did not change selection.', '',
              '| Initial configuration | Validation AP at 500k |', '|---|---:|']
    for row in sweep[:12]:
        name = {'trial00': 'Reference: emb128/h256/layer1, LR .003, dropout .1, WD .01, batch32, ctx128',
                'trial01': 'LR .001', 'trial02': 'LR .01', 'trial03': 'Batch16', 'trial04': 'Batch64',
                'trial05': 'Context256', 'trial06': 'Dropout .3', 'trial07': 'Weight decay 0',
                'trial08': 'Hidden128', 'trial09': 'Embedding256/hidden512', 'trial10': 'Two GRU layers',
                'trial11': 'Embedding256/hidden512, dropout .3, LR .001'}[row['id']]
        lines.append(f"| {name} | {row['validation_average_precision']:.4f} |")
    lines += ['', '| Finalist / corpus pair | Validation AP at 6M | Validation AP at 12M |', '|---|---:|---:|']
    for trial in ['trial00', 'trial11', 'trial00-gold_balanced', 'trial00-augmented_balanced']:
        scores = [next(r['validation_average_precision'] for r in sweep if r['id'] == trial and r['budget'] == budget) for budget in [6_000_000, 12_000_000]]
        lines.append(f'| {trial} | {scores[0]:.4f} | {scores[1]:.4f} |')
    lines += ['', 'The compact reference overtook the larger model during longer training; augmentation helped validation at the final budget. Validation was still improving at 12M, so the stopping budget is not a measured optimum. Early pruning can discard slower learners; the 256-token and two-layer settings were only tested at the first rung. This is a bounded, single-seed search, not evidence that longer context or depth cannot help.', '',
              'The GRU resets its hidden state every 128 targets, using BOS or the actual preceding token at segment start. Every tail and EOS is retained; no cross-document context. Thus it tests longer local context than the n-gram, not unbounded paragraph/document memory. Most labels are propagated; domain holdout does not imply generator-family independence.', '',
              '## Verification and outputs', '',
              f'Five focused unit checks passed. Source/tokenizer hashes, checkpoint identity, split exclusions, selected validation winner and frozen metrics verified. Public CPU Parquet inference agreed with GPU predictions on {len(checks)} documents including four nearest the cutoff (maximum score difference {error:.6g} bits/token).', '',
              '`classifier.json`, root-level LM `.pt` files and `sentencepiece.model` are ready for prediction. `sweep.parquet`, `trials/`, `evaluation*.parquet`, `residual_audit_scores.parquet`, `summary.json`, `manifest.json` and `validation.json` preserve results and provenance. Full 100k-pool scoring was not run. No canonical labels or retention decisions changed.', '',
              'Reproduction and inference: `experiments/seo/GRU.md`. FineWeb2 ita_Latn revision af9c13333eb981300149d5ca60a8e9d659b276b9; ODC-By 1.0/Common Crawl terms.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    shutil.copyfile(Path(__file__), output / 'inputs' / Path(__file__).name)
    manifest['postprocessing'] = {'script': str(Path(__file__)), 'sha256': digest(Path(__file__))}
    # Capture final logs/status, which the detached wrapper finished after evaluation.
    manifest['outputs'] = {str(p.relative_to(output)): digest(p) for p in output.rglob('*')
                           if p.is_file() and p != output / 'manifest.json' and p.name != 'flywheel.json'}
    save(output / 'manifest.json', manifest)
    print(json.dumps(validation), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    report(args.output)
