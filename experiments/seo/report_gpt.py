"""Verify the frozen GPT sweep and compare neural/n-gram and local rankings."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow.parquet as pq
import torch

import train_gru as shared
from train_gpt import DEFAULT, GPTLM

CLUSTERS = shared.ROOT / 'artifacts/seo-filtering/gpt-cluster-distributions-v1'
GRU_CLUSTERS = shared.ROOT / 'artifacts/seo-filtering/gru-cluster-distributions-v1'


def read(path):
    return pq.read_table(path).to_pylist()


def report(output, cluster_dir):
    manifest = json.loads((output / 'manifest.json').read_text())
    status = json.loads((output / 'status.json').read_text())
    assert status['status'] == manifest['run_status'] == 'completed'
    for name, source in manifest['inputs'].items():
        assert shared.digest(Path(source['path'])) == source['sha256'], name
        archived = output / ('inputs/source_gru_manifest.json' if name == 'source_manifest' else name)
        assert shared.digest(archived) == source['sha256'], name
    for name, checksum in manifest['source_files'].items():
        archived = output / 'inputs' / Path(name).name
        if not archived.exists():
            path = shared.ROOT / name
            assert shared.digest(path) == checksum, name
            shutil.copyfile(path, archived)
        assert shared.digest(archived) == checksum, name
    checked_outputs = 0
    for name, checksum in manifest['outputs'].items():
        assert shared.digest(output / name) == checksum, name
        checked_outputs += 1
    selected = json.loads((output / 'classifier.json').read_text())['selected']
    sweep = read(output / 'sweep.parquet')
    assert len(sweep) == 29 and len({r['id'] for r in sweep}) == 16
    assert selected == max(sweep, key=shared.rank)
    for corpus in shared.PAIRS[selected['pair']]:
        assert shared.digest(output / f'{corpus}.pt') == shared.digest(
            output / 'trials' / selected['id'] / f'{corpus}-{selected["budget"]}.pt')
    scored = read(output / 'evaluation_scores.parquet')
    tokens = read(output / 'tokens.parquet')
    train_domains = {r['split_group'] for r in tokens if r['split'] == 'train'}
    assert not train_domains.intersection(r['split_group'] for r in scored)
    assert len(scored) == len({r['sample_id'] for r in scored}) == 4464
    assert all(not r['audit_domain'] and np.isfinite(r['score']) for r in scored)
    assert all(abs(r['score'] - r['loss_good'] + r['loss_word_salad']) < 1e-12 for r in scored)
    archived_validation = read(output / 'trials' / selected['id'] / f'validation-{selected["budget"]}.parquet')
    labels = {r['sample_id']: r for r in tokens}
    y = np.array([labels[r['sample_id']]['label'] == 'word_salad' for r in archived_validation], dtype=int)
    s = np.array([r['score'] for r in archived_validation])
    assert shared.threshold(y, s) == selected['threshold']
    assert shared.threshold(y, s, True) == selected['high_precision_threshold']
    assert all(selected['validation_' + k] == v for k, v in shared.metrics(y, s, selected['threshold']).items())
    evaluation = read(output / 'evaluation.parquet')
    for split in ['validation', 'test']:
        group = [r for r in scored if r['classifier_split'] == split]
        yy = np.array([r['label'] == 'word_salad' for r in group], dtype=int)
        ss = np.array([r['score'] for r in group])
        for row in [r for r in evaluation if r['split'] == split]:
            assert all(row[k] == v for k, v in shared.metrics(yy, ss, row['threshold']).items())
    audit = read(output / 'residual_audit_scores.parquet')
    assert Counter(r['writing'] for r in audit) == {'coherent': 276, 'word_salad': 47, 'mixed': 5}
    assert not train_domains.intersection(r['domain'] for r in audit)

    check_dir = output / 'prediction_check'
    check_dir.mkdir(exist_ok=True)
    chosen = sorted(scored, key=lambda r: abs(r['score'] - selected['threshold']))[:4]
    chosen += [next(r for r in scored if r['classifier_split'] == 'test' and r['label'] == label)
               for label in ['good_text', 'word_salad']]
    ids = {r['sample_id'] for r in chosen}
    docs = read(output / 'evaluation_documents.parquet')
    shared.write(check_dir / 'input.parquet', [{'sample_id': r['sample_id'], 'text': r['normalized_text']}
                                              for r in docs if r['sample_id'] in ids])
    if not (check_dir / 'predictions.parquet').exists():
        shared.predict(output, check_dir / 'input.parquet', check_dir / 'predictions.parquet', 'cpu', GPTLM)
    checked = read(check_dir / 'predictions.parquet')
    reference = {r['sample_id']: r for r in scored}
    discrepancy = max(abs(r['score'] - reference[r['sample_id']]['score']) for r in checked)
    assert discrepancy < .001, discrepancy
    assert all(r['prediction'] == reference[r['sample_id']]['prediction'] for r in checked)
    validation = {'status': 'passed', 'training_output_hashes_checked': checked_outputs,
        'paired_checkpoints': len(sweep), 'configurations': len({r['id'] for r in sweep}),
        'source_snapshots_verified': True, 'selected_checkpoint_identity_verified': True,
        'domain_exclusions_verified': True, 'validation_selection_and_thresholds_verified': True,
        'frozen_metrics_recomputed': True, 'cpu_prediction_documents': len(checked),
        'max_cpu_gpu_score_difference': discrepancy,
        'unit_tests': manifest['preflight']['unit_tests'], 'unit_test_log': 'inputs/unit-tests.log'}
    shared.save(output / 'postflight_validation.json', validation)

    comparisons = []
    for name, folder in [('N-gram', shared.SOURCE), ('GRU', shared.DEFAULT), ('GPT', output)]:
        choice = json.loads((folder / 'classifier.json').read_text())['selected']
        eval_rows = read(folder / 'evaluation.parquet')
        if name == 'N-gram':
            eval_rows = [r for r in eval_rows if r['pair'] == choice['pair'] and r['order'] == choice['order']]
        test = next(r for r in eval_rows if r['split'] == 'test' and r['operating_point'] == 'macro_f1')
        comparisons.append({'model': name, 'cohort': 'test', **test})
        aa = [r for r in read(folder / 'residual_audit_scores.parquet') if r['writing'] in ['coherent', 'word_salad']]
        yy = np.array([r['writing'] == 'word_salad' for r in aa], dtype=int)
        ss = np.array([r['score'] for r in aa])
        comparisons.append({'model': name, 'cohort': 'writing_audit', **shared.metrics(yy, ss, choice['threshold'])})
        if name != 'GPT':
            other = {r['sample_id'] for r in read(folder / 'evaluation_scores.parquet')
                     if not r['audit_domain']}
            assert other == set(reference)
    shared.write(output / 'model_comparison.parquet', comparisons)
    profiles, old_profiles = read(cluster_dir / 'cluster_profiles.parquet'), read(GRU_CLUSTERS / 'cluster_profiles.parquet')
    old_by_cluster = {r['cluster']: r for r in old_profiles}
    ranking = [{'cluster': r['cluster'], 'title': r['title'], 'reviewed_salad': r['reviewed_salad'],
        'reviewed_coherent': r['reviewed_coherent'], 'gru_auc': old_by_cluster[r['cluster']]['auc'],
        'gpt_auc': r['auc'], 'gpt_complete_review_separation': r['complete_review_separation'],
        'gpt_coherent_max': r['gap_coherent_max'], 'gpt_salad_min': r['gap_salad_min']}
        for r in profiles if r['mixed_review_cluster']]
    shared.write(output / 'cluster_ranking_comparison.parquet', ranking)
    training = json.loads((output / 'trials' / selected['id'] / f'result-{selected["budget"]}.json').read_text())['training']
    duration = (datetime.fromisoformat(status['finished_at']) - datetime.fromisoformat(status['started_at'])).total_seconds()
    lines = ['# Small paired GPT: frozen sweep results', '',
        'The GPT modestly improves test and harder-audit ranking over the GRU, with continuing topic-dependent score levels and overlap. It is not a clear overall replacement for the selected n-gram on the reference test. Cluster ranking matters more than the global diagnostic cutoff.', '',
        '## Selected model and protocol', '',
        f"Validation selected {selected['id']}, {selected['pair']}: two independent {training[0]['parameters']:,}-parameter causal LMs. Each has {selected['layers']} pre-LayerNorm blocks, width{selected['width']}, {selected['heads']} attention heads, context{selected['context']}, GELU MLP4x, learned positions and tied token/output embeddings.", '',
        f"AdamW peak LR {selected['lr']}, weight decay {selected['weight_decay']} on matrix weights only, dropout {selected['dropout']}, batch{selected['batch_size']}, betas(.9,.95), clip1, FP16. Warmup250k target tokens then cosine to10% at24M, continuous across promotions. Seeds42/43. Actual targets good/salad: {training[0]['seen_tokens']:,}/{training[1]['seen_tokens']:,}; {training[0]['epochs']:.2f}/{training[1]['epochs']:.2f} corpus passes.", '',
        'Initialization: N(0,.02) linear/embedding weights, zero biases, LayerNorm gain1; attention/MLP residual output weights use std .02/sqrt(2*blocks). No pretrained weights. Preflight checked scales, causal masking, tied-head gradients, padding/EOS, schedule and exact checkpoint resume. Initial random-token loss12.058 bits/token; warmup training losses about10.3. Largest configured model/batch/context probes had finite GPU gradients.', '',
        'Same byte-identical4,096-piece tokenizer and prepared domain-separated corpora as the GRU/n-gram. Augmented corpus:3,205 good documents and1,347 salads, including989 inherited eligible teacher predictions. All288 archived writing-audit domains excluded from fitting and model/threshold selection. Every target including tails/EOS is predicted once, with local chunk positions reset. No label changes or filtering.', '',
        f'Full detached sweep/evaluation: {duration:.1f} seconds ({duration/60:.2f} minutes) on {manifest["gpu"]}.', '',
        '## Reference test', '',
        'Same2,317 documents (114 salads/2,203 good), each model at its own frozen validation macro-F1 diagnostic threshold.', '',
        '| Model | AP | ROC AUC | Macro F1 | Precision | Recall | Salad caught | Good flagged |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in [r for r in comparisons if r['cohort'] == 'test']:
        lines.append(f"| {r['model']} | {r['average_precision']:.4f} | {r['roc_auc']:.4f} | {r['macro_f1']:.4f} | {r['word_precision']:.1%} | {r['word_recall']:.1%} | {r['word_caught']}/114 | {r['good_flagged']}/2203 |")
    lines += ['', 'The GRU/GPT both selected augmented corpora; the selected n-gram uses gold salads with the larger good reference. The augmented n-gram diagnostic has test AP .9112. GPT test AP .9163 is a small gain over the same-corpus n-gram/GRU, while the selected gold n-gram remains .9470. These differences have not been established as statistically reliable. GPT uses about twice the GRU parameters and training targets, so this does not isolate architecture.', '',
        '## Harder archived writing audit', '',
        '47 salads,276 coherent documents,5 mixed excluded from binary metrics; same known targeted/score-stratified audit conditioned on Gemma retention.', '',
        '| Model | AP | ROC AUC | Salad caught /47 | Coherent flagged /276 |', '|---|---:|---:|---:|---:|']
    for r in [r for r in comparisons if r['cohort'] == 'writing_audit']:
        lines.append(f"| {r['model']} | {r['average_precision']:.4f} | {r['roc_auc']:.4f} | {r['word_caught']} | {r['good_flagged']} |")
    lines += ['', 'The global GPT diagnostic cutoff catches23 loan and3 download salads. Both coherent flags are readable trading promotion (traderonlineitalia.com, soldinet.it). No coherent loan pages are flagged, versus six under the GRU cutoff. The lower recall than the GRU at these independently chosen cutoffs should be read alongside the improved ranking metrics.', '',
        '## Within the mixed Gemma clusters', '',
        'All3,785 members of the same14 reviewed clusters were scored with the frozen GPT, including1,186 members of the seven mixed-review clusters. All328 audited scores agree with the archived frozen evaluation. Gray population members can overlap fitting data/domains and are marked; the writing-review domains do not.', '',
        '| Cluster | Reviewed coherent / salad | GRU AUC | GPT AUC | Completely separated reviewed ranges? |', '|---|---:|---:|---:|---|']
    for r in ranking:
        lines.append(f"| {r['cluster']}: {r['title']} | {r['reviewed_coherent']} / {r['reviewed_salad']} | {r['gru_auc']:.3f} | {r['gpt_auc']:.3f} | {'yes' if r['gpt_complete_review_separation'] else 'no'} |")
    lines += ['', 'Windows/programming improves from AUC .857 to1.000 on two salads/seven coherent pages. Anime improves from .769 to .861 but retains real overlap; dating remains weak (.400 to .500). Gambling, betting and downloads retain perfect reviewed class ordering, although the global GPT cutoff catches no gambling/betting/Windows salads and only3/6 downloads.', '',
        'A score-only mixture still isolates23 loan salads with zero coherent pages. Gambling/betting/downloads/Windows instead prefer one component despite useful local writing ordering. Dating now weakly prefers two components (BIC gain5.55), but they do not define writing classes; coherent-review property/medical clusters also fit multiple components. There is no universal high-component rejection rule.', '',
        f'Full population histograms, class ECDFs, reviewed ranges and shape summaries: `{cluster_dir.relative_to(shared.ROOT)}/report.md` and `mixed_cluster_distributions.png`.', '',
        '## Tuning evidence', '',
        'Fourteen initial settings at1M targets/LM, top6 at4M, top3 at12M, top2 at24M; best architecture compared the other corpus pairs at12M/24M. Total29 paired checkpoints across16 configurations. Selection used full non-audit validation AP only, tie AUC then smaller budget. No test/audit results changed selection.', '',
        '| Trial / corpus | Validation AP at1M | at4M | at12M | at24M |', '|---|---:|---:|---:|---:|']
    for trial_id in dict.fromkeys(r['id'] for r in sweep):
        values = {r['budget']: r['validation_average_precision'] for r in sweep if r['id'] == trial_id}
        formatted = [f'{values[b]:.4f}' if b in values else '—' for b in [1_000_000,4_000_000,12_000_000,24_000_000]]
        lines.append('| ' + trial_id + ' | ' + ' | '.join(formatted) + ' |')
    lines += ['', 'The selected architecture is the reference192-wide/two-block model with lower weight decay (.01 versus .1). Its gold_large_good AP peaks at12M rather than24M; augmentation improves to .9534 at12M and .9536 at24M. The latter gain is tiny and stopping-time optimality is not established. Context256/512 and several other settings were pruned at1M; early pruning can miss slower learners. This single-seed bounded search does not establish an optimal architecture, context length or schedule.', '',
        '## Verification and saved models', '',
        f"All{checked_outputs} archived training-output hashes, source snapshots, tokenizer identity, selected-stage weights, validation winner/thresholds, domain exclusions and frozen metrics verified. Public CPU Parquet inference agrees with saved GPU predictions on{len(checked)} documents, including the four nearest the cutoff; maximum score difference {discrepancy:.6g} bits/token. Eleven focused preflight unit checks passed; details in `postflight_validation.json` and `inputs/unit-tests.log`.", '',
        '`classifier.json`, `good_augmented.pt`, `salad_augmented.pt` and `sentencepiece.model` are ready for inference. Raw scores remain available for local analysis; global thresholds are comparison points only. No labels, original models, cluster assignments or retention decisions changed. Full100k-pool scoring was not run.', '',
        'Reproduce: `experiments/seo/GPT.md`. Source FineWeb2 ita_Latn revision af9c13333eb981300149d5ca60a8e9d659b276b9; ODC-By1.0/Common Crawl terms. Mostly propagated labels, related generator families, small cluster samples and the known targeted audit limit generalization.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    shutil.copyfile(Path(__file__), output / 'inputs' / Path(__file__).name)
    manifest['postprocessing'] = {'script': str(Path(__file__)), 'sha256': shared.digest(Path(__file__)),
                                 'cluster_analysis': str(cluster_dir)}
    manifest['outputs'] = {str(p.relative_to(output)): shared.digest(p) for p in output.rglob('*')
                           if p.is_file() and p != output / 'manifest.json' and p.name not in ['status.json', 'sweep.log', 'flywheel.json']}
    shared.save(output / 'manifest.json', manifest)
    print(json.dumps(validation), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--clusters', type=Path, default=CLUSTERS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    report(args.output, args.clusters)
