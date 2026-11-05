"""Describe paired-GPT and Gemma chunk distributions across frozen cluster panels."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import shutil
import time

from perturb_embeddings import (ROOT, MODEL, REVISION, PREFIX, tokenizer, load_model,
                                embed, digest, save, write)
from chunk_coherence import fixed_chunks
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

OUTPUT = ROOT / 'artifacts/seo-filtering/cluster-gpt-coherence-v1'
GPT = ROOT / 'artifacts/seo-classifier/gpt-sentencepiece-v1'
PRIOR = ROOT / 'artifacts/seo-filtering/gpt-cluster-distributions-v1'
ORIGINAL = ROOT / 'artifacts/seo-embeddings/joint-100k-labels'
ASSIGNMENTS = ROOT / 'artifacts/seo-embeddings/joint-100k/joint/umap10_seed42_leaf50_10/assignments.parquet'
DOCUMENTS = ROOT / 'artifacts/seo-labeling/joint-100k/documents.parquet'
OLD_CHUNKS = ROOT / 'artifacts/seo-filtering/gemma-chunk-coherence-v1'
BAD = [0, 1, 13, 47, 107, 120]
GOOD = [67, 91, 94, 98]
METRICS = ['gpt_score', 'chunk_distance', 'chunk_distance_content', 'chunk_q90_distance']
GROUP_COLORS = {'confirmed_mixed': '#c77923', 'coherent_reviews_only': '#23845b',
                'spam_like_reviews': '#cf453e', 'content_bearing_reviews': '#3977a5'}


def adjacent_stats(vectors):
    """O(n*d), rather than forming a quadratic full-document cosine matrix."""
    x = np.asarray(vectors, dtype=np.float64)
    if len(x) < 2:
        return {'distance': None, 'q90_distance': None}, []
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all() or np.any(norms == 0):
        raise ValueError('Expected finite nonzero embeddings')
    x = x / norms
    distances = 1 - np.clip(np.sum(x[:-1] * x[1:], axis=1), -1, 1)
    return {'distance': float(distances.mean()),
            'q90_distance': float(np.quantile(distances, .9))}, distances.tolist()


def summary(values):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return {k: None for k in ['mean', 'min', 'q05', 'q25', 'median', 'q75', 'q90', 'q95', 'max', 'iqr']}
    q = np.quantile(x, [0, .05, .25, .5, .75, .9, .95, 1])
    return dict(zip(['min', 'q05', 'q25', 'median', 'q75', 'q90', 'q95', 'max'], map(float, q))) | {
        'mean': float(x.mean()), 'iqr': float(q[4] - q[2])}


def subset_rows(rows, subset):
    if subset == 'all':
        return rows
    eligible = [r for r in rows if r['chunk_distance'] is not None]
    if subset == 'eligible':
        return eligible
    if subset == 'unseen_domain':
        return [r for r in eligible if not r['gpt_fitting_domain']]
    if subset == 'four_chunks':
        return [r for r in eligible if r['chunks'] >= 4]
    if subset == 'four_to_seven':
        return [r for r in eligible if 4 <= r['chunks'] <= 7]
    raise ValueError(subset)


def archive_code(output):
    for name in ['profile_cluster_coherence.py', 'test_profile_cluster_coherence.py',
                 'CLUSTER_SCORE_DISTRIBUTIONS.md', 'chunk_coherence.py',
                 'perturb_embeddings.py', 'train_gpt.py', 'train_gru.py']:
        shutil.copyfile(Path(__file__).with_name(name), output / 'inputs' / name)
    for name in ['pyproject.toml', 'uv.lock']:
        shutil.copyfile(ROOT / name, output / 'inputs' / name)


def prepare(output):
    if output.exists():
        raise ValueError('Use a fresh output directory')
    profiles = pq.read_table(PRIOR / 'cluster_profiles.parquet').to_pylist()
    members = pq.read_table(PRIOR / 'member_scores.parquet').to_pylist()
    reviews = pq.read_table(PRIOR / 'reviewed_scores.parquet').to_pylist()
    annotations = {r['cluster']: r for r in pq.read_table(ORIGINAL / 'cluster_labels.parquet').to_pylist()}
    clusters = []
    for r in profiles:
        clusters.append({'panel': 'retained_gemma', 'cluster': r['cluster'],
            'cluster_key': f"retained:{r['cluster']}", 'title': r['title'],
            'quality_group': 'confirmed_mixed' if r['reviewed_salad'] else 'coherent_reviews_only',
            'members': r['members'], 'reviewed_coherent': r['reviewed_coherent'],
            'reviewed_salad': r['reviewed_salad'], 'reviewed_mixed': r['reviewed_mixed'],
            'quality_basis': 'Archived individual writing reviews; targeted/score-stratified; not a purity estimate.'})
    for c in BAD + GOOD:
        r = annotations[c]
        assert r['quality_signal'] == ('spam_like' if c in BAD else 'content_bearing')
        clusters.append({'panel': 'original_e5', 'cluster': c, 'cluster_key': f'original:{c}',
            'title': r['label'], 'quality_group': 'spam_like_reviews' if c in BAD else 'content_bearing_reviews',
            'members': r['documents'], 'reviewed_coherent': None, 'reviewed_salad': None,
            'reviewed_mixed': None, 'quality_basis': r['note'],
            'catalog_reviewed_documents': r['reviewed_documents']})
    memberships = [{'sample_id': r['sample_id'], 'cluster_key': f"retained:{r['cluster']}"} for r in members]
    memberships += [{'sample_id': r['sample_id'], 'cluster_key': f"original:{r['cluster']}"}
                    for r in pq.read_table(ASSIGNMENTS).to_pylist() if r['cluster'] in BAD + GOOD]
    assert len(memberships) == len({(r['sample_id'], r['cluster_key']) for r in memberships})
    counts = Counter(r['cluster_key'] for r in memberships)
    assert all(counts[r['cluster_key']] == r['members'] for r in clusters)
    ids = sorted({r['sample_id'] for r in memberships})
    docs = pq.read_table(DOCUMENTS, columns=['sample_id', 'text', 'url', 'domain', 'split_group'],
                         filters=[('sample_id', 'in', ids)]).to_pylist()
    assert len(docs) == len(ids) == len({r['sample_id'] for r in docs})
    train = pq.read_table(GPT / 'training_documents.parquet', columns=['sample_id', 'split_group']).to_pylist()
    fit_ids, fit_domains = {r['sample_id'] for r in train}, {r['split_group'] for r in train}
    assert not fit_domains.intersection(r['domain'] for r in reviews)
    cached = {r['sample_id']: r for r in members}
    tok = tokenizer()
    chunks, coverage = [], []
    for number, doc in enumerate(sorted(docs, key=lambda r: r['sample_id'])):
        doc.update(gpt_fitting_document=doc['sample_id'] in fit_ids,
                   gpt_fitting_domain=doc['split_group'] in fit_domains,
                   text_sha256=__import__('hashlib').sha256(doc['text'].encode()).hexdigest())
        cc, total, tail = fixed_chunks(' '.join(doc['text'].split()), tok, 128)
        coverage.append({'sample_id': doc['sample_id'], 'content_tokens': total,
                         'chunks': len(cc), 'discarded_tail_tokens': tail})
        for i, chunk in enumerate(cc):
            chunks.append({'sample_id': doc['sample_id'], 'chunk_index': i,
                           'chunk_id': f"{doc['sample_id']}:{i:06}", **chunk})
        if number % 500 == 0:
            print(f'Prepared {number}/{len(docs)} documents; {len(chunks)} chunks', flush=True)
    gpt_scores = [{'sample_id': d['sample_id'], 'gpt_score': cached[d['sample_id']]['score'],
                   'gpt_loss_good': cached[d['sample_id']]['loss_good'],
                   'gpt_loss_salad': cached[d['sample_id']]['loss_word_salad'],
                   'gpt_tokens': cached[d['sample_id']]['tokens'], 'origin': 'cached'}
                  for d in docs if d['sample_id'] in cached]
    output.mkdir(parents=True)
    (output / 'inputs').mkdir()
    for name, rows in [('clusters', clusters), ('memberships', memberships), ('documents', docs),
                       ('chunks', chunks), ('coverage', coverage), ('cached_gpt_scores', gpt_scores),
                       ('writing_reviews', reviews)]:
        write(output / f'{name}.parquet', rows)
    archive_code(output)
    selected = json.loads((GPT / 'classifier.json').read_text())['selected']
    from train_gru import PAIRS
    sources = [DOCUMENTS, ASSIGNMENTS, ORIGINAL / 'cluster_labels.parquet',
        ORIGINAL / 'manifest.json', PRIOR / 'member_scores.parquet', PRIOR / 'reviewed_scores.parquet',
        PRIOR / 'cluster_profiles.parquet', GPT / 'manifest.json', GPT / 'classifier.json',
        GPT / 'sentencepiece.model', GPT / 'training_documents.parquet',
        *[GPT / f'{name}.pt' for name in PAIRS[selected['pair']]]]
    manifest = {'status': 'prepared', 'created_at': datetime.now(timezone.utc).isoformat(),
        'seed': 42, 'embedding_model': MODEL, 'embedding_revision': REVISION,
        'embedding_prompt': PREFIX, 'encoder_license': 'Apache-2.0', 'gpt_model': str(GPT),
        'gpt_configuration': selected, 'clusters': len(clusters), 'memberships': len(memberships),
        'unique_documents': len(docs), 'chunk_rows': len(chunks), 'cached_gpt_documents': len(gpt_scores),
        'short_documents': sum(c['chunks'] < 2 for c in coverage),
        'chunk_count_quantiles': summary([c['chunks'] for c in coverage]),
        'provenance': json.loads((GPT / 'manifest.json').read_text())['provenance'],
        'protocol': (Path(__file__).with_name('CLUSTER_SCORE_DISTRIBUTIONS.md')).read_text(),
        'inputs': {str(p): digest(p) for p in sources},
        'code': {str(p.relative_to(output)): digest(p) for p in (output / 'inputs').iterdir()},
        'outputs': {p.name: digest(p) for p in output.glob('*.parquet')}}
    save(output / 'manifest.json', manifest)
    print(json.dumps({k: manifest[k] for k in ['clusters', 'memberships', 'unique_documents',
        'chunk_rows', 'short_documents', 'chunk_count_quantiles']}, indent=2), flush=True)


def verify_inputs(output, manifest):
    for name in ['documents.parquet', 'chunks.parquet', 'coverage.parquet', 'memberships.parquet']:
        assert digest(output / name) == manifest['outputs'][name], name
    # Refuse silently changing the frozen model or current implementation on resume.
    for path, expected in manifest['inputs'].items():
        if str(GPT) in path:
            assert digest(Path(path)) == expected, path
    for path, expected in manifest['code'].items():
        assert digest(output / path) == expected, path
        live = Path(__file__).with_name(Path(path).name)
        if live.exists():
            assert digest(live) == expected, str(live)


def run(output, device, batch_size, pilot):
    import torch
    import sentencepiece as spm
    from importlib.metadata import version
    from train_gru import load_pair, score_rows, normalize
    from train_gpt import GPTLM
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads((output / 'manifest.json').read_text())
    verify_inputs(output, manifest)
    docs = pq.read_table(output / 'documents.parquet').to_pylist()
    rows = pq.read_table(output / 'chunks.parquet').to_pylist()
    pilot_ids = sorted({r['sample_id'] for r in rows})[:4]
    if pilot:
        rows = [r for r in rows if r['sample_id'] in pilot_ids][:256]
    folder = output / ('pilot_embeddings' if pilot else 'embeddings')
    folder.mkdir(exist_ok=True)
    shard_key = 'pilot_embedding_shards' if pilot else 'embedding_shards'
    prior_shards = dict(manifest.get(shard_key, {}))
    model, dtype = load_model(device)
    a = embed(model, [rows[0]], device)
    b = embed(model, rows[:min(16, len(rows))], device)
    parity = [float(np.dot(x[0], y[0])) for x, y in zip(a, b)]
    assert min(parity) > .99999, parity
    started, completed = time.monotonic(), 0
    shard_hashes = {}
    for offset in range(0, len(rows), 2048):
        path = folder / f'{offset // 2048:05}.parquet'
        part = rows[offset:offset + 2048]
        if path.exists():
            old = pq.read_table(path, columns=['chunk_id']).column('chunk_id').to_pylist()
            assert old == [r['chunk_id'] for r in part]
            assert prior_shards.get(path.name) == digest(path)
        else:
            result = []
            for start in range(0, len(part), batch_size):
                batch = part[start:start + batch_size]
                project, content = embed(model, batch, device)
                assert np.isfinite(project).all() and np.isfinite(content).all()
                assert np.max(abs(np.linalg.norm(project, axis=1) - 1)) < 1e-5
                assert np.max(abs(np.linalg.norm(content, axis=1) - 1)) < 1e-5
                result.extend({k: r[k] for k in ['sample_id', 'chunk_id', 'chunk_index']} |
                    {'embedding_project': p.tolist(), 'embedding_content': c.tolist()}
                    for r, p, c in zip(batch, project, content))
            tmp = path.with_suffix('.partial')
            write(tmp, result)
            tmp.replace(path)
        completed += len(part)
        shard_hashes[path.name] = digest(path)
        manifest[shard_key] = prior_shards | shard_hashes
        save(output / 'manifest.json', manifest)
        print(f'Embedded {completed}/{len(rows)} chunks; {time.monotonic() - started:.1f}s', flush=True)
    embedding_seconds = time.monotonic() - started
    del model
    if device == 'cuda':
        torch.cuda.empty_cache()
    if not pilot:
        gpt_path = output / 'gpt_scores.parquet'
        if not gpt_path.exists():
            cached = pq.read_table(output / 'cached_gpt_scores.parquet').to_pylist()
            known = {r['sample_id'] for r in cached}
            selected, models = load_pair(GPT, device, GPTLM)
            sp = spm.SentencePieceProcessor(model_file=str(GPT / 'sentencepiece.model'))
            todo = [r for r in docs if r['sample_id'] not in known]
            new_scores = []
            for offset in range(0, len(todo), 128):
                batch = todo[offset:offset + 128]
                scores = score_rows([{'sample_id': r['sample_id']} for r in batch],
                    [sp.encode(normalize(r['text'])) for r in batch], selected, models, device)
                new_scores.extend({'sample_id': r['sample_id'], 'gpt_score': r['score'],
                    'gpt_loss_good': r['loss_good'], 'gpt_loss_salad': r['loss_word_salad'],
                    'gpt_tokens': r['tokens'], 'origin': 'new'} for r in scores)
                print(f'GPT scored {min(offset + 128, len(todo))}/{len(todo)} additional documents', flush=True)
            # A fresh calculation checks compatibility with cached scores.
            check_docs = [r for r in docs if r['sample_id'] in known][:6]
            check = score_rows([{'sample_id': r['sample_id']} for r in check_docs],
                [sp.encode(normalize(r['text'])) for r in check_docs], selected, models, device)
            lookup = {r['sample_id']: r['gpt_score'] for r in cached}
            error = max(abs(r['score'] - lookup[r['sample_id']]) for r in check)
            assert error < .001, error
            manifest['gpt_cached_check_max_error'] = error
            write(gpt_path, cached + new_scores)
        elif 'gpt_scores.parquet' in manifest['outputs']:
            assert digest(gpt_path) == manifest['outputs']['gpt_scores.parquet']
        manifest['outputs']['gpt_scores.parquet'] = digest(gpt_path)
    record = {'device': device, 'dtype': dtype, 'batch_size': batch_size, 'padding_parity': parity,
        'chunk_rows': completed, 'embedding_seconds_this_invocation': embedding_seconds,
        'total_seconds_this_invocation': time.monotonic() - started,
        'packages': {p: version(p) for p in ['torch', 'transformers', 'numpy', 'pyarrow']}}
    if device == 'cuda':
        record['peak_gpu_bytes'] = torch.cuda.max_memory_allocated()
    manifest['pilot' if pilot else 'inference'] = record
    manifest['status'] = 'pilot_completed' if pilot else 'scored'
    save(output / 'manifest.json', manifest)
    print(json.dumps(record), flush=True)


def correlations(rows, left, right):
    valid = [r for r in rows if r[left] is not None and r[right] is not None]
    if len(valid) < 3 or len({r[left] for r in valid}) < 2 or len({r[right] for r in valid}) < 2:
        return None
    return float(spearmanr([r[left] for r in valid], [r[right] for r in valid]).statistic)


def analyze(output):
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['status'] in ['scored', 'completed']
    verify_inputs(output, manifest)
    docs = {r['sample_id']: r for r in pq.read_table(output / 'documents.parquet').to_pylist()}
    coverage = {r['sample_id']: r for r in pq.read_table(output / 'coverage.parquet').to_pylist()}
    gpt = {r['sample_id']: r for r in pq.read_table(output / 'gpt_scores.parquet').to_pylist()}
    assert digest(output / 'gpt_scores.parquet') == manifest['outputs']['gpt_scores.parquet']
    groups = defaultdict(list)
    for path in sorted((output / 'embeddings').glob('*.parquet')):
        assert digest(path) == manifest['embedding_shards'][path.name]
        for r in pq.read_table(path).to_pylist():
            for pool in ['project', 'content']:
                r['embedding_' + pool] = np.asarray(r['embedding_' + pool], dtype=np.float32)
            groups[r['sample_id']].append(r)
    metrics, distances = {}, []
    for sample, doc in docs.items():
        group = sorted(groups.get(sample, []), key=lambda r: r['chunk_index'])
        assert [r['chunk_index'] for r in group] == list(range(coverage[sample]['chunks']))
        assert len({r['chunk_id'] for r in group}) == len(group)
        p, pd = adjacent_stats([r['embedding_project'] for r in group])
        c, cd = adjacent_stats([r['embedding_content'] for r in group])
        metrics[sample] = {k: doc[k] for k in ['sample_id', 'domain', 'url',
            'gpt_fitting_document', 'gpt_fitting_domain']} | coverage[sample] | gpt[sample] | {
            'chunk_distance': p['distance'], 'chunk_distance_content': c['distance'],
            'chunk_q90_distance': p['q90_distance']}
        distances.extend({'sample_id': sample, 'left_index': i, 'project_distance': x,
                          'content_distance': y} for i, (x, y) in enumerate(zip(pd, cd)))
    assert sum(len(g) for g in groups.values()) == manifest['chunk_rows']
    del groups
    # Cross-check previously published metrics on all overlapping pilot documents.
    checks = []
    for old in pq.read_table(OLD_CHUNKS / 'document_metrics.parquet').to_pylist():
        if old['scheme'] == 'tokens128' and old['scope'] == 'full' and old['sample_id'] in metrics:
            key = 'chunk_distance' if old['pool'] == 'project' else 'chunk_distance_content'
            error = abs(metrics[old['sample_id']][key] - old['adjacent_distance'])
            assert error < 1e-5, (old['sample_id'], error)
            checks.append(error)
    clusters = pq.read_table(output / 'clusters.parquet').to_pylist()
    cluster_by_key = {r['cluster_key']: r for r in clusters}
    reviews = {r['sample_id']: r for r in pq.read_table(output / 'writing_reviews.parquet').to_pylist()}
    joined = []
    for member in pq.read_table(output / 'memberships.parquet').to_pylist():
        meta = cluster_by_key[member['cluster_key']]
        row = metrics[member['sample_id']] | member | {k: meta[k] for k in ['panel', 'cluster', 'title', 'quality_group']}
        # Writing labels belong to this retained fit; never propagate them to a cluster.
        review = reviews.get(member['sample_id']) if meta['panel'] == 'retained_gemma' else None
        row['writing'] = review['writing'] if review else None
        row['review_quality'] = review['quality'] if review else None
        joined.append(row)
    profiles = []
    for cluster in clusters:
        all_rows = [r for r in joined if r['cluster_key'] == cluster['cluster_key']]
        for subset in ['all', 'eligible', 'unseen_domain', 'four_chunks', 'four_to_seven']:
            rows = subset_rows(all_rows, subset)
            for metric in METRICS:
                valid = [r for r in rows if r[metric] is not None]
                domain_values = defaultdict(list)
                for r in valid:
                    domain_values[r['domain']].append(r[metric])
                profiles.append(cluster | {'subset': subset, 'metric': metric, 'documents': len(valid),
                    'domains': len(domain_values), 'fitting_documents': sum(r['gpt_fitting_document'] for r in valid),
                    'fitting_domain_documents': sum(r['gpt_fitting_domain'] for r in valid),
                    'missing': len(rows) - len(valid), **summary([r[metric] for r in valid]),
                    'domain_balanced_mean': float(np.mean([np.mean(v) for v in domain_values.values()])) if valid else None,
                    'length_spearman': correlations(valid, 'content_tokens', metric),
                    'gpt_coherence_spearman': correlations(valid, 'gpt_score', 'chunk_distance')})
    diagnostics = []
    for panel in ['retained_gemma', 'original_e5']:
        for subset in ['eligible', 'unseen_domain', 'four_chunks', 'four_to_seven']:
            for metric in METRICS:
                for statistic in ['median', 'q90', 'q95', 'iqr', 'domain_balanced_mean']:
                    rows = [r for r in profiles if r['panel'] == panel and r['subset'] == subset and
                            r['metric'] == metric and r[statistic] is not None]
                    y = [r['quality_group'] in ['confirmed_mixed', 'spam_like_reviews'] for r in rows]
                    diagnostics.append({'panel': panel, 'subset': subset, 'metric': metric,
                        'statistic': statistic, 'clusters': len(rows), 'positive_clusters': sum(y),
                        'auc': float(roc_auc_score(y, [r[statistic] for r in rows])) if len(set(y)) == 2 else None})
    writing = []
    for cluster in clusters:
        group = [r for r in joined if r['cluster_key'] == cluster['cluster_key'] and r['writing'] in ['coherent', 'word_salad']]
        for metric in METRICS:
            rr = [r for r in group if r[metric] is not None]
            y = [r['writing'] == 'word_salad' for r in rr]
            writing.append({'cluster_key': cluster['cluster_key'], 'metric': metric, 'documents': len(rr),
                'salad': sum(y), 'coherent': len(y) - sum(y),
                'auc': float(roc_auc_score(y, [r[metric] for r in rr])) if len(set(y)) == 2 else None})
    for name, rows in [('document_scores', list(metrics.values())), ('membership_scores', joined),
        ('adjacent_distances', distances), ('cluster_profiles', profiles),
        ('cluster_diagnostics', diagnostics), ('writing_diagnostics', writing)]:
        write(output / f'{name}.parquet', rows)
    validation = {'unique_documents': len(metrics), 'memberships': len(joined),
        'embedded_chunks': manifest['chunk_rows'], 'all_chunk_sequences_complete': True,
        'prior_chunk_metrics_checked': len(checks), 'prior_chunk_max_error': max(checks),
        'short_unique_documents': sum(r['chunk_distance'] is None for r in metrics.values()),
        'finite_gpt_scores': all(np.isfinite(r['gpt_score']) for r in metrics.values()),
        'writing_reviews_joined': sum(r['writing'] is not None for r in joined),
        'all_writing_review_domains_outside_gpt_training_pool': all(not r['gpt_fitting_domain'] for r in joined if r['writing'])}
    assert validation['finite_gpt_scores'] and validation['all_writing_review_domains_outside_gpt_training_pool']
    save(output / 'validation.json', validation)
    plot(output, clusters, joined, profiles)
    report(output, clusters, joined, profiles, diagnostics, writing, validation)
    manifest.update(status='completed', completed_at=datetime.now(timezone.utc).isoformat())
    manifest['outputs'].update({p.name: digest(p) for p in output.iterdir() if p.is_file() and p.name != 'manifest.json'})
    save(output / 'manifest.json', manifest)
    print(json.dumps(validation, indent=2), flush=True)


def plot(output, clusters, joined, profiles):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = {'coherent': '#23845b', 'word_salad': '#cf453e', 'mixed': '#9765b0'}
    for panel in ['retained_gemma', 'original_e5']:
        cc = [c for c in clusters if c['panel'] == panel]
        for metric, xlabel in [('gpt_score', 'GPT good − salad loss (bits/token)'),
                                ('chunk_distance', 'Mean neighboring-chunk cosine distance')]:
            fig, axes = plt.subplots((len(cc) + 2) // 3, 3, figsize=(15, 3.1 * ((len(cc) + 2) // 3)), squeeze=False)
            shared = [r[metric] for r in joined if r['panel'] == panel and r['chunk_distance'] is not None]
            bounds = np.quantile(shared, [.001, .999])
            limits = [bounds[0] - .03 * (bounds[1] - bounds[0]), bounds[1] + .03 * (bounds[1] - bounds[0])]
            for ax, cluster in zip(axes.flat, cc):
                rows = [r for r in joined if r['cluster_key'] == cluster['cluster_key'] and r['chunk_distance'] is not None]
                values = [r[metric] for r in rows]
                ax.hist(values, bins=np.linspace(*limits, 32), color='#cbd2d8', edgecolor='white', density=True)
                for writing, color in colors.items():
                    vals = [r[metric] for r in rows if r['writing'] == writing]
                    ax.plot(vals, [-.04 - .04 * list(colors).index(writing)] * len(vals), '|',
                            transform=ax.get_xaxis_transform(), color=color, clip_on=False)
                title = cluster['title'] if len(cluster['title']) <= 39 else cluster['title'][:38] + '…'
                ax.set_title(f"{cluster['cluster_key']} · n={len(rows)}\n{title}", fontsize=10)
                ax.set_xlim(limits)
                ax.set_xlabel(xlabel, fontsize=8)
                ax.tick_params(labelsize=8, axis='x', pad=17)
                ax.grid(alpha=.12)
            for ax in list(axes.flat)[len(cc):]:
                ax.axis('off')
            fig.suptitle(f'{panel}: {metric} distributions · identical chunk-eligible documents', fontsize=15)
            fig.text(.5, .005, 'Common x scale within this figure; pooled 0.1–99.9% display range (tails retained in Parquet). Colored ticks: individual archived reviews.', ha='center', fontsize=9)
            fig.subplots_adjust(left=.055, right=.98, bottom=.075, top=.92, hspace=.8, wspace=.28)
            fig.savefig(output / f'{panel}_{metric}_histograms.png', dpi=150)
            plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for metric, ax in zip(['gpt_score', 'chunk_distance'], axes):
            for cluster in cc:
                vals = np.sort([r[metric] for r in joined if r['cluster_key'] == cluster['cluster_key'] and r['chunk_distance'] is not None])
                ax.step(vals, np.arange(1, len(vals) + 1) / len(vals), where='post',
                    label=str(cluster['cluster']), lw=1.5, alpha=.8,
                    color=GROUP_COLORS[cluster['quality_group']],
                    linestyle=['-', '--', ':', '-.'][cc.index(cluster) % 4])
            ax.set(xlabel=metric, ylabel='Fraction of eligible documents', ylim=(0, 1.02))
            ax.legend(ncol=4, fontsize=8)
            ax.grid(alpha=.15)
        handles = [Line2D([0], [0], color=color, lw=2, label=key.replace('_', ' ')) for key, color in GROUP_COLORS.items()
                   if key in {c['quality_group'] for c in cc}]
        fig.legend(handles=handles, loc='lower center', ncol=2)
        fig.suptitle(f'{panel}: cluster ECDFs on common scales')
        fig.tight_layout(rect=(0, .07, 1, .95))
        fig.savefig(output / f'{panel}_ecdfs.png', dpi=170)
        plt.close(fig)
        fig, axes = plt.subplots((len(cc) + 2) // 3, 3, figsize=(15, 3.3 * ((len(cc) + 2) // 3)), squeeze=False)
        rr = [r for r in joined if r['panel'] == panel and r['chunk_distance'] is not None]
        xb, yb = [np.quantile([r[k] for r in rr], [.001, .999]) for k in ['gpt_score', 'chunk_distance']]
        for ax, cluster in zip(axes.flat, cc):
            rows = [r for r in rr if r['cluster_key'] == cluster['cluster_key']]
            ax.scatter([r['gpt_score'] for r in rows], [r['chunk_distance'] for r in rows], s=8, color='#a4afb9', alpha=.45)
            for writing, color in colors.items():
                rev = [r for r in rows if r['writing'] == writing]
                ax.scatter([r['gpt_score'] for r in rev], [r['chunk_distance'] for r in rev], s=24, color=color, edgecolors='white', linewidths=.4)
            ax.set(xlim=xb, ylim=yb, xlabel='GPT score', ylabel='Adjacent chunk distance')
            ax.set_title(f"{cluster['cluster_key']}: {cluster['title'][:40]}", fontsize=9)
            ax.grid(alpha=.15)
        for ax in list(axes.flat)[len(cc):]:
            ax.axis('off')
        fig.suptitle(f'{panel}: joint document scores · common axes')
        if panel == 'retained_gemma':
            fig.legend(handles=[Line2D([0], [0], marker='o', color=color, ls='none', label=w.replace('_', ' '))
                                for w, color in colors.items()], loc='lower center', ncol=3)
        fig.tight_layout(rect=(0, .035, 1, .97))
        fig.savefig(output / f'{panel}_joint_scores.png', dpi=150)
        plt.close(fig)
    # Cluster-level locations/spreads on shared scales, including training-domain sensitivity.
    for subset in ['eligible', 'unseen_domain']:
        fig, axes = plt.subplots(1, 2, figsize=(15, 11), sharey=True)
        for ax, metric in zip(axes, ['gpt_score', 'chunk_distance']):
            for i, cluster in enumerate(clusters):
                r = next(r for r in profiles if r['cluster_key'] == cluster['cluster_key'] and r['subset'] == subset and r['metric'] == metric)
                if r['documents']:
                    color = GROUP_COLORS[r['quality_group']]
                    ax.plot([r['q05'], r['q95']], [i, i], color=color, lw=1.4, alpha=.5)
                    ax.plot([r['q25'], r['q75']], [i, i], color=color, lw=5)
                    ax.scatter(r['median'], i, color=color, s=27, zorder=3)
            ax.set(xlabel=metric)
            ax.grid(axis='x', alpha=.2)
        axes[0].set_yticks(range(len(clusters)), [f"{c['cluster_key']} {c['title'][:33]}" for c in clusters], fontsize=9)
        axes[0].invert_yaxis()
        fig.suptitle(f'Cluster distributions: {subset} · median, IQR, 5–95%')
        fig.legend(handles=[Line2D([0], [0], color=color, lw=3, label=key.replace('_', ' ')) for key, color in GROUP_COLORS.items()], loc='lower center', ncol=2)
        fig.tight_layout(rect=(0, .06, 1, .96))
        fig.savefig(output / f'cluster_overview_{subset}.png', dpi=175)
        plt.close(fig)


def report(output, clusters, joined, profiles, diagnostics, writing, validation):
    def fmt(v):
        return '—' if v is None else f'{v:.3f}'
    lookup = {(r['cluster_key'], r['subset'], r['metric']): r for r in profiles}
    lines = ['# GPT and chunk-coherence distributions across cluster qualities', '',
        f"{len(clusters)} fixed clusters, {validation['memberships']:,} memberships, {validation['unique_documents']:,} unique documents. Retained Gemma: seven confirmed mixed clusters and seven coherent-reviewed comparisons. Original E5: six spam-like-reviewed clusters and four content-bearing-reviewed comparisons. Different fits and filtering stages are separate panels; cluster annotations do not establish member purity.", '',
        'Scores use frozen models. Higher GPT good−salad loss and higher mean neighboring 128-token chunk distance are the prespecified suspicious directions. Full documents; float32 Gemma; both prompt-inclusive and content-only pooling. No classifier fitting, cutoffs, extraction, label updates or retention changes.', '',
        '![Cluster comparison](cluster_overview_eligible.png)', '',
        '## Matched eligible-document distributions', '',
        'Each cell gives median / q90 / q95. Both scores use exactly the same eligible documents per cluster. Short documents remain in GPT-only Parquet summaries.', '',
        '| Cluster | Review evidence | Eligible / all | Training-domain eligible | GPT | Chunk distance | Content-only chunk distance |',
        '|---|---|---:|---:|---|---|---|']
    for c in clusters:
        g, e, p = [lookup[c['cluster_key'], 'eligible', k] for k in ['gpt_score', 'chunk_distance', 'chunk_distance_content']]
        triple = lambda r: ' / '.join(fmt(r[k]) for k in ['median', 'q90', 'q95'])
        lines.append(f"| {c['cluster_key']} {c['title']} | {c['quality_group']} | {g['documents']}/{c['members']} | {g['fitting_domain_documents']} | {triple(g)} | {triple(e)} | {triple(p)} |")
    lines += ['', '## Cluster-ranking diagnostics', '',
        'Retrospective ROC AUC treats each selected cluster equally: confirmed mixed versus coherent-only reviews in retained Gemma; spam-like versus content-bearing reviews in original E5. Higher statistic = suspicious; no direction flipping or fitted combination. These are selected, incomplete cluster labels and very small cluster counts, not detector validation. The strongest statistic chosen after seeing this table would be optimistic.', '',
        '| Panel / subset | Statistic | Clusters | GPT AUC | Chunk AUC | Content-only chunk AUC |', '|---|---|---:|---:|---:|---:|']
    for panel in ['retained_gemma', 'original_e5']:
        for subset in ['eligible', 'unseen_domain', 'four_chunks', 'four_to_seven']:
            for statistic in ['median', 'q90', 'q95', 'iqr', 'domain_balanced_mean']:
                rr = [next(r for r in diagnostics if (r['panel'], r['subset'], r['metric'], r['statistic']) == (panel, subset, m, statistic)) for m in METRICS[:3]]
                lines.append(f"| {panel} / {subset} | {statistic} | {rr[0]['clusters']} | {' | '.join(fmt(r['auc']) for r in rr)} |")
    lines += ['', '## Individual writing reviews within mixed clusters', '',
        'These checks separate within-cluster document ordering from between-cluster contamination ranking. Only archived individual writing reviews receive writing labels.', '',
        '| Retained cluster | GPT n / AUC | Chunk n / AUC | Content-only n / AUC |', '|---|---|---|---|']
    for c in clusters:
        if c['quality_group'] == 'confirmed_mixed':
            rr = [next(r for r in writing if r['cluster_key'] == c['cluster_key'] and r['metric'] == m) for m in METRICS[:3]]
            lines.append(f"| {c['cluster_key']} {c['title']} | " + ' | '.join(f"{r['documents']} / {fmt(r['auc'])}" for r in rr) + ' |')
    lines += ['', '## Training exposure and length controls', '',
        '![Training-domain sensitivity](cluster_overview_unseen_domain.png)', '',
        'The unseen_domain subset excludes every domain in the GPT training-document pool, conservatively including documents that may not enter the winning corpus pair. Historical spam clusters can overlap the fitting data heavily. The four_chunks sensitivity removes very short coherence estimates; it is not a complete length match. A post-hoc four_to_seven sensitivity, added after observing the IQR separation, compares a narrower chunk-count range. It still does not exactly match length or topic; its per-cluster sample counts are preserved in cluster_profiles.parquet. Domain-balanced means weight each domain equally within its cluster. Per-cluster length/score Spearman correlations are preserved in cluster_profiles.parquet.', '',
        '## Distribution and joint-score plots', '']
    for panel in ['retained_gemma', 'original_e5']:
        for name in ['ecdfs', 'gpt_score_histograms', 'chunk_distance_histograms', 'joint_scores']:
            lines += [f'![{panel} {name}]({panel}_{name}.png)', '']
    lines += ['## Interpretation limits and reproducibility', '',
        'Coherent-reviewed clusters can contain undiscovered salads. Spam-like cluster descriptions come from small representative excerpt samples; readable promotion and boilerplate are not automatically salad. Earlier and retained panels differ in topic, clustering encoder, membership, and filter exposure. Shared documents across panels are scored once and cannot be treated as independent evidence. Tail statistics can be dominated by a few domains or short documents. Missing chunk scores are reported rather than imputed as clean.', '',
        'No claim that absence of a tail or secondary mode certifies a clean cluster. Joint scatterplots are exploratory evidence for subsequent candidate nomination, not an automatic extraction rule. Before deploying a cluster ranker, gather fresh cluster/domain-separated writing evidence and inspect low-ranked clusters.', '',
        f"Verification: {validation['prior_chunk_metrics_checked']} old chunk metrics reproduced; maximum distance error {validation['prior_chunk_max_error']:.3g}; all chunk sequences complete; {validation['writing_reviews_joined']} writing-review memberships joined; review domains excluded from GPT fitting. All scores finite. {validation['short_unique_documents']} unique documents have fewer than two chunks.", '',
        'FineWeb2 ita_Latn revision af9c13333eb981300149d5ca60a8e9d659b276b9, ODC-By1.0/Common Crawl terms. Gemma revision f9972ac22e696a105c482202646979e33e4b5a1e, Apache-2.0. No synthetic articles. manifest.json stores source/output/code hashes and inference settings; validation.json stores checks. Run commands and frozen selection rationale are in inputs/CLUSTER_SCORE_DISTRIBUTIONS.md.', '']
    (output / 'report.md').write_text('\n'.join(lines))
    # Offline, self-contained navigation to saved plots and exact source texts.
    nav = ''.join(f"<li><a href='{p.name}'>{html.escape(p.name)}</a></li>" for p in sorted(output.glob('*.png')))
    (output / 'index.html').write_text("<!doctype html><meta charset='utf-8'><title>Cluster score distributions</title><style>body{max-width:1200px;margin:30px auto;font:16px system-ui}img{max-width:100%}</style><h1>GPT and chunk-coherence cluster distributions</h1><p>Frozen exploratory panels; cluster review evidence is not purity. Full report: <a href='report.md'>report.md</a>.</p><ul>" + nav + '</ul>' + ''.join(f"<h2>{html.escape(p.stem)}</h2><img src='{p.name}'>" for p in sorted(output.glob('*.png'))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run', 'analyze'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output)
    elif args.command == 'run':
        run(args.output, args.device, args.batch_size, args.pilot)
    else:
        analyze(args.output)


if __name__ == '__main__':
    main()
