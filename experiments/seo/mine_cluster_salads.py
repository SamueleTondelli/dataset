"""A small, auditable cluster nomination and individually reviewed label pipeline."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil

from perturb_embeddings import ROOT, tokenizer, digest, save, write
from chunk_coherence import fixed_chunks
from profile_cluster_coherence import (GPT, DOCUMENTS, PRIOR, OLD_CHUNKS,
    archive_code, run, adjacent_stats, summary)
import numpy as np
import pyarrow.parquet as pq

OUTPUT = ROOT / 'artifacts/seo-filtering/cluster-salad-mining-v1'
PREVIOUS = ROOT / 'artifacts/seo-filtering/cluster-gpt-coherence-v1'
UNIVERSE = ROOT / 'artifacts/seo-filtering/gemma2-cluster-distributions-v1/member_scores.parquet'
HINTS = ROOT / 'artifacts/seo-filtering/ffn-gemma2-v1-report/full_cluster_reference_hints.parquet'
LABELS = ROOT / 'artifacts/seo-labeling/joint-100k/labels.parquet'
REFERENCE = ROOT / 'artifacts/seo-classifier/ffn-gemma2-v1/labeled_embeddings.parquet'


def order(value):
    return hashlib.sha256(f'20261104:{value}'.encode()).digest()


def reference_domains():
    result = {}
    for r in pq.read_table(REFERENCE, columns=['split_group', 'classifier_split']).to_pylist():
        assert result.setdefault(r['split_group'], r['classifier_split']) == r['classifier_split']
    return result


def target_split(row, reference):
    if row['split'] == 'evaluation':
        return 'reserved_evaluation'
    fold = int.from_bytes(hashlib.sha256(f"42:{row['split_group']}".encode()).digest()[:8], 'big') % 5
    return reference.get(row['split_group'], 'test' if fold == 0 else 'validation' if fold == 1 else 'train')


def eligible_label(row, reference):
    return (target_split(row, reference) == 'train' and row['label'] != 'word_salad'
        and row['source'] not in ['document', 'domain'] and row['reviewer'] != 'user')


def universe():
    groups = defaultdict(list)
    for r in pq.read_table(UNIVERSE).to_pylist():
        if r['cluster'] >= 0:
            groups[r['cluster']].append(r['sample_id'])
    return groups


def collect(phase):
    """Collect the same O(n) full-document adjacent score as the distribution pilot."""
    m = json.loads((phase / 'manifest.json').read_text())
    assert m['status'] == 'scored'
    gpt = {r['sample_id']: r for r in pq.read_table(phase / 'gpt_scores.parquet').to_pylist()}
    coverage = {r['sample_id']: r for r in pq.read_table(phase / 'coverage.parquet').to_pylist()}
    vectors = defaultdict(list)
    for p in sorted((phase / 'embeddings').glob('*.parquet')):
        assert digest(p) == m['embedding_shards'][p.name]
        for r in pq.read_table(p).to_pylist():
            vectors[r['sample_id']].append((r['chunk_index'],
                np.asarray(r['embedding_project'], dtype=np.float32),
                np.asarray(r['embedding_content'], dtype=np.float32)))
    rows = []
    for sample in gpt:
        vv = sorted(vectors.get(sample, []), key=lambda r: r[0])
        assert [r[0] for r in vv] == list(range(coverage[sample]['chunks']))
        project, _ = adjacent_stats([r[1] for r in vv])
        content, _ = adjacent_stats([r[2] for r in vv])
        rows.append(gpt[sample] | coverage[sample] | {'chunk_distance': project['distance'],
            'chunk_distance_content': content['distance'], 'chunk_q90_distance': project['q90_distance']})
    write(phase / 'document_scores.parquet', rows)
    m['status'] = 'completed'
    m['outputs']['document_scores.parquet'] = digest(phase / 'document_scores.parquet')
    save(phase / 'manifest.json', m)
    return rows


def score(output, phase_name, wanted, device):
    """Reuse scores across phases; inference and its resume checks use the prior pipeline."""
    phase = output / phase_name
    wanted = set(wanted)
    cache = {r['sample_id']: r for r in pq.read_table(PREVIOUS / 'document_scores.parquet').to_pylist()}
    if phase_name != 'screen':
        cache.update({r['sample_id']: r for r in pq.read_table(output / 'screen_scores.parquet').to_pylist()})
    missing = wanted - cache.keys()
    if missing:
        if not phase.exists():
            # Keep a few cached GPT documents in the new phase for parity checks.
            check_ids = sorted(wanted & cache.keys())[:3]
            if not check_ids:
                check_ids = sorted(cache)[:3]
            selected = sorted(missing | set(check_ids))
            docs = pq.read_table(DOCUMENTS,
                columns=['sample_id', 'text', 'url', 'domain', 'split_group'],
                filters=[('sample_id', 'in', selected)]).to_pylist()
            assert len(docs) == len(selected)
            train = pq.read_table(GPT / 'training_documents.parquet', columns=['sample_id', 'split_group']).to_pylist()
            fit_ids, fit_domains = {r['sample_id'] for r in train}, {r['split_group'] for r in train}
            tok = tokenizer()
            chunks, coverage = [], []
            for i, doc in enumerate(sorted(docs, key=lambda r: r['sample_id'])):
                doc.update(gpt_fitting_document=doc['sample_id'] in fit_ids,
                    gpt_fitting_domain=doc['split_group'] in fit_domains,
                    text_sha256=hashlib.sha256(doc['text'].encode()).hexdigest())
                cc, total, tail = fixed_chunks(' '.join(doc['text'].split()), tok, 128)
                coverage.append({'sample_id': doc['sample_id'], 'content_tokens': total,
                    'chunks': len(cc), 'discarded_tail_tokens': tail})
                chunks.extend({'sample_id': doc['sample_id'], 'chunk_index': j,
                    'chunk_id': f"{doc['sample_id']}:{j:06}", **c} for j, c in enumerate(cc))
                if i % 500 == 0:
                    print(f'{phase_name}: prepared {i}/{len(docs)}; {len(chunks)} chunks', flush=True)
            phase.mkdir(parents=True)
            (phase / 'inputs').mkdir()
            cached_gpt = [{'sample_id': s, 'gpt_score': cache[s]['gpt_score'],
                'gpt_loss_good': cache[s]['gpt_loss_good'], 'gpt_loss_salad': cache[s]['gpt_loss_salad'],
                'gpt_tokens': cache[s]['gpt_tokens'], 'origin': 'cached'} for s in check_ids]
            for name, rows in [('documents', docs), ('chunks', chunks), ('coverage', coverage),
                ('memberships', [{'sample_id': s} for s in selected]), ('cached_gpt_scores', cached_gpt)]:
                write(phase / f'{name}.parquet', rows)
            archive_code(phase)
            for name in ['mine_cluster_salads.py', 'MINE_SALADS.md', 'test_mine_cluster_salads.py']:
                shutil.copyfile(Path(__file__).with_name(name), phase / 'inputs' / name)
            prior = json.loads((PREVIOUS / 'manifest.json').read_text())
            model_inputs = {p: h for p, h in prior['inputs'].items() if str(GPT) in p}
            manifest = {'status': 'prepared', 'seed': 20261104, 'phase': phase_name,
                'chunk_rows': len(chunks), 'unique_documents': len(docs), 'inputs': model_inputs,
                'code': {str(p.relative_to(phase)): digest(p) for p in (phase / 'inputs').iterdir()},
                'outputs': {p.name: digest(p) for p in phase.glob('*.parquet')},
                'cached_score_source_sha256': digest(PREVIOUS / 'document_scores.parquet'),
                'provenance': prior['provenance']}
            save(phase / 'manifest.json', manifest)
        manifest = json.loads((phase / 'manifest.json').read_text())
        if manifest['status'] != 'completed':
            run(phase, device, 64, False)
            fresh = collect(phase)
        else:
            assert digest(phase / 'document_scores.parquet') == manifest['outputs']['document_scores.parquet']
            fresh = pq.read_table(phase / 'document_scores.parquet').to_pylist()
        cache.update({r['sample_id']: r for r in fresh})
    assert wanted <= cache.keys()
    result = [cache[s] for s in sorted(wanted)]
    write(output / f'{phase_name}_scores.parquet', result)
    return result


def screen(output, device):
    output.mkdir(parents=True, exist_ok=True)
    if not (output / 'labels_initial.parquet').exists():
        shutil.copyfile(LABELS, output / 'labels_initial.parquet')
        shutil.copyfile(Path(__file__).with_name('MINE_SALADS.md'), output / 'design.md')
    groups = universe()
    selected = [{'sample_id': s, 'cluster': c} for c, ids in sorted(groups.items())
                for s in sorted(ids, key=order)[:32]]
    write(output / 'screen_memberships.parquet', selected)
    scores = {r['sample_id']: r for r in score(output, 'screen', [r['sample_id'] for r in selected], device)}
    hints = {r['cluster']: r['dominant_pilot_description'] for r in pq.read_table(HINTS).to_pylist()}
    known = {r['cluster'] for r in pq.read_table(PRIOR / 'cluster_profiles.parquet').to_pylist()}
    profiles = []
    for c, ids in sorted(groups.items()):
        rr = [scores[r['sample_id']] for r in selected if r['cluster'] == c]
        eligible = [r for r in rr if r['chunk_distance'] is not None]
        profiles.append({'cluster': c, 'members': len(ids), 'screen_documents': len(rr),
            'eligible': len(eligible), 'known_profiled_cluster': c in known, 'hint': hints.get(c),
            'gpt_median': summary([r['gpt_score'] for r in rr])['median'],
            'gpt_q90': summary([r['gpt_score'] for r in rr])['q90'],
            'chunk_median': summary([r['chunk_distance'] for r in eligible])['median'],
            'chunk_q90': summary([r['chunk_distance'] for r in eligible])['q90'],
            'median_chunks': summary([r['chunks'] for r in rr])['median']})
    candidates = defaultdict(list)
    for metric in ['gpt_q90', 'chunk_q90']:
        ranking = sorted([r for r in profiles if not r['known_profiled_cluster'] and r[metric] is not None],
                         key=lambda r: (-r[metric], r['cluster']))
        for rank, row in enumerate(ranking, 1):
            row[metric + '_rank'] = rank
            if rank <= 6:
                candidates[row['cluster']].append(metric)
    for r in profiles:
        r['candidate'] = r['cluster'] in candidates
        r['nomination'] = ','.join(candidates[r['cluster']])
        r.setdefault('gpt_q90_rank', None)
        r.setdefault('chunk_q90_rank', None)
    write(output / 'cluster_ranking.parquet', profiles)
    print(json.dumps([r for r in profiles if r['candidate']], indent=2), flush=True)


def expand(output, device):
    candidates = [r for r in pq.read_table(output / 'cluster_ranking.parquet').to_pylist() if r['candidate']]
    groups = universe()
    selected = [{'sample_id': s, 'cluster': r['cluster']} for r in candidates
                for s in sorted(groups[r['cluster']], key=order)[:600]]
    scores = {r['sample_id']: r for r in score(output, 'expanded', [r['sample_id'] for r in selected], device)}
    labels = {r['sample_id']: r for r in pq.read_table(output / 'labels_initial.parquet').to_pylist()}
    reference = reference_domains()
    train = pq.read_table(GPT / 'training_documents.parquet', columns=['sample_id', 'split_group']).to_pylist()
    fit_ids, fit_domains = {r['sample_id'] for r in train}, {r['split_group'] for r in train}
    rows = []
    for member in selected:
        r = scores[member['sample_id']] | member
        label = labels[r['sample_id']]
        r.update({k: label[k] for k in ['doc_id', 'domain', 'split_group', 'split', 'label', 'source', 'reviewer']})
        r['target_split'] = target_split(label, reference)
        r['eligible_addition'] = eligible_label(label, reference)
        r['gpt_fitting_document'] = r['sample_id'] in fit_ids
        r['gpt_fitting_domain'] = r['split_group'] in fit_domains
        rows.append(r)
    for c in {r['cluster'] for r in rows}:
        rr = [r for r in rows if r['cluster'] == c]
        for metric in ['gpt_score', 'chunk_distance']:
            values = np.array([r[metric] for r in rr if r[metric] is not None])
            for r in rr:
                r[metric + '_percentile'] = (float((np.sum(values < r[metric]) + .5 * np.sum(values == r[metric])) / len(values))
                    if r[metric] is not None and len(values) else None)
    write(output / 'candidate_members.parquet', rows)
    print(json.dumps({'clusters': [r['cluster'] for r in candidates], 'members_scored': len(rows),
        'eligible_additions': sum(r['eligible_addition'] for r in rows),
        'target_splits': dict(Counter(r['target_split'] for r in rows))}), flush=True)


def review_queue(output):
    rows = pq.read_table(output / 'candidate_members.parquet').to_pylist()
    chosen = {}
    for c in sorted({r['cluster'] for r in rows}):
        eligible = [r for r in rows if r['cluster'] == c and r['eligible_addition']]
        seen_domains = set()
        for metric in ['gpt_score', 'chunk_distance']:
            for r in sorted([r for r in eligible if r[metric] is not None], key=lambda r: (-r[metric], r['sample_id'])):
                if r['sample_id'] in chosen or r['split_group'] in seen_domains:
                    continue
                chosen[r['sample_id']] = r | {'review_lane': metric}
                seen_domains.add(r['split_group'])
                if sum(x['cluster'] == c and x['review_lane'] == metric for x in chosen.values()) >= 5:
                    break
        # Two deterministic lower/middle controls, retaining the same training boundary.
        controls = [r for r in eligible if r['sample_id'] not in chosen and r['split_group'] not in seen_domains
                    and r['gpt_score_percentile'] <= .65 and
                    (r['chunk_distance_percentile'] is None or r['chunk_distance_percentile'] <= .65)]
        for r in sorted(controls, key=lambda r: order(r['sample_id']))[:2]:
            chosen[r['sample_id']] = r | {'review_lane': 'control'}
    docs = {r['sample_id']: r for r in pq.read_table(DOCUMENTS, columns=['sample_id', 'text', 'url'],
        filters=[('sample_id', 'in', list(chosen))]).to_pylist()}
    selected = []
    # Hide score and lane during text review; retain them in a separate evidence table.
    for i, r in enumerate(sorted(chosen.values(), key=lambda r: (r['cluster'], order(r['sample_id'])))):
        selected.append({'review_id': i, 'sample_id': r['sample_id'], 'doc_id': r['doc_id'],
            'cluster': r['cluster'], 'text': docs[r['sample_id']]['text'], 'url': docs[r['sample_id']]['url']})
    write(output / 'review_documents.parquet', selected)
    write(output / 'review_selection.parquet', list(chosen.values()))
    print(json.dumps({'review_documents': len(selected), 'clusters': dict(Counter(r['cluster'] for r in selected))}), flush=True)


def show(output, start, end, full):
    for r in pq.read_table(output / 'review_documents.parquet').to_pylist():
        if start <= r['review_id'] < end:
            text = ' '.join(r['text'].split())
            if not full and len(text) > 1500:
                middle = len(text) // 2
                text = text[:900] + ' [...] ' + text[middle-150:middle+150] + ' [...] ' + text[-300:]
            print(f"\nREVIEW {r['review_id']} | CLUSTER {r['cluster']} | {r['url']}\n{text}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['screen', 'expand', 'queue', 'show'])
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--device', default='cuda')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--end', type=int, default=10)
    p.add_argument('--full', action='store_true')
    a = p.parse_args()
    if a.command == 'screen': screen(a.output, a.device)
    elif a.command == 'expand': expand(a.output, a.device)
    elif a.command == 'queue': review_queue(a.output)
    else: show(a.output, a.start, a.end, a.full)


if __name__ == '__main__':
    main()
