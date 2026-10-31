"""Prepare archived-text review cards and export reviewed cluster annotations."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import shutil

import pyarrow as pa
import pyarrow.parquet as pq

from embed_cluster import file_hash


ROOT = Path('artifacts/seo-embeddings')
OUTPUT = ROOT / 'joint-100k-labels'
RUN = ROOT / 'joint-100k/joint/umap10_seed42_leaf50_10'


def excerpt(text):
    text = ' '.join(text.split())
    if len(text) <= 760:
        return text
    mid = len(text) // 2
    return text[:440] + ' [...] ' + text[mid:mid+170] + ' [...] ' + text[-150:]


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    review = pq.read_table(RUN / 'review.parquet').to_pylist()
    selected = []
    for cluster in range(188):
        group = [r for r in review if r['cluster'] == cluster]
        unique = {}
        for role in ('centroid', 'boundary'):
            row = next(r for r in group if r['review_role'] == role)
            unique[row['sample_id']] = row
        counts = Counter(r['subset'] for r in unique.values())
        remaining = [r for r in group if r['review_role'] == 'random' and r['sample_id'] not in unique]
        remaining.sort(key=lambda r: counts[r['subset']])
        for row in remaining:
            unique[row['sample_id']] = row
            if len(unique) == 3:
                break
        assert len(unique) == 3
        for index, row in enumerate(unique.values(), 1):
            selected.append({k: v for k, v in row.items() if k != 'embedding_text'} |
                            {'review_index': index, 'display_excerpt': excerpt(row['text'])})
    pq.write_table(pa.Table.from_pylist(selected), OUTPUT / 'review_documents.parquet', compression='zstd')
    shutil.copyfile(__file__, OUTPUT / Path(__file__).name)
    manifest = {'status': 'in_progress', 'created_at': datetime.now(timezone.utc).isoformat(),
                'run': str(RUN), 'clusters': 188, 'documents_per_cluster': 3,
                'reviewer': 'Codex assistant; descriptive annotation from archived document excerpts',
                'sampling': 'Existing centroid, lowest-membership boundary, and random review; prefer missing source for third document; deduplicate IDs.',
                'excerpt': 'Whitespace normalized; full text if <=760 characters, otherwise first440 + middle170 + last150 characters.',
                'limitations': ['Exploratory cluster descriptions, not exhaustive document labels or spam precision estimates.',
                                'Confidence concerns the descriptive label; no automatic rejection decisions.',
                                'Labels identify this frozen run only; cluster IDs do not transfer to other fits.'],
                'input_checksums': {str(p): file_hash(p) for p in [RUN/'review.parquet', RUN/'clusters.parquet', RUN/'assignments.parquet', ROOT/'joint-100k/manifest.json']}}
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


def show(start, end):
    docs = pq.read_table(OUTPUT / 'review_documents.parquet').to_pylist()
    catalog = {r['cluster']: r for r in pq.read_table(RUN/'clusters.parquet').to_pylist()}
    for cluster in range(start, end):
        meta = catalog[cluster]
        print(f"\nCLUSTER {cluster} | {meta['documents']} docs | {meta['unique_hosts']} hosts")
        for r in docs:
            if r['cluster'] == cluster:
                print(f"[{r['review_index']}: {r['review_role']}, {r['subset']}] {r['url']}")
                print(r['display_excerpt'])


def save_batch(rows):
    """Persist assistant-reviewed annotations; raw text remains in ignored artifacts."""
    path = OUTPUT / 'cluster_labels_draft.parquet'
    previous = pq.read_table(path).to_pylist() if path.exists() else []
    existing = {r['cluster']: r for r in previous}
    docs = pq.read_table(OUTPUT / 'review_documents.parquet').to_pylist()
    for row in rows:
        assert 0 <= row['cluster'] < 188
        assert row['quality_signal'] in ['spam_like', 'mixed', 'content_bearing', 'boilerplate', 'uncertain']
        assert row['confidence'] in ['high', 'medium', 'low']
        row['reviewed_sample_ids'] = [r['sample_id'] for r in docs if r['cluster'] == row['cluster']]
        row['reviewed_documents'] = len(row['reviewed_sample_ids'])
        existing[row['cluster']] = row
    pq.write_table(pa.Table.from_pylist([existing[k] for k in sorted(existing)]), path, compression='zstd')
    print(f'Saved {len(rows)} annotations; {len(existing)}/188 clusters covered.')


def extra(clusters):
    path = OUTPUT / 'review_documents.parquet'
    docs = pq.read_table(path).to_pylist()
    original = pq.read_table(RUN / 'review.parquet').to_pylist()
    seen = {r['sample_id'] for r in docs}
    for cluster in clusters:
        print(f'\nADDITIONAL CLUSTER {cluster}')
        choices = [r for r in original if r['cluster'] == cluster and r['review_role'] == 'random' and r['sample_id'] not in seen][:2]
        for row in choices:
            seen.add(row['sample_id'])
            index = 1 + max(r['review_index'] for r in docs if r['cluster'] == cluster)
            saved = {k:v for k,v in row.items() if k != 'embedding_text'} | {'review_index':index, 'display_excerpt':excerpt(row['text'])}
            docs.append(saved)
            print(row['url']); print(saved['display_excerpt'])
    pq.write_table(pa.Table.from_pylist(docs), path, compression='zstd')


def export():
    source_manifest = json.loads((OUTPUT/'manifest.json').read_text())
    for name, digest in source_manifest['input_checksums'].items():
        if file_hash(name) != digest:
            raise ValueError(f'Review input changed: {name}')
    labels = pq.read_table(OUTPUT / 'cluster_labels_draft.parquet').to_pylist()
    assert [r['cluster'] for r in labels] == list(range(188))
    catalogs = {r['cluster']: r for r in pq.read_table(RUN/'clusters.parquet').to_pylist()}
    composition = {r['cluster']: r for r in pq.read_table(ROOT/'joint-100k-inspection/source_composition.parquet').to_pylist()
                   if r['method'] == 'umap10_seed42_leaf50_10'}
    for row in labels:
        row.update(catalogs[row['cluster']])
        row.update(documents_A=composition[row['cluster']]['documents_A'], documents_B=composition[row['cluster']]['documents_B'])
    pq.write_table(pa.Table.from_pylist(labels), OUTPUT/'cluster_labels.parquet', compression='zstd')
    lookup = {r['cluster']: r for r in labels}
    assigned = pq.read_table(RUN/'assignments.parquet')
    assigned = assigned.append_column('cluster_label', pa.array([lookup[c]['label'] if c>=0 else 'Unassigned' for c in assigned['cluster'].to_pylist()]))
    assigned = assigned.append_column('cluster_quality_signal', pa.array([lookup[c]['quality_signal'] if c>=0 else 'unreviewed' for c in assigned['cluster'].to_pylist()]))
    assigned = assigned.replace_schema_metadata({b'label_scope': b'Exploratory descriptions of sampled cluster content; not per-document quality labels.',
                                                  b'clustering_run': str(RUN).encode(), b'annotation_method': b'Codex assistant review of archived text excerpts'})
    pq.write_table(assigned, OUTPUT/'labeled_assignments.parquet', compression='zstd')
    docs = pq.read_table(OUTPUT/'review_documents.parquet').to_pylist()
    counts = Counter(r['quality_signal'] for r in labels)
    lines = ['# Labels for the 188 joint UMAP10 clusters', '',
             'Frozen run: joint-100k / umap10_seed42_leaf50_10. At least three archived document excerpts per cluster were reviewed: representative, boundary and random (preferring source balance where available). Six mixed/unclear groups have two additional samples. Full sampled texts and IDs are retained in review_documents.parquet.', '',
             'These describe sampled content, not every member. Quality signals are exploratory observations, not keep/drop decisions. Confidence concerns the label, not spam precision. Unassigned documents remain unreviewed.', '',
             '| Cluster | Documents | Label | Signal | Confidence | Review observation |', '|---:|---:|---|---|---|---|']
    for row in labels:
        lines.append(f"| {row['cluster']} | {row['documents']} | {row['label']} | {row['quality_signal']} | {row['confidence']} | {row['note'].replace('|','/')} |")
    (OUTPUT/'catalog.md').write_text('\n'.join(lines)+'\n')
    # A small offline review page; content is escaped and source URLs are inert text.
    sections = []
    for row in labels:
        pages = ''.join(f"<details><summary>{html.escape(r['review_role'])} · {html.escape(r['subset'])} · {html.escape(r['sample_id'])}</summary><pre>{html.escape(r['display_excerpt']) if row['topic'] != 'adult_classifieds' else 'Adult-content category; consult the recorded sample IDs in the source corpus.'}</pre></details>" for r in docs if r['cluster']==row['cluster'])
        sections.append(f"<section id='c{row['cluster']}'><h2>{row['cluster']}: {html.escape(row['label'])}</h2><p>{row['documents']} documents · {html.escape(row['quality_signal'])} · {html.escape(row['confidence'])} label confidence</p><p>{html.escape(row['note'])}</p>{pages}</section>")
    navigation = ' '.join(f"<a href='#c{r['cluster']}'>{r['cluster']}</a>" for r in labels)
    (OUTPUT/'review.html').write_text("<!doctype html><meta charset='utf-8'><title>188 cluster labels</title><style>body{max-width:1100px;margin:30px auto;padding:0 20px;font:16px system-ui;color:#222}nav{line-height:2}nav a{padding:4px}section{border-top:1px solid #ddd;margin-top:30px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.5 system-ui}summary{cursor:pointer;overflow-wrap:anywhere;padding:10px}</style><h1>188 UMAP10 clusters</h1><p>Descriptive labels from at least three archived document excerpts each. Quality signals are provisional; no automatic filtering. Expand a sample to read the review excerpt; source IDs and archived texts are retained in the evidence dataset.</p><nav>"+navigation+'</nav>'+''.join(sections))
    manifest = json.loads((OUTPUT/'manifest.json').read_text())
    manifest['initial_documents_per_cluster'] = manifest.pop('documents_per_cluster', 3)
    manifest['additional_review_clusters'] = sorted(r['cluster'] for r in labels if r['reviewed_documents'] > 3)
    manifest.update(status='completed', completed_at=datetime.now(timezone.utc).isoformat(), labeled_clusters=188,
                    reviewed_unique_documents=len({r['sample_id'] for r in docs}), quality_signal_cluster_counts=dict(counts))
    shutil.copyfile(__file__, OUTPUT/Path(__file__).name)
    manifest['outputs'] = {p.name:file_hash(p) for p in OUTPUT.iterdir() if p.is_file() and p.name!='manifest.json'}
    (OUTPUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'clusters':188,'quality_signal_cluster_counts':dict(counts)},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare','show','extra','export'])
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=10)
    parser.add_argument('--clusters', nargs='+', type=int)
    args = parser.parse_args()
    if args.action == 'prepare': prepare()
    elif args.action == 'show': show(args.start,args.end)
    elif args.action == 'extra': extra(args.clusters or [])
    else: export()
