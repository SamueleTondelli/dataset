"""Archive representative text and export descriptive cluster annotations."""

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
from label_clusters import excerpt


SIGNALS = {'spam_like', 'mixed', 'content_bearing', 'boilerplate', 'uncertain'}


def save_rows(rows, path):
    pq.write_table(pa.Table.from_pylist(rows), path, compression='zstd')


def prepare(run, output):
    review = pq.read_table(run / 'review.parquet').to_pylist()
    clusters = pq.read_table(run / 'clusters.parquet').to_pylist()
    selected = []
    for cluster in clusters:
        group = [r for r in review if r['cluster'] == cluster['cluster']]
        chosen = {}
        for role in ('centroid', 'boundary'):
            row = next(r for r in group if r['review_role'] == role)
            chosen[row['sample_id']] = row
        remaining = [r for r in group if r['sample_id'] not in chosen]
        # Prefer another source for the random example, then retain saved order.
        sources = Counter(r['subset'] for r in chosen.values())
        remaining.sort(key=lambda r: sources[r['subset']])
        for row in remaining:
            chosen[row['sample_id']] = row
            if len(chosen) >= 3:
                break
        assert len(chosen) == 3
        for index, row in enumerate(chosen.values(), 1):
            selected.append({k: v for k, v in row.items() if k != 'embedding_text'} |
                            {'review_index': index, 'display_excerpt': excerpt(row['text'])})
    output.mkdir(parents=True, exist_ok=False)
    save_rows(selected, output / 'review_documents.parquet')
    manifest = {
        'status': 'in_progress', 'created_at': datetime.now(timezone.utc).isoformat(),
        'run': str(run), 'clusters': len(clusters), 'initial_documents_per_cluster': 3,
        'reviewer': 'Codex assistant; descriptive review of archived document excerpts',
        'sampling': 'Saved centroid, boundary (lowest membership), and random; prefer missing source for third document; deduplicate within cluster.',
        'excerpt': 'Whitespace normalized; full text if <=760 characters, otherwise first440 + middle170 + last150.',
        'scope': 'Descriptions and exploratory quality signals, not classifier labels or keep/drop decisions. Noise remains unreviewed. IDs are local to this frozen fit.',
        'input_checksums': {str(run / name): file_hash(run / name)
                            for name in ('review.parquet', 'clusters.parquet', 'assignments.parquet')},
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def show(output, start, end):
    manifest = json.loads((output / 'manifest.json').read_text())
    clusters = pq.read_table(Path(manifest['run']) / 'clusters.parquet').to_pylist()
    rows = pq.read_table(output / 'review_documents.parquet').to_pylist()
    for meta in clusters:
        cluster = meta['cluster']
        if not start <= cluster < end:
            continue
        print(f"\nCLUSTER {cluster} | {meta['documents']} docs | {meta['unique_hosts']} hosts")
        for row in rows:
            if row['cluster'] == cluster:
                print(f"[{row['review_index']}: {row['review_role']}, {row['subset']}] {row['url']}")
                print(row['display_excerpt'])


def extra(output, clusters):
    manifest = json.loads((output / 'manifest.json').read_text())
    path = output / 'review_documents.parquet'
    rows = pq.read_table(path).to_pylist()
    review = pq.read_table(Path(manifest['run']) / 'review.parquet').to_pylist()
    for cluster in clusters:
        seen = {r['sample_id'] for r in rows if r['cluster'] == cluster}
        choices = [r for r in review if r['cluster'] == cluster and r['sample_id'] not in seen][:2]
        for row in choices:
            index = 1 + max(r['review_index'] for r in rows if r['cluster'] == cluster)
            saved = {k: v for k, v in row.items() if k != 'embedding_text'} | {
                'review_index': index, 'display_excerpt': excerpt(row['text'])}
            rows.append(saved)
            print(f"\nCLUSTER {cluster} [{index}: {row['review_role']}] {row['url']}\n{saved['display_excerpt']}")
    save_rows(rows, path)


def save_batch(output, annotations):
    path = output / 'annotations.parquet'
    previous = pq.read_table(path).to_pylist() if path.exists() else []
    lookup = {r['cluster']: r for r in previous}
    for row in annotations:
        assert row['quality_signal'] in SIGNALS
        assert row['confidence'] in {'high', 'medium', 'low'}
        lookup[row['cluster']] = row
    save_rows([lookup[k] for k in sorted(lookup)], path)
    print(f'Saved {len(annotations)} annotations; {len(lookup)} total.')


def export(output):
    manifest = json.loads((output / 'manifest.json').read_text())
    for name, digest in manifest['input_checksums'].items():
        if file_hash(name) != digest:
            raise ValueError(f'Review input changed: {name}')
    run = Path(manifest['run'])
    catalog = {r['cluster']: r for r in pq.read_table(run / 'clusters.parquet').to_pylist()}
    annotations = pq.read_table(output / 'annotations.parquet').to_pylist()
    docs = pq.read_table(output / 'review_documents.parquet').to_pylist()
    assert {r['cluster'] for r in annotations} == catalog.keys()
    for row in annotations:
        row.update(catalog[row['cluster']])
        row['reviewed_sample_ids'] = [r['sample_id'] for r in docs if r['cluster'] == row['cluster']]
        row['reviewed_documents'] = len(row['reviewed_sample_ids'])
        assert row['reviewed_documents'] >= 3
    save_rows(annotations, output / 'cluster_labels.parquet')
    lookup = {r['cluster']: r for r in annotations}
    assigned = pq.read_table(run / 'assignments.parquet')
    for name, key, default in [('cluster_label', 'label', 'Unassigned'),
                               ('cluster_quality_signal', 'quality_signal', 'unreviewed')]:
        assigned = assigned.append_column(name, pa.array([lookup[c][key] if c >= 0 else default
                                                         for c in assigned['cluster'].to_pylist()]))
    assigned = assigned.replace_schema_metadata({b'label_scope': manifest['scope'].encode(),
                                                b'clustering_run': str(run).encode()})
    pq.write_table(assigned, output / 'labeled_assignments.parquet', compression='zstd')
    counts = Counter(r['quality_signal'] for r in annotations)
    masses = Counter()
    for row in annotations:
        masses[row['quality_signal']] += row['documents']
    lines = ['# Gemma cluster content and quality catalog', '', f"Frozen fit: `{run}`.", '',
             manifest['scope'], '',
             f"Reviewed {len(docs)} archived excerpts across {len(annotations)} clusters, including central, boundary and random examples. Full archived texts are retained in `review_documents.parquet` and the offline review page. Extra samples were read for ambiguous groups. Confidence describes the cluster description, not measured purity.", '',
             'Quality signals: `content_bearing` = useful coherent material; `spam_like` = sampled SEO/spun/promotional material; `mixed` = quality or genre varies; `boilerplate` = repetitive functional text; `uncertain` = insufficient evidence. Topic alone is not a rejection criterion.', '',
             '| Signal | Clusters | Member documents |', '|---|---:|---:|']
    for signal, count in sorted(counts.items()):
        lines.append(f'| {signal} | {count} | {masses[signal]} |')
    lines += ['', '| Cluster | Docs | Label | Signal | Confidence | Reviewed | Observation |',
              '|---:|---:|---|---|---|---:|---|']
    sections = []
    for row in annotations:
        lines.append(f"| {row['cluster']} | {row['documents']} | {row['label']} | {row['quality_signal']} | {row['confidence']} | {row['reviewed_documents']} | {row['note'].replace('|', '/')} |")
        pages = ''.join(f"<details><summary>{html.escape(d['review_role'])} · {html.escape(d['url'])}</summary><p>{html.escape(d['sample_id'])}</p><pre>{html.escape(d['text'])}</pre></details>"
                        for d in docs if d['cluster'] == row['cluster'])
        sections.append(f"<section id='c{row['cluster']}'><h2>{row['cluster']}: {html.escape(row['label'])}</h2><p>{row['documents']} documents · {row['quality_signal']} · {row['confidence']} descriptive confidence</p><p>{html.escape(row['note'])}</p>{pages}</section>")
    (output / 'catalog.md').write_text('\n'.join(lines) + '\n')
    nav = ' '.join(f"<a href='#c{r['cluster']}'>{r['cluster']}</a>" for r in annotations)
    (output / 'review.html').write_text("<!doctype html><meta charset='utf-8'><title>Gemma cluster review</title><style>body{max-width:1100px;margin:30px auto;padding:0 20px;font:16px system-ui}nav{line-height:2}nav a{padding:5px}section{border-top:1px solid #ddd;margin-top:30px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.5 system-ui}summary{overflow-wrap:anywhere;cursor:pointer;padding:10px}</style><h1>Gemma cluster review</h1><p>Descriptive annotations from archived text excerpts. Full sampled text is available below for follow-up. Signals are not per-document classifier labels or filtering decisions.</p><nav>" + nav + '</nav>' + ''.join(sections))
    shutil.copyfile(__file__, output / Path(__file__).name)
    manifest.update(status='completed', completed_at=datetime.now(timezone.utc).isoformat(),
                    labeled_clusters=len(annotations), reviewed_document_rows=len(docs),
                    reviewed_unique_documents=len({r['sample_id'] for r in docs}),
                    additional_review_clusters=[r['cluster'] for r in annotations if r['reviewed_documents'] > 3],
                    quality_signal_cluster_counts=dict(counts), quality_signal_document_counts=dict(masses))
    manifest['outputs'] = {p.name: file_hash(p) for p in output.iterdir() if p.is_file() and p.name != 'manifest.json'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: manifest[k] for k in ('labeled_clusters', 'reviewed_unique_documents', 'quality_signal_cluster_counts')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'show', 'extra', 'export'])
    parser.add_argument('--run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=10)
    parser.add_argument('--clusters', type=int, nargs='+', default=[])
    args = parser.parse_args()
    if args.action == 'prepare':
        if args.run is None:
            parser.error('prepare requires --run')
        prepare(args.run, args.output)
    elif args.action == 'show': show(args.output, args.start, args.end)
    elif args.action == 'extra': extra(args.output, args.clusters)
    else: export(args.output)
