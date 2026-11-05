"""Import a user's exhaustive cluster review as individual regular labels."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import uuid

import pyarrow as pa
import pyarrow.parquet as pq

from embed_cluster import file_hash
from labeling_app import Store, utc


def reviewed_labels(cluster_ids, good_ids):
    if len(cluster_ids) != len(set(cluster_ids)):
        raise ValueError('Duplicate cluster document IDs')
    if len(good_ids) != len(set(good_ids)):
        raise ValueError('Duplicate good document IDs')
    if not cluster_ids or not set(good_ids) <= set(cluster_ids):
        raise ValueError('Empty cluster or good IDs outside reviewed cluster')
    good = set(good_ids)
    return {key: 'good_text' if key in good else 'word_salad' for key in cluster_ids}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cluster', type=Path, required=True)
    p.add_argument('--good-ids', type=Path, required=True)
    p.add_argument('--workspace', type=Path, default=Path('artifacts/seo-labeling/joint-100k'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    cluster = pq.read_table(a.cluster)
    ids = cluster['original_id'].to_pylist()
    good = [line.strip() for line in a.good_ids.read_text().splitlines() if line.strip()]
    decisions = reviewed_labels(ids, good)
    store = Store(a.workspace)
    for row in cluster.select(['original_id', 'sample_id']).to_pylist():
        if row['original_id'] not in store.pool or store.docs[row['original_id']]['sample_id'] != row['sample_id']:
            raise ValueError('Cluster row missing from label pool or inconsistent sample ID')
    a.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(a.cluster, a.output / 'reviewed_cluster.parquet')
    shutil.copyfile(a.good_ids, a.output / 'good_ids.txt')
    shutil.copyfile(__file__, a.output / Path(__file__).name)
    changes = []
    with store.transaction():
        shutil.copyfile(store.labels_path, a.output / 'labels_before.parquet')
        previous = {r['doc_id']: r for r in pq.read_table(store.labels_path).to_pylist()}
        rubric_hash = store.rubric()[1]
        for key, label in decisions.items():
            note = ('User exhaustively reviewed Gemma UMAP10 seed42 loan cluster 5; '
                    'IDs in loan_good_samples.txt are good_text; all other cluster members are word_salad. '
                    f'Cluster SHA256={file_hash(a.cluster)}; good-ID list SHA256={file_hash(a.good_ids)}.')
            event = {'event_id': str(uuid.uuid4()), 'timestamp': utc(), 'kind': 'document',
                     'target': key, 'decision': label, 'label': label, 'reviewer': 'user',
                     'note': note, 'reviewed_ids': [key], 'rubric_sha256': rubric_hash,
                     'data_fingerprint': store.manifest['fingerprint']}
            store.state['document', key] = event
            changes.append({'doc_id': key, 'sample_id': store.docs[key]['sample_id'],
                            'before_label': previous[key]['label'], 'before_source': previous[key]['source'],
                            'label': label, 'split': previous[key]['split'], 'event_id': event['event_id']})
        # This bulk import is recorded in the evidence snapshot, not the app's
        # single-document undo slot. Existing scope decisions are preserved.
        store.last_action = None
        store.persist()
        after = pq.read_table(store.labels_path)
        for row in after.to_pylist():
            if row['doc_id'] in decisions:
                assert row['label'] == decisions[row['doc_id']] and row['source'] == 'document'
            else:
                assert row == previous[row['doc_id']]
        shutil.copyfile(store.labels_path, a.output / 'labels_after.parquet')
    pq.write_table(pa.Table.from_pylist(changes), a.output / 'reviewed_labels.parquet', compression='zstd')
    manifest = {'status': 'completed', 'created_at': utc(), 'reviewer': 'user',
                'cluster': str(a.cluster), 'good_ids': str(a.good_ids),
                'reviewed_documents': len(changes), 'counts': dict(Counter(decisions.values())),
                'transitions': dict(Counter(f"{r['before_label']} -> {r['label']}" for r in changes)),
                'reserved_evaluation_labels': sum(r['split'] == 'evaluation' for r in changes),
                'rule': 'Individual user labels override earlier document/domain/cluster labels for these IDs only; saved evaluation split unchanged.',
                'input_checksums': {str(path): file_hash(path) for path in [a.cluster, a.good_ids]},
                'outputs': {path.name: file_hash(path) for path in a.output.iterdir() if path.is_file()}}
    (a.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__': main()
