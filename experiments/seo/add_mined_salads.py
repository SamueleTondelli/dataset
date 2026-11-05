"""Import text-reviewed mined salads into the canonical store, training domains only."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import uuid

from labeling_app import Store, utc
from mine_cluster_salads import (OUTPUT, LABELS, DOCUMENTS, REFERENCE,
    reference_domains, eligible_label, target_split)
from perturb_embeddings import digest, save, write
from train_gru import normalize
import pyarrow.parquet as pq


def validated_reviews(reviews, documents):
    lookup = {r['review_id']: r for r in documents}
    if len(reviews) != len({r['review_id'] for r in reviews}):
        raise ValueError('Duplicate review decisions')
    result = []
    for r in reviews:
        if r['review_id'] not in lookup or r['writing'] not in ['word_salad', 'coherent', 'legible_bad', 'uncertain']:
            raise ValueError('Invalid review identity or writing class')
        if not r['rationale'].strip():
            raise ValueError('Review must include writing evidence')
        if r['writing'] == 'word_salad':
            if r['review_scope'] != 'full_text':
                raise ValueError('Training additions require full archived text review')
            result.append(lookup[r['review_id']] | r)
    return result


def apply(output, workspace=None, reference=None):
    folder = output / 'label_import'
    if folder.exists():
        raise ValueError('Import already exists; do not apply twice')
    reviews_path = output / 'review_decisions.parquet'
    reviews = pq.read_table(reviews_path).to_pylist()
    documents = pq.read_table(output / 'review_documents.parquet').to_pylist()
    additions = validated_reviews(reviews, documents)
    if not additions:
        raise ValueError('No confirmed full-text-reviewed salads to import')
    scores = {r['sample_id']: r for r in pq.read_table(output / 'review_selection.parquet').to_pylist()}
    reference = reference_domains() if reference is None else reference
    store = Store(workspace or LABELS.parent)
    initial = {r['doc_id']: r for r in pq.read_table(output / 'labels_initial.parquet').to_pylist()}
    # Cross-domain exact-copy exclusion against known FFN held-out examples.
    if workspace is None:
        held_ids = [r['doc_id'] for r in pq.read_table(REFERENCE, columns=['doc_id', 'classifier_split']).to_pylist()
                    if r['classifier_split'] in ['validation', 'test']]
        held = pq.read_table(DOCUMENTS, columns=['text'], filters=[('doc_id', 'in', held_ids)]).to_pylist()
        held_hashes = {hashlib.sha256(normalize(r['text']).encode()).hexdigest() for r in held}
    else:
        held_hashes = set()
    retained, duplicates, seen = [], [], set()
    for r in additions:
        h = hashlib.sha256(normalize(r['text']).encode()).hexdigest()
        if h in held_hashes or h in seen:
            duplicates.append({'sample_id': r['sample_id'], 'reason': 'heldout_or_new_batch_exact_copy'})
            continue
        seen.add(h)
        retained.append(r | {'normalized_text_sha256': h})
    if not retained:
        raise ValueError('No distinct non-heldout additions remain')
    folder.mkdir(parents=True)
    shutil.copyfile(__file__, folder / Path(__file__).name)
    changes, examples = [], []
    with store.transaction():
        before = {r['doc_id']: r for r in pq.read_table(store.labels_path).to_pylist()}
        # Complete validation before creating any label events.
        for r in retained:
            key = r['doc_id']
            if key not in before or before[key]['sample_id'] != r['sample_id']:
                raise ValueError('Document/sample mismatch')
            if not eligible_label(before[key], reference):
                raise ValueError(f'Protected decision or heldout domain: {key}')
            for field in ['label', 'source', 'reviewer', 'annotation_id']:
                if before[key][field] != initial[key][field]:
                    raise ValueError(f'Label changed since mining began: {key}')
        shutil.copyfile(store.labels_path, folder / 'labels_before.parquet')
        for r in retained:
            key, scored = r['doc_id'], scores[r['sample_id']]
            note = (f"Cluster-guided mining v1; retained Gemma cluster {r['cluster']}; "
                f"full archived text reviewed by assistant. {r['rationale']} "
                f"GPT={scored['gpt_score']:.6f}; adjacent_chunk_distance={scored['chunk_distance']}; "
                f"review_decisions_sha256={digest(reviews_path)}; training-only, model-guided selection.")
            event = {'event_id': str(uuid.uuid4()), 'timestamp': utc(), 'kind': 'document',
                'target': key, 'decision': 'word_salad', 'label': 'word_salad', 'reviewer': 'assistant',
                'note': note, 'reviewed_ids': [key], 'rubric_sha256': store.rubric()[1],
                'data_fingerprint': store.manifest['fingerprint']}
            store.state['document', key] = event
            changes.append({'doc_id': key, 'sample_id': r['sample_id'], 'cluster': r['cluster'],
                'before_label': before[key]['label'], 'before_source': before[key]['source'],
                'label': 'word_salad', 'reviewer': 'assistant', 'classifier_split': 'train',
                'split_group': before[key]['split_group'], 'event_id': event['event_id'],
                'rationale': r['rationale'], 'gpt_score': scored['gpt_score'],
                'chunk_distance': scored['chunk_distance']})
            examples.append(r | scored | {'label': 'word_salad', 'reviewer': 'assistant',
                'classifier_split': 'train', 'label_note': note})
        # Preserve the UI's existing undo slot and unrelated scope decisions.
        store.persist()
        after = {r['doc_id']: r for r in pq.read_table(store.labels_path).to_pylist()}
        keys = {r['doc_id'] for r in retained}
        assert set(after) == set(before)
        for key in before:
            if key in keys:
                assert after[key]['label'] == 'word_salad' and after[key]['source'] == 'document'
                assert target_split(after[key], reference) == 'train'
                assert after[key]['reviewer'] == 'assistant'
            else:
                assert after[key] == before[key], key
        shutil.copyfile(store.labels_path, folder / 'labels_after.parquet')
    write(folder / 'added_labels.parquet', changes)
    write(folder / 'classifier_training_additions.parquet', examples)
    if duplicates:
        write(folder / 'duplicate_exclusions.parquet', duplicates)
    manifest = {'status': 'completed', 'created_at': utc(), 'labels_added': len(changes),
        'clusters': dict(Counter(r['cluster'] for r in changes)),
        'training_domains': len({r['split_group'] for r in changes}),
        'duplicate_exclusions': len(duplicates), 'all_additions_train_only': True,
        'unrelated_rows_unchanged': True, 'existing_document_domain_user_decisions_protected': True,
        'review_counts': dict(Counter(r['writing'] for r in reviews)),
        'review_source_sha256': digest(reviews_path),
        'rule': 'Only full-text assistant-confirmed word salads; no prediction-only labels. No FFN retraining or corpus filtering.',
        'outputs': {p.name: digest(p) for p in folder.iterdir() if p.is_file()}}
    save(folder / 'manifest.json', manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    apply(args.output)
