"""Audit loss-ranked SEO candidate windows without assigning quality labels."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('artifacts/seo-samples/top_50000_delta.parquet'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/seo-audit'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    table = pq.read_table(args.input)
    rows = table.to_pylist()
    if not rows:
        parser.error('input must contain at least one row')
    with args.input.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    report = {
        'input': str(args.input), 'source_sha256': digest,
        'rows': len(rows), 'columns': table.column_names,
        'review_seed': args.seed,
        'has_document_ids_or_urls': any(name in table.column_names for name in ('id', 'doc_id', 'document_id', 'url')),
        'source_metadata': {k.decode(): json.loads(v) for k, v in (table.schema.metadata or {}).items() if k in (b'audit', b'export')},
    }
    for key in ('split', 'source', 'source_end', 'target_tokens', 'crosses_source_boundary'):
        report[key] = dict(Counter(str(row[key]) for row in rows))
    for key in ('delta', 'old_loss', 'sanitized_loss'):
        report[key + '_quantiles'] = {
            str(q): float(np.quantile([row[key] for row in rows], q))
            for q in (0, .1, .5, .9, 1)
        }
    lengths = [len(row['text']) for row in rows]
    report['character_length_quantiles'] = {
        str(q): float(np.quantile(lengths, q)) for q in (0, .1, .5, .9, 1)
    }
    report['unique_exact_texts'] = len({hashlib.sha256(row['text'].encode()).digest() for row in rows})
    report['unique_whitespace_case_normalized_texts'] = len({
        hashlib.sha256(' '.join(row['text'].lower().split()).encode()).digest() for row in rows
    })
    report['delta_matches_definition'] = all(
        abs(row['old_loss'] - row['sanitized_loss'] - row['delta']) < 1e-6 for row in rows
    )
    ordered = sorted(rows, key=lambda row: (row['split'], row['start_token']))
    adjacent = overlaps = 0
    runs = []
    run = 1
    for a, b in zip(ordered, ordered[1:]):
        same_split = a['split'] == b['split']
        end = a['start_token'] + a['target_tokens']
        overlaps += same_split and end > b['start_token']
        if same_split and end == b['start_token']:
            adjacent += 1
            run += 1
        else:
            runs.append(run)
            run = 1
    runs.append(run)
    report.update({
        'adjacent_selected_window_pairs': adjacent,
        'overlapping_selected_window_pairs': overlaps,
        'contiguous_selected_runs': len(runs),
        'longest_contiguous_run_windows': max(runs),
        'windows_in_multiblock_runs': sum(n for n in runs if n > 1),
        'windows_with_document_boundary_marker': sum(
            bool(re.search(r'<(?:EOS|BOS)>', row['text'])) for row in rows
        ),
        'windows_with_finance_keywords': sum(
            bool(re.search(r'\b(?:prestiti?|finanziament\w*|mutu[oi]|cession[ei])\b', row['text'], flags=re.I))
            for row in rows
        ),
        'interpretation': [
            'Finance keywords indicate topic coverage, not an SEO label.',
            'Contiguous token windows need not belong to the same document.',
            'crosses_source_boundary describes source types, not document boundaries.',
            'Exact text uniqueness does not establish template or semantic diversity.',
            'Loss delta is a selection signal, not a ground-truth quality label.',
        ],
    })
    indices = sorted(np.random.default_rng(args.seed).choice(len(rows), size=min(40, len(rows)), replace=False).tolist())
    report['review_sample_rows'] = len(indices)
    args.output.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.take(indices), args.output / 'review_sample.parquet', compression='zstd')
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('source_metadata', 'columns', 'interpretation')}, indent=2))


if __name__ == '__main__':
    main()
