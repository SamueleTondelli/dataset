"""Compare a joint A+B fit against the independent 50k fits on identical IDs."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import pickle
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from embed_cluster import file_hash
from refine_clusters import match_clusters, stability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('artifacts/seo-embeddings'))
    parser.add_argument('--joint', type=Path, default=Path('artifacts/seo-embeddings/joint-100k'))
    parser.add_argument('--embeddings', type=Path, default=Path('artifacts/seo-embeddings/replication-embeddings-v2/embeddings.parquet'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot', action='store_true', help='fit a separate 2D display; clustering remains in PCA67 / UMAP10')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    table = pq.read_table(args.embeddings, columns=['sample_id', 'subset', 'url', 'text', 'upstream_shard', 'embedding'])
    ids = table['sample_id'].to_pylist()
    assert len(ids) == len(set(ids)) == 100_000
    sources = np.asarray(table['subset'].to_pylist())
    assert Counter(sources) == {'A': 50_000, 'B': 50_000}
    shards = np.asarray(table['upstream_shard'].to_pylist())
    paths = [args.embeddings, args.embeddings.parent / 'manifest.json', args.joint / 'manifest.json']
    old_labels = {}
    for source in ('A', 'B'):
        lookup = {sample_id: i for i, sample_id in enumerate(np.asarray(ids)[sources == source])}
        for method in ('pca67_leaf20_5', 'umap10_seed42_leaf50_10'):
            path = args.root / f'replication-analysis-{source}/{source}/{method}/assignments.parquet'
            old = pq.read_table(path)
            assert set(old['sample_id'].to_pylist()) == lookup.keys()
            labels = np.full(len(lookup), -2, dtype=int)
            for sample_id, label in zip(old['sample_id'].to_pylist(), old['cluster'].to_pylist()):
                labels[lookup[sample_id]] = label
            assert np.all(labels >= -1)
            old_labels[source, method] = labels
            paths.append(path)
    families = {
        'A': {18: 'sports', 28: 'privacy_terms', 32: 'mixed_commerce_brand', 36: 'recipes',
              42: 'older_2016_pharma', 43: 'newer_pharma_spam', 44: 'bilingual_pharma'},
        'B': {16: 'sports', 27: 'privacy_terms', 34: 'recipes', 37: 'bilingual_pharma',
              38: 'prostate_query_candidates', 39: 'newer_pharma_spam'},
    }
    composition, overlaps, matches, changes, nominations, review = [], [], [], [], [], []
    labels_by_method = {}
    rng = np.random.default_rng(20261029)
    for method in ('pca67_leaf20_5', 'umap10_seed42_leaf50_10', 'umap10_seed43_leaf50_10'):
        path = args.joint / 'joint' / method / 'assignments.parquet'
        assigned = pq.read_table(path)
        assert assigned['sample_id'].to_pylist() == ids
        labels = assigned['cluster'].to_numpy()
        labels_by_method[method] = labels
        paths.append(path)
        catalogs = pq.read_table(path.parent / 'clusters.parquet').to_pylist()
        paths.append(path.parent / 'clusters.parquet')
        for cluster in catalogs:
            inside = labels == cluster['cluster']
            counts = Counter(sources[inside]); shard_counts = Counter(shards[inside])
            composition.append({'method': method, **cluster, 'documents_A': counts['A'], 'documents_B': counts['B'],
                                'minority_source_fraction': min(counts['A'], counts['B']) / int(inside.sum()),
                                'upstream_files': len(shard_counts), 'largest_upstream_file_fraction': max(shard_counts.values()) / int(inside.sum())})
        reference_method = 'pca67_leaf20_5' if method.startswith('pca') else 'umap10_seed42_leaf50_10'
        nominated = set()
        if method.startswith('pca'):
            # Additional joint groups nominated after reading the saved seven-role review.
            nominated.update([0, 10, 30, 44, 47, 48, 49, 60, 63, 69, 70])
        for source in ('A', 'B'):
            mask = sources == source
            local = labels[mask]
            old = old_labels[source, reference_method]
            metrics, _ = stability(old, local)
            changes.append({'source': source, 'reference_method': reference_method, 'joint_method': method, **metrics})
            for match in match_clusters(old, local):
                matches.append({'source': source, 'reference_method': reference_method, 'joint_method': method, **match})
            counts = Counter(zip(old.tolist(), local.tolist()))
            old_sizes, local_sizes, joint_sizes = Counter(old), Counter(local), Counter(labels)
            for (a, b), count in counts.items():
                overlaps.append({'source': source, 'reference_method': reference_method, 'joint_method': method,
                                 'reference_cluster': int(a), 'joint_cluster': int(b), 'overlap': count,
                                 'reference_size': old_sizes[a], 'joint_size_in_source': local_sizes[b], 'joint_size_total': joint_sizes[b]})
            # Follow the same reviewed PCA families into every joint method by exact membership.
            old_pca = old_labels[source, 'pca67_leaf20_5']
            for family, theme in families[source].items():
                inside = old_pca == family
                counts = Counter(local[inside]); n = int(inside.sum())
                non_noise = sorted(((b, k) for b, k in counts.items() if b >= 0), key=lambda item: (-item[1], item[0]))
                for rank, (b, k) in enumerate(non_noise[:3], 1):
                    nominations.append({'source': source, 'reference_pca_cluster': family, 'provisional_theme': theme,
                                        'joint_method': method, 'joint_cluster': int(b), 'rank': rank,
                                        'reference_documents': n, 'overlap': k, 'reference_recovered_fraction': k/n,
                                        'reference_noise_fraction': counts[-1]/n,
                                        'joint_documents': joint_sizes[b], 'joint_documents_in_source': local_sizes[b]})
                    if rank == 1: nominated.add(int(b))
        if 'seed43' not in method:
            for cluster in sorted(nominated):
                for source in ('A', 'B'):
                    indices = np.flatnonzero((labels == cluster) & (sources == source))
                    for index in rng.choice(indices, min(4, len(indices)), replace=False):
                        row = table.slice(int(index), 1).drop(['embedding']).to_pylist()[0]
                        original_position = int(np.flatnonzero(sources == source).searchsorted(index))
                        row.update(joint_method=method, joint_cluster=cluster, review_role='random_stratified_by_source',
                                   independent_pca_cluster=int(old_labels[source, 'pca67_leaf20_5'][original_position]),
                                   independent_umap_cluster=int(old_labels[source, 'umap10_seed42_leaf50_10'][original_position]))
                        review.append(row)
    outputs = {'source_composition': composition, 'membership_overlaps': overlaps, 'best_matches': matches,
               'partition_changes': changes, 'family_tracking': nominations, 'stratified_review': review}
    for name, rows in outputs.items():
        pq.write_table(pa.Table.from_pylist(rows), args.output / f'{name}.parquet', compression='zstd')
    if args.plot:
        os.environ.setdefault('NUMBA_CACHE_DIR', str(Path('artifacts/.cache/numba').resolve()))
        os.environ.setdefault('MPLCONFIGDIR', str(Path('artifacts/.cache/matplotlib').resolve()))
        os.environ.setdefault('NUMBA_NUM_THREADS', '4')
        from umap import UMAP
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        x = table['embedding'].combine_chunks().values.to_numpy().reshape(len(table), -1).copy()
        path = args.joint / 'joint/umap_seed42.pkl'
        with path.open('rb') as stream:
            previous = pickle.load(stream)
        paths.append(path)
        print('Fitting joint 2D display using the saved seed-42 nearest-neighbor graph...', flush=True)
        display = UMAP(n_components=2, n_neighbors=30, min_dist=.1, metric='cosine', random_state=42, n_jobs=1,
                       precomputed_knn=(previous._knn_indices, previous._knn_dists, previous._knn_search_index)).fit(x)
        xy = display.embedding_
        pq.write_table(pa.table({'sample_id': table['sample_id'], 'subset': table['subset'], 'umap_x': xy[:, 0], 'umap_y': xy[:, 1],
                                 'pca_cluster': labels_by_method['pca67_leaf20_5'],
                                 'umap_cluster': labels_by_method['umap10_seed42_leaf50_10']}), args.output / 'display_points.parquet', compression='zstd')
        del previous
        with (args.output / 'umap_display.pkl').open('wb') as stream: pickle.dump(display, stream, protocol=pickle.HIGHEST_PROTOCOL)
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), constrained_layout=True)
        order = rng.permutation(len(x))
        axes[0].scatter(*xy[order].T, c=np.where(sources[order] == 'A', '#3182bd', '#e6550d'), s=1, alpha=.35, linewidths=0, rasterized=True)
        axes[0].set_title('Original source subsets: A blue / B orange')
        for axis, method in zip(axes[1:], ('pca67_leaf20_5', 'umap10_seed42_leaf50_10')):
            labels = labels_by_method[method]; noise = labels < 0
            axis.scatter(*xy[noise].T, color='#d4d8dd', s=1, alpha=.25, linewidths=0, rasterized=True)
            for label in sorted(set(labels) - {-1}):
                axis.scatter(*xy[labels == label].T, color=plt.get_cmap('turbo')((int(label)*.61803398875)%1), s=2, alpha=.7, linewidths=0, rasterized=True)
            axis.set_title(f'{method}\n{len(set(labels)-{-1})} clusters / {(labels>=0).mean():.1%} assigned')
        for axis in axes: axis.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2')
        fig.suptitle('Joint clustering of two 50k FineWeb2 samples', fontweight='bold')
        fig.supxlabel('Shared 2D UMAP is display only; clustering uses PCA67 or UMAP10. Colors identify local groups, not quality.', fontsize=9)
        fig.savefig(args.output / 'joint_clustering.png', dpi=180, facecolor='white'); plt.close(fig)
    summary = {}
    for method in labels_by_method:
        rows = [r for r in composition if r['method'] == method]
        assigned = sum(r['documents'] for r in rows)
        summary[method] = {'clusters': len(rows), 'assigned': assigned,
                           'clusters_with_both_sources': sum(r['documents_A'] > 0 and r['documents_B'] > 0 for r in rows),
                           'assigned_mass_in_clusters_with_20_to_80_percent_source_mix': sum(r['documents'] for r in rows if r['minority_source_fraction'] >= .2)/assigned,
                           'clusters_over_90_percent_one_source': sum(r['minority_source_fraction'] < .1 for r in rows)}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    shutil.copyfile(__file__, args.output / Path(__file__).name)
    manifest = {'input_checksums': {str(p): file_hash(p) for p in paths},
                'outputs': {p.name: file_hash(p) for p in args.output.iterdir() if p.is_file()},
                'notes': ['Exact-ID overlaps on each 50k source; no centroid matching needed.',
                          'Clustering settings unchanged despite doubling sample size; absolute minimum sizes held fixed.',
                          'Themes nominate inspection; membership overlap is not a gold quality assessment.']}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
