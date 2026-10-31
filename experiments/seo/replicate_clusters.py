"""Prepare disjoint source-file holdouts and repeat frozen clustering settings."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import re
import shutil
import time
from urllib.parse import urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from embed_cluster import file_hash
from refine_clusters import stability, summarize


def host(url):
    return (urlsplit(url or "").hostname or "").removeprefix("www.")


def text_hash(text, normalize=False):
    if normalize:
        text = " ".join(text.split()).casefold()
    return hashlib.sha256(text.encode("utf-8")).digest()


def records(folder, columns):
    for file in sorted(Path(folder).glob("*.parquet")):
        row = 0
        with pq.ParquetFile(file) as reader:
            selected_columns = [c for c in columns if c in reader.schema_arrow.names]
            for batch in reader.iter_batches(batch_size=5000, columns=selected_columns):
                for record in batch.to_pylist():
                    yield file, row, record
                    row += 1


def prepare(args):
    old_manifest = json.loads((args.old_baseline / "manifest.json").read_text())
    new_manifest = json.loads((args.new_baseline / "manifest.json").read_text())
    assert new_manifest["status"] == "completed" and new_manifest["result"]["target_reached"]
    assert new_manifest["filters"] == old_manifest["filters"]
    assert new_manifest["source"]["revision"] == old_manifest["source"]["revision"]
    assert new_manifest["input_checksums"]["inputs/bad_domains.txt"] == old_manifest["input_checksums"]["inputs/bad_domains.txt"]
    shards = new_manifest["source"]["files"]
    assert len(shards) >= 2 and not any(s.startswith("000_") for s in shards)
    partition = {shard: "A" if i % 2 == 0 else "B" for i, shard in enumerate(shards)}
    old_ids, old_raw, old_normalized, old_hosts = set(), set(), set(), set()
    old_dumps, new_dumps = Counter(), Counter()
    for _, _, row in records(args.old_baseline / "data", ["id", "text", "url", "dump"]):
        old_ids.add(row["id"]); old_raw.add(text_hash(row["text"]))
        old_normalized.add(text_hash(row["text"], True)); old_hosts.add(host(row["url"]))
        old_dumps[row.get("dump", "unknown")] += 1
    rngs = dict(zip(("A", "B"), (np.random.default_rng(s) for s in np.random.SeedSequence(20261028).spawn(2))))
    reservoirs = {"A": [], "B": []}; eligible = Counter(); totals = Counter()
    shard_counts = Counter(); shard_chars = Counter(); new_hosts = set(); seen_ids, seen_text = set(), set()
    for file, position, row in records(args.new_baseline / "data", ["id", "text", "url", "dump", "source_shard", "source_row"]):
        text = row["text"]; raw = text_hash(text); normalized = text_hash(text, True)
        totals["documents"] += 1; totals["characters"] += len(text)
        new_dumps[row.get("dump", "unknown")] += 1
        totals["id_overlap_documents"] += row["id"] in old_ids
        totals["exact_text_overlap_documents"] += raw in old_raw
        totals["normalized_text_overlap_documents"] += normalized in old_normalized
        shard = row["source_shard"]; shard_counts[shard] += 1; shard_chars[shard] += len(text)
        hostname = host(row["url"]); new_hosts.add(hostname)
        totals["documents_on_old_hosts"] += hostname in old_hosts
        if row["id"] in old_ids or normalized in old_normalized:
            totals["excluded_old_overlap"] += 1
            continue
        if row["id"] in seen_ids or normalized in seen_text:
            totals["excluded_duplicate_within_new"] += 1
            continue
        seen_ids.add(row["id"]); seen_text.add(normalized)
        subset = partition[shard]; eligible[subset] += 1
        j = len(reservoirs[subset]) if len(reservoirs[subset]) < args.per_subset else int(rngs[subset].integers(eligible[subset]))
        if j >= args.per_subset:
            continue
        canonical = {
            "sample_id": f"replication:{subset}:{file.name}:{position}", "pool": "baseline", "subset": subset,
            "source_file": str(file.resolve()), "source_row": position,
            "original_id": row["id"], "url": row["url"], "text": text,
            "embedding_text": re.sub(r"<(?:EOS|BOS)>", "\n", text).strip(),
            "upstream_shard": shard, "upstream_row": row["source_row"],
            "upstream_dump": row.get("dump", "unknown"),
            "host_seen_in_old_baseline": hostname in old_hosts,
        }
        if j == len(reservoirs[subset]): reservoirs[subset].append(canonical)
        else: reservoirs[subset][j] = canonical
    assert totals["characters"] == new_manifest["result"]["characters"]
    if any(len(v) != args.per_subset for v in reservoirs.values()):
        raise ValueError(f"not enough eligible documents per subset: {dict(eligible)}")
    samples = [row for group in ("A", "B") for row in sorted(reservoirs[group], key=lambda r: (r["source_file"], r["source_row"]))]
    assert len({r["original_id"] for r in samples}) == len(samples)
    assert len({text_hash(r["text"], True) for r in samples}) == len(samples)
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = args.output / "inputs"; inputs.mkdir()
    root = Path(__file__).resolve().parents[2]
    for path in (Path(__file__), root / "pyproject.toml", root / "uv.lock"):
        shutil.copyfile(path, inputs / path.name)
    pq.write_table(pa.Table.from_pylist(samples), args.output / "sample_inputs.parquet", compression="zstd")
    summary = {"status": "completed", "seed": 20261028, "per_subset": args.per_subset,
               "sampling": "uniform reservoir per disjoint upstream-file partition, after overlap and duplicate exclusions",
               "source_partitions": {group: [s for s in shards if partition[s] == group] for group in ("A", "B")},
               "eligible_documents": dict(eligible), "baseline_overlap": dict(totals),
               "hosts": {"old": len(old_hosts), "new": len(new_hosts), "shared": len(old_hosts & new_hosts)},
               "crawl_dump_documents": {"old": dict(old_dumps), "new": dict(new_dumps)},
               "source_shard_documents": dict(shard_counts), "source_shard_characters": dict(shard_chars),
               "sample_hosts": {group: {"unique": len({host(r['url']) for r in reservoirs[group]}),
                                        "documents_on_unseen_hosts": sum(not r['host_seen_in_old_baseline'] for r in reservoirs[group])} for group in ("A", "B")},
               "input_checksums": {str(p): file_hash(p) for baseline in (args.old_baseline, args.new_baseline)
                                   for p in [baseline / "manifest.json", *sorted((baseline / "data").glob("*.parquet"))]},
               "sample_sha256": file_hash(args.output / "sample_inputs.parquet")}
    (args.output / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def centroids(x, labels):
    groups = sorted(set(labels) - {-1, -2})
    centers = np.asarray([x[labels == c].mean(axis=0) for c in groups])
    if len(centers): centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    return groups, centers


def assemble(args):
    """Materialize one completed subset while other embedding blocks continue."""
    table = pq.read_table(args.samples_file)
    checkpoint = json.loads((args.checkpoint_dir / "manifest.json").read_text())
    source_manifest = json.loads((args.embedding_run / "manifest.json").read_text())
    assert checkpoint["parameters"]["sample_sha256"] == file_hash(args.samples_file)
    mask = np.asarray(table["subset"].to_pylist()) == args.subset
    blocks, checksums = [], {}
    for start in range(0, len(table), 1000):
        selected = mask[start:start + 1000]
        if not selected.any(): continue
        name = f"{start:09d}.parquet"; part = args.checkpoint_dir / name
        expected = checkpoint["parts"].get(name)
        if expected is None or not part.exists(): raise ValueError(f"subset checkpoint not complete: {name}")
        assert file_hash(part) == expected
        block = pq.read_table(part)
        assert block["sample_id"].to_pylist() == table.slice(start, len(block))["sample_id"].to_pylist()
        blocks.append(block.filter(pa.array(selected)))
        checksums[name] = expected
    if not blocks: raise ValueError("empty subset")
    sample = table.filter(pa.array(mask)); vectors = pa.concat_tables(blocks)
    assert sample["sample_id"].to_pylist() == vectors["sample_id"].to_pylist()
    for key in ("embedding", "chunks", "tokens"): sample = sample.append_column(key, vectors[key])
    args.output.mkdir(parents=True, exist_ok=False)
    pq.write_table(sample, args.output / "embeddings.parquet", compression="zstd")
    model = source_manifest["model"] | {"chunks": int(vectors["chunks"].to_numpy().sum())}
    manifest = {"status": "completed", "subset": args.subset, "rows": len(sample), "model": model,
                "input_sample_sha256": file_hash(args.samples_file), "checkpoint_parameters": checkpoint["parameters"],
                "checkpoint_parts": checksums, "outputs": {"embeddings.parquet": file_hash(args.output / "embeddings.parquet")}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Assembled {len(sample):,} verified embeddings for subset {args.subset}.", flush=True)


def compare_reference(old_x, old_labels, new_x, new_labels, themes):
    old_groups, old_centers = centroids(old_x, old_labels)
    new_groups, new_centers = centroids(new_x, new_labels)
    if not new_groups: return []
    similarities = old_centers @ new_centers.T
    rows = []
    for i, label in enumerate(old_groups):
        for rank, j in enumerate(np.argsort(-similarities[i])[:3], 1):
            rows.append({"reference_cluster": int(label), "reference_theme": themes.get(label, "unreviewed"),
                         "candidate_cluster": int(new_groups[j]), "rank": rank,
                         "cosine_similarity": float(similarities[i, j]),
                         "mutual_best": bool(np.argmax(similarities[:, j]) == i and rank == 1)})
    return rows


def analyze(args):
    root = Path(__file__).resolve().parents[2]
    for env, folder in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "matplotlib")):
        os.environ.setdefault(env, str(root / "artifacts/.cache" / folder))
    os.environ.setdefault("NUMBA_NUM_THREADS", "4")
    from pynndescent import NNDescent
    from umap import UMAP
    table = pq.read_table(args.embeddings)
    embedding_manifest = json.loads((args.embeddings.parent / "manifest.json").read_text())
    reference_manifest = json.loads((args.reference / "manifest.json").read_text())
    for key in ("id", "revision", "prefix", "pooling"):
        assert embedding_manifest["model"][key] == reference_manifest["model"][key], key
    assert set(table["pool"].to_pylist()) == {"baseline"}
    old = pq.read_table(args.reference / "embeddings.parquet", columns=["sample_id", "embedding"])
    old_x = old["embedding"].combine_chunks().values.to_numpy().reshape(len(old), -1)
    old_assignments = pq.read_table(args.discovery / "pca67_leaf20_5/assignments.parquet")
    assert old["sample_id"].to_pylist() == old_assignments["sample_id"].to_pylist()
    old_labels = old_assignments["cluster"].to_numpy()
    themes = {7: "football", 13: "privacy_terms_boilerplate", 18: "fashion_keyword_spam_candidates",
              23: "recipes", 24: "pharma_enhancement_spam_candidates"}
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = args.output / "inputs"; inputs.mkdir()
    for path in (Path(__file__), root / "experiments/seo/refine_clusters.py", root / "pyproject.toml", root / "uv.lock"):
        shutil.copyfile(path, inputs / path.name)
    manifest = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
                "parameters": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "notes": ["Frozen settings from the discovery experiment; " +
                          ("A and B are pooled for a joint fit; original subset labels are retained." if args.joint
                           else "each subset is fitted independently."),
                          "PCA: 67 components, full SVD, centered, no whitening or renormalization.",
                          "UMAP: 10 components, 30 neighbors, cosine, min_dist=0, spectral init.",
                          "PCA HDBSCAN leaf: min_cluster_size=20, min_samples=5; UMAP leaf: 50/10.",
                          "Centroid similarity in original embeddings nominates candidate analogues, not verified family matches.",
                          "No discovery labels or old documents are used for fitting."],
                "input_checksums": {str(p): file_hash(p) for p in (args.embeddings, args.embeddings.parent / "manifest.json", args.reference / "embeddings.parquet", args.reference / "manifest.json", args.discovery / "pca67_leaf20_5/assignments.parquet")}}
    def save(): (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    save(); results = []; stability_rows = []
    try:
        groups = ["joint"] if args.joint else sorted(set(table["subset"].to_pylist()))
        for subset in groups:
            sample = table if args.joint else table.filter(pa.array([s == subset for s in table["subset"].to_pylist()]))
            if args.limit:
                sample = (pa.concat_tables([sample.filter(pa.array([s == original for s in sample["subset"].to_pylist()])).slice(0, args.limit)
                                            for original in sorted(set(sample["subset"].to_pylist()))])
                          if args.joint else sample.slice(0, args.limit))
            x = sample["embedding"].combine_chunks().values.to_numpy().reshape(len(sample), -1).copy()
            print(f"Subset {subset}: {len(sample):,} documents. Fitting independent PCA and neighbors...", flush=True)
            with threadpool_limits(limits=4):
                pca = PCA(n_components=67, svd_solver="full", whiten=False).fit(x.astype(np.float64))
                projected = pca.transform(x)
            index = NNDescent(x, n_neighbors=15, metric="cosine", random_state=42, n_jobs=4)
            neighbors = np.asarray([[j for j in row if j != i][:10] for i, row in enumerate(index.neighbor_graph[0])])
            assert neighbors.shape == (len(x), 10) and np.all(neighbors >= 0)
            group = args.output / subset; group.mkdir()
            pq.write_table(sample.select(["sample_id", "subset", "original_id", "upstream_shard", "upstream_row", "host_seen_in_old_baseline"]), group / "samples.parquet", compression="zstd")
            with (group / "pca.pkl").open("wb") as f: pickle.dump(pca, f, protocol=pickle.HIGHEST_PROTOCOL)
            def fit_run(name, vectors, size, min_samples):
                print(f"Subset {subset}: clustering {name}...", flush=True)
                start = time.monotonic()
                with threadpool_limits(limits=4):
                    model = HDBSCAN(min_cluster_size=size, min_samples=min_samples, cluster_selection_method="leaf",
                                    metric="euclidean", n_jobs=4, copy=True).fit(vectors)
                labels = model.labels_
                metrics, clusters, review = summarize(sample, x, labels, model.probabilities_, neighbors, 20261029)
                run = group / name; run.mkdir()
                pq.write_table(pa.table({"sample_id": sample["sample_id"], "cluster": labels, "probability": model.probabilities_}), run / "assignments.parquet", compression="zstd")
                pq.write_table(pa.Table.from_pylist(clusters), run / "clusters.parquet", compression="zstd")
                pq.write_table(pa.Table.from_pylist(review), run / "review.parquet", compression="zstd")
                matches = compare_reference(old_x, old_labels, x, labels, themes)
                pq.write_table(pa.Table.from_pylist(matches), run / "reference_matches.parquet", compression="zstd")
                result = {"subset": subset, "method": name, "documents": len(sample), "seconds": time.monotonic() - start,
                          "retained_pca_variance": float(pca.explained_variance_ratio_.sum()), **metrics}
                results.append(result); manifest["results"] = results; save()
                pq.write_table(pa.Table.from_pylist(results), args.output / "comparison.parquet", compression="zstd")
                print(json.dumps(result), flush=True)
                return labels
            fit_run("pca67_leaf20_5", projected, 20, 5)
            labels_by_seed = {}
            for seed in (42, 43):
                print(f"Subset {subset}: fitting 10D UMAP seed {seed}...", flush=True)
                reducer = UMAP(n_components=10, n_neighbors=30, min_dist=0, metric="cosine", random_state=seed, n_jobs=1).fit(x)
                with (group / f"umap_seed{seed}.pkl").open("wb") as f: pickle.dump(reducer, f, protocol=pickle.HIGHEST_PROTOCOL)
                labels_by_seed[seed] = fit_run(f"umap10_seed{seed}_leaf50_10", reducer.embedding_, 50, 10)
            metric, matches = stability(labels_by_seed[42], labels_by_seed[43])
            stability_rows.append({"subset": subset, **metric})
            pq.write_table(pa.Table.from_pylist(matches), group / "seed_matches.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pylist(stability_rows), args.output / "stability.parquet", compression="zstd")
        manifest.update(status="completed", stability=stability_rows)
        manifest["packages"] = {name: version(name) for name in ("numpy", "scikit-learn", "umap-learn", "pynndescent", "pyarrow")}
        manifest["outputs"] = {str(p.relative_to(args.output)): file_hash(p) for p in args.output.rglob("*") if p.is_file() and p.name != "manifest.json"}
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}"); raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat(); save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--old-baseline", type=Path, default=Path("artifacts/fineweb2/raw-baseline-1b"))
    p.add_argument("--new-baseline", type=Path, default=Path("artifacts/fineweb2/raw-baseline-1b-replication"))
    p.add_argument("--per-subset", type=int, default=50000)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("assemble")
    p.add_argument("--samples-file", type=Path, default=Path("artifacts/seo-embeddings/replication-samples/sample_inputs.parquet"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/seo-embeddings/replication-embedding-checkpoints"))
    p.add_argument("--embedding-run", type=Path, default=Path("artifacts/seo-embeddings/replication-embeddings-v2"))
    p.add_argument("--subset", choices=("A", "B"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--embeddings", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=Path("artifacts/seo-embeddings/e5-small-baseline-50k"))
    p.add_argument("--discovery", type=Path, default=Path("artifacts/seo-embeddings/cluster-refinement-50k"))
    p.add_argument("--limit", type=int, help="small smoke run only; limit each original subset before fitting")
    p.add_argument("--joint", action="store_true", help="fit all rows together, retaining original subset labels")
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): parser.error("output directory must be new")
    if args.action == "prepare": prepare(args)
    elif args.action == "assemble": assemble(args)
    else: analyze(args)


if __name__ == "__main__":
    main()
