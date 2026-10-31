"""Compare PCA/UMAP clustering with seed and subsampling stability checks."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import shutil
import time
from urllib.parse import urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from embed_cluster import file_hash


def match_clusters(reference, candidate):
    """Best Jaccard matches on shared observations; missing rows use -2."""
    shared = (reference >= -1) & (candidate >= -1)
    a, b = reference[shared], candidate[shared]
    sizes_b = Counter(b.tolist())
    rows = []
    for label in sorted(set(a) - {-1}):
        inside = a == label
        overlaps = Counter(b[inside].tolist())
        options = [(count / (int(inside.sum()) + sizes_b[target] - count), target, count)
                   for target, count in overlaps.items() if target >= 0]
        jaccard, target, intersection = max(options, default=(0., -1, 0))
        rows.append({"cluster": int(label), "matched_cluster": int(target),
                     "reference_shared_size": int(inside.sum()), "jaccard": float(jaccard),
                     "intersection": int(intersection),
                     "precision": intersection / sizes_b[target] if target >= 0 else 0.,
                     "recall": intersection / int(inside.sum())})
    return rows


def stability(reference, candidate):
    shared = (reference >= -1) & (candidate >= -1)
    both = shared & (reference >= 0) & (candidate >= 0)
    matches = match_clusters(reference, candidate)
    assigned = sum(r["reference_shared_size"] for r in matches)
    return {
        "shared_documents": int(shared.sum()), "both_assigned_fraction": float(both.sum() / shared.sum()),
        "ari_both_assigned": float(adjusted_rand_score(reference[both], candidate[both])) if both.sum() > 1 else None,
        "weighted_best_jaccard": sum(r["jaccard"] * r["reference_shared_size"] for r in matches) / assigned if assigned else 0.,
        "assigned_mass_jaccard_ge_0_7": sum(r["reference_shared_size"] for r in matches if r["jaccard"] >= .7) / assigned if assigned else 0.,
    }, matches


def summarize(table, x, labels, probabilities, neighbors, seed):
    domains = np.asarray([(urlsplit(url or "").hostname or "").removeprefix("www.") for url in table["url"].to_pylist()])
    rows, review = [], []
    rng = np.random.default_rng(seed)
    included_neighbors = labels[neighbors] >= -1
    same = (labels[neighbors] == labels[:, None]) & (labels[:, None] >= 0)
    agreement = same.sum(axis=1) / np.maximum(included_neighbors.sum(axis=1), 1)
    for label in sorted(set(labels) - {-2, -1}):
        indices = np.flatnonzero(labels == label)
        centroid = x[indices].mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        distances = 1 - x[indices] @ centroid
        hosts = Counter(domains[indices].tolist())
        host, count = hosts.most_common(1)[0]
        rows.append({"cluster": int(label), "documents": len(indices),
                     "mean_cosine_distance_to_centroid": float(distances.mean()),
                     "original_knn_agreement": float(agreement[indices].mean()),
                     "unique_hosts": len(hosts), "largest_host": host, "largest_host_fraction": count / len(indices)})
        choices = [(int(indices[np.argmin(distances)]), "centroid"),
                   (int(indices[np.argmin(probabilities[indices])]), "boundary")]
        choices += [(int(i), "random") for i in rng.choice(indices, min(5, len(indices)), replace=False)]
        for index, role in choices:
            row = table.slice(index, 1).drop(["embedding"]).to_pylist()[0]
            review.append(row | {"cluster": int(label), "review_role": role, "probability": float(probabilities[index])})
    assigned = labels >= 0
    metrics = {"clusters": len(rows), "assigned": int(assigned.sum()), "assigned_fraction": float(assigned.mean()),
               "largest_cluster": max((r["documents"] for r in rows), default=0),
               "original_knn_agreement_assigned": float(agreement[assigned].mean()) if assigned.any() else 0.,
               "mean_cosine_distance_assigned": sum(r["mean_cosine_distance_to_centroid"] * r["documents"] for r in rows) / assigned.sum() if assigned.any() else None}
    return metrics, rows, review


def comparison_plot(xy, results, labels, path):
    import matplotlib.pyplot as plt
    chosen = [r for r in results if (r["kind"] == "pca" or r["profile"] == "leaf20_5")]
    columns = min(3, len(chosen)); rows = (len(chosen) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.5 * rows), squeeze=False, constrained_layout=True)
    palette = plt.get_cmap("turbo")
    for axis, result in zip(axes.ravel(), chosen):
        y = labels[result["name"]]
        noise = y < 0
        axis.scatter(*xy[noise].T, s=2, color="#D5D9DE", alpha=.3, linewidths=0)
        for label in sorted(set(y) - {-2, -1}):
            axis.scatter(*xy[y == label].T, s=3, color=palette((int(label) * .61803398875) % 1), alpha=.65, linewidths=0)
        axis.set_title(f"{result['name']}\n{result['clusters']} clusters · {result['assigned_fraction']:.1%} assigned", fontsize=10)
        axis.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")
    for axis in axes.ravel()[len(chosen):]: axis.set_visible(False)
    fig.suptitle("Clustering refinement · baseline samples only", fontweight="bold")
    fig.supxlabel("Shared 2D layout is display only. Colors are local to each panel; gray includes unassigned and omitted samples.", fontsize=9)
    fig.savefig(path, dpi=180, facecolor="white"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, default=Path("artifacts/seo-embeddings/e5-small-baseline-50k"))
    parser.add_argument("--pca-run", type=Path, default=Path("artifacts/seo-embeddings/baseline-50k-pca"))
    parser.add_argument("--sample-size", type=int, default=10000)
    parser.add_argument("--dimensions", type=int, default=10)
    parser.add_argument("--neighbors", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--subsample-fraction", type=float, default=0)
    parser.add_argument("--include-pca", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): parser.error("output directory must be new")
    if args.sample_size <= max(50, args.neighbors) or args.dimensions < 2 or args.threads < 1:
        parser.error("invalid sample size, dimensions, or thread count")
    if not 0 <= args.subsample_fraction < 1: parser.error("subsample fraction must be in [0, 1)")
    root = Path(__file__).resolve().parents[2]
    for env, folder in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "matplotlib")):
        os.environ.setdefault(env, str(root / "artifacts/.cache" / folder))
    os.environ.setdefault("NUMBA_NUM_THREADS", str(args.threads))
    from umap import UMAP
    from pynndescent import NNDescent
    import matplotlib
    matplotlib.use("Agg")
    table = pq.read_table(args.reference_run / "embeddings.parquet")
    if set(table["pool"].to_pylist()) != {"baseline"}: raise ValueError("baseline samples required")
    if args.sample_size > len(table): raise ValueError("sample size exceeds available rows")
    indices = np.sort(np.random.default_rng(42).choice(len(table), args.sample_size, replace=False))
    table = table.take(indices)
    x = table["embedding"].combine_chunks().values.to_numpy().reshape(len(table), -1).copy()
    points = pq.read_table(args.reference_run / "points.parquet", columns=["sample_id", "umap_x", "umap_y"]).take(indices)
    assert table["sample_id"].to_pylist() == points["sample_id"].to_pylist()
    xy = np.column_stack([points[c].to_numpy() for c in ("umap_x", "umap_y")])
    anchors = pq.read_table(args.pca_run / "components_270/assignments.parquet").take(indices)
    assert anchors["sample_id"].to_pylist() == table["sample_id"].to_pylist()
    anchor_labels = anchors["cluster"].to_numpy()
    args.output.mkdir(parents=True)
    manifest = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(), "rows": len(table),
                "parameters": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "model": json.loads((args.reference_run / "manifest.json").read_text())["model"],
                "notes": ["No SEO seeds or manual quality labels are used for fitting or selection.",
                          "UMAP uses cosine distance, min_dist=0, init=spectral, n_jobs=1.",
                          "Nearest-neighbor agreement uses 10 neighbors in the original normalized embeddings.",
                          "Jaccard matches are best many-to-one matches on shared rows, not quality estimates.",
                          "PCA anchors are discovery groups, not ground-truth quality labels.",
                          "Hosts are URL hostnames, not registrable domains. No documents are removed."],
                "input_checksums": {str(p): file_hash(p) for p in [args.reference_run / "embeddings.parquet", args.reference_run / "points.parquet", args.reference_run / "manifest.json", args.pca_run / "components_270/assignments.parquet"]}}
    if args.include_pca:
        manifest["input_checksums"].update({str(p): file_hash(p) for p in (args.pca_run / "pca_embeddings.parquet", args.pca_run / "manifest.json")})
    def save(): (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    save()
    try:
        inputs = args.output / "inputs"; inputs.mkdir()
        for p in (Path(__file__), root / "pyproject.toml", root / "uv.lock"):
            shutil.copyfile(p, inputs / p.name)
        pq.write_table(pa.table({"sample_id": table["sample_id"], "reference_row": indices}), args.output / "samples.parquet", compression="zstd")
        print(f"Building original-space neighbor evaluation for {len(table):,} rows...", flush=True)
        if len(table) == pq.read_metadata(args.reference_run / "embeddings.parquet").num_rows:
            with (args.reference_run / "umap.pkl").open("rb") as f: old = pickle.load(f)
            raw_neighbors = old._knn_indices
            del old
            manifest["neighbor_evaluation"] = {"source": "saved UMAP approximate cosine neighbors", "sha256": file_hash(args.reference_run / "umap.pkl")}
        else:
            index = NNDescent(x, n_neighbors=15, metric="cosine", random_state=42, n_jobs=args.threads)
            raw_neighbors = index.neighbor_graph[0]
            manifest["neighbor_evaluation"] = {"source": "NNDescent approximate cosine neighbors", "seed": 42, "n_neighbors": 15}
        neighbors = np.asarray([[j for j in row if j != i][:10] for i, row in enumerate(raw_neighbors)])
        assert neighbors.shape == (len(table), 10) and np.all(neighbors >= 0)
        pq.write_table(pa.table({"sample_id": table["sample_id"], "neighbors": neighbors.tolist()}), args.output / "original_neighbors.parquet", compression="zstd")
        results, all_labels = [], {}
        profiles = [("eom20_5", "eom", 20, 5), ("leaf20_5", "leaf", 20, 5), ("leaf50_10", "leaf", 50, 10)]
        def fit_run(name, projection, fit_indices, kind, profile, method, size, samples, seed):
            print(f"Clustering {name} ({len(fit_indices):,} rows)...", flush=True)
            start = time.monotonic()
            with threadpool_limits(limits=args.threads):
                model = HDBSCAN(min_cluster_size=size, min_samples=samples, cluster_selection_method=method,
                                metric="euclidean", n_jobs=args.threads, copy=True).fit(projection)
            y = np.full(len(table), -2, dtype=np.int32); y[fit_indices] = model.labels_
            probs = np.zeros(len(table)); probs[fit_indices] = model.probabilities_
            # Evaluation for subsamples uses only neighbors also included in the fit.
            metrics, clusters, review = summarize(table, x, y, probs, neighbors, 42)
            metrics["assigned_fraction"] = metrics["assigned"] / len(fit_indices)
            result = {"name": name, "kind": kind, "profile": profile, "seed": seed,
                      "fit_rows": len(fit_indices), "dimensions": projection.shape[1], "min_cluster_size": size,
                      "min_samples": samples, "selection_method": method, "seconds": time.monotonic() - start, **metrics}
            run = args.output / name; run.mkdir()
            pq.write_table(pa.table({"sample_id": table["sample_id"], "cluster": y, "probability": probs}), run / "assignments.parquet", compression="zstd")
            pq.write_table(pa.Table.from_pylist(clusters), run / "clusters.parquet", compression="zstd")
            pq.write_table(pa.Table.from_pylist(review), run / "review.parquet", compression="zstd")
            matches = match_clusters(anchor_labels, y)
            pq.write_table(pa.Table.from_pylist(matches), run / "pca270_matches.parquet", compression="zstd")
            all_labels[name] = y; results.append(result)
            manifest["results"] = results; save()
            pq.write_table(pa.Table.from_pylist(results), args.output / "comparison.parquet", compression="zstd")
            print(json.dumps(result), flush=True)
        if args.include_pca:
            pca = pq.read_table(args.pca_run / "pca_embeddings.parquet", columns=["sample_id", "pca_embedding"]).take(indices)
            assert pca["sample_id"].to_pylist() == table["sample_id"].to_pylist()
            scores = pca["pca_embedding"].combine_chunks().values.to_numpy().reshape(len(table), -1)
            for profile, method, size, samples in profiles[:2]:
                fit_run(f"pca67_{profile}", np.ascontiguousarray(scores[:, :67]), np.arange(len(table)), "pca", profile, method, size, samples, 42)
        fits = [(seed, np.arange(len(table)), f"seed{seed}") for seed in args.seeds]
        if args.subsample_fraction:
            selected = np.sort(np.random.default_rng(123).choice(len(table), int(len(table) * args.subsample_fraction), replace=False))
            fits.append((args.seeds[0], selected, f"subsample{int(args.subsample_fraction * 100)}"))
        for seed, selected, suffix in fits:
            print(f"Fitting {args.dimensions}D UMAP {suffix} on {len(selected):,} rows...", flush=True)
            reducer = UMAP(n_components=args.dimensions, n_neighbors=args.neighbors, min_dist=0,
                           metric="cosine", random_state=seed, n_jobs=1).fit(x[selected])
            with (args.output / f"umap_{suffix}.pkl").open("wb") as f: pickle.dump(reducer, f, protocol=pickle.HIGHEST_PROTOCOL)
            pq.write_table(pa.table({"sample_id": table["sample_id"].take(selected), "projection": reducer.embedding_.tolist()}), args.output / f"projection_{suffix}.parquet", compression="zstd")
            for profile, method, size, samples in profiles:
                fit_run(f"umap{args.dimensions}_{suffix}_{profile}", reducer.embedding_, selected, "umap", profile, method, size, samples, seed)
        stability_rows = []
        for profile, *_ in profiles:
            reference = f"umap{args.dimensions}_seed{args.seeds[0]}_{profile}"
            for _, _, suffix in fits[1:]:
                other = f"umap{args.dimensions}_{suffix}_{profile}"
                metric, matches = stability(all_labels[reference], all_labels[other])
                name = f"{reference}_vs_{suffix}"
                pq.write_table(pa.Table.from_pylist(matches), args.output / f"matches_{name}.parquet", compression="zstd")
                stability_rows.append({"reference": reference, "candidate": other, **metric})
        pq.write_table(pa.Table.from_pylist(stability_rows), args.output / "stability.parquet", compression="zstd")
        comparison_plot(xy, results, all_labels, args.output / "comparison.png")
        manifest.update(status="completed", stability=stability_rows)
        manifest["packages"] = {name: version(name) for name in ("numpy", "scikit-learn", "umap-learn", "pynndescent", "pyarrow")}
        manifest["outputs"] = {str(p.relative_to(args.output)): file_hash(p) for p in args.output.rglob("*") if p.is_file() and p.name != "manifest.json"}
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat(); save()


if __name__ == "__main__":
    main()
