"""Refit PCA and leaf HDBSCAN on 80% of a completed refinement sample."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from embed_cluster import file_hash
from refine_clusters import match_clusters, stability, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, default=Path("artifacts/seo-embeddings/e5-small-baseline-50k"))
    parser.add_argument("--comparison-run", type=Path, default=Path("artifacts/seo-embeddings/cluster-refinement-50k"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): parser.error("output must be a new directory")
    table = pq.read_table(args.reference_run / "embeddings.parquet")
    baseline = pq.read_table(args.comparison_run / "pca67_leaf20_5/assignments.parquet")
    neighbors = pq.read_table(args.comparison_run / "original_neighbors.parquet")
    assert table["sample_id"].to_pylist() == baseline["sample_id"].to_pylist() == neighbors["sample_id"].to_pylist()
    assert set(table["pool"].to_pylist()) == {"baseline"}
    x = table["embedding"].combine_chunks().values.to_numpy().reshape(len(table), -1).copy()
    selected = np.sort(np.random.default_rng(123).choice(len(table), int(len(table) * .8), replace=False))
    args.output.mkdir(parents=True)
    inputs = args.output / "inputs"; inputs.mkdir()
    root = Path(__file__).resolve().parents[2]
    for path in (Path(__file__), Path(__file__).with_name("refine_clusters.py"), root / "pyproject.toml", root / "uv.lock"):
        shutil.copyfile(path, inputs / path.name)
    manifest = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
                "reference_run": str(args.reference_run.resolve()), "comparison_run": str(args.comparison_run.resolve()),
                "seed": 123, "fraction": .8, "pca": {"components": 67, "fit_rows": len(selected), "solver": "full", "whiten": False},
                "hdbscan": {"min_cluster_size": 20, "min_samples": 5, "selection_method": "leaf", "metric": "euclidean"},
                "notes": ["Both PCA and density clustering are refitted using the selected 80% only.",
                          "Stability is evaluated on shared samples, not unseen-sample quality.",
                          "Original-neighbor agreement excludes omitted neighbors without recomputing the neighbor graph."],
                "input_checksums": {str(p): file_hash(p) for p in (args.reference_run / "embeddings.parquet", args.comparison_run / "pca67_leaf20_5/assignments.parquet", args.comparison_run / "original_neighbors.parquet")}}
    def save(): (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    save()
    try:
        print(f"Refitting 67-PC PCA and leaf HDBSCAN on {len(selected):,} baseline samples...", flush=True)
        with threadpool_limits(limits=4):
            pca = PCA(n_components=67, svd_solver="full", whiten=False).fit(x[selected].astype(np.float64))
            scores = pca.transform(x[selected])
            model = HDBSCAN(min_cluster_size=20, min_samples=5, cluster_selection_method="leaf", metric="euclidean", n_jobs=4, copy=True).fit(scores)
        labels = np.full(len(table), -2, dtype=np.int32); labels[selected] = model.labels_
        probabilities = np.zeros(len(table)); probabilities[selected] = model.probabilities_
        pq.write_table(pa.table({"sample_id": table["sample_id"], "cluster": labels, "probability": probabilities}), args.output / "assignments.parquet", compression="zstd")
        with (args.output / "pca.pkl").open("wb") as f: pickle.dump(pca, f, protocol=pickle.HIGHEST_PROTOCOL)
        metrics, clusters, review = summarize(table, x, labels, probabilities, np.asarray(neighbors["neighbors"].to_pylist()), 42)
        metrics["assigned_fraction"] = metrics["assigned"] / len(selected)
        pq.write_table(pa.Table.from_pylist(clusters), args.output / "clusters.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pylist(review), args.output / "review.parquet", compression="zstd")
        stability_metrics, matches = stability(baseline["cluster"].to_numpy(), labels)
        pq.write_table(pa.Table.from_pylist(matches), args.output / "matches.parquet", compression="zstd")
        manifest.update(status="completed", result=metrics, stability=stability_metrics,
                        retained_variance=float(pca.explained_variance_ratio_.sum()))
        manifest["outputs"] = {str(p.relative_to(args.output)): file_hash(p) for p in args.output.rglob("*") if p.is_file() and p.name != "manifest.json"}
        print(json.dumps({"metrics": metrics, "stability": stability_metrics, "matches": matches}, indent=2), flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}"); raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat(); save()


if __name__ == "__main__":
    main()
