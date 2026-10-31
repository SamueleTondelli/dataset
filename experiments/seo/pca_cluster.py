"""Select PCA dimensions by explained variance and compare baseline clustering."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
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


def variance_plot(cumulative, selections, path, samples):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    axis.plot(np.arange(1, len(cumulative) + 1), cumulative, color="#2878B5", linewidth=2)
    for row in selections:
        n = row["components"]
        value = row["retained_variance"]
        axis.scatter(n, value, color="#E66B32", s=35, zorder=3)
        axis.vlines(n, 0, value, color="#C5CBD3", linestyle=":", linewidth=1)
        axis.annotate(f"{n} PCs\n{value:.1%}", (n, value), xytext=(0, 10),
                      textcoords="offset points", ha="center", fontsize=9)
    axis.set(xlabel="Number of principal components", ylabel="Cumulative explained variance",
             xlim=(0, len(cumulative)), ylim=(0, 1.1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_title("Baseline embeddings · PCA explained variance", loc="left", fontweight="bold")
    fig.supxlabel(f"{samples:,} baseline samples · centered PCA, no whitening · markers show tested dimension counts", fontsize=9)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def comparison_plot(xy, results, labels_by_run, path):
    import matplotlib.pyplot as plt

    columns = min(3, len(results))
    rows = (len(results) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.5 * rows),
                             squeeze=False, constrained_layout=True)
    palette = plt.get_cmap("turbo")
    for axis, result in zip(axes.ravel(), results):
        labels = labels_by_run[result["components"]]
        noise = labels < 0
        axis.scatter(*xy[noise].T, s=2, color="#D5D9DE", alpha=.35, linewidths=0)
        for label in sorted(set(labels) - {-1}):
            mask = labels == label
            color = palette(((int(label) * .61803398875) % 1) * .9 + .05)
            axis.scatter(*xy[mask].T, s=3, color=color, alpha=.65, linewidths=0)
        axis.set_title(f"{result['components']} PCs · {result['retained_variance']:.1%} variance\n"
                       f"{result['clusters']} clusters · {result['assigned_fraction']:.1%} assigned", fontsize=11)
        axis.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.ravel()[len(results):]:
        axis.set_visible(False)
    fig.suptitle("HDBSCAN after PCA · same baseline samples and clustering settings", fontsize=15, fontweight="bold")
    fig.supxlabel("Shared 2D UMAP is display only. Clustering uses the stated PCA dimension count. Gray = unassigned; colors are local to each panel.", fontsize=10)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--variance-targets", type=float, nargs="+", default=[.25, .5, .7, .8, .9, .95])
    parser.add_argument("--min-cluster-size", type=int, default=20)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    if any(not 0 < target <= 1 for target in args.variance_targets):
        parser.error("variance targets must be in (0, 1]")
    if args.min_cluster_size < 2 or args.min_samples < 1 or args.threads < 1:
        parser.error("invalid cluster-size, min-samples, or thread count")
    project = Path(__file__).resolve().parents[2]
    os.environ.setdefault("MPLCONFIGDIR", str(project / "artifacts/.cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    table = pq.read_table(args.reference_run / "embeddings.parquet")
    if set(table["pool"].to_pylist()) != {"baseline"}:
        raise ValueError("only baseline samples may be used in this comparison")
    points = pq.read_table(args.reference_run / "points.parquet", columns=["sample_id", "umap_x", "umap_y"])
    if table["sample_id"].to_pylist() != points["sample_id"].to_pylist():
        raise ValueError("display coordinates are not aligned with the embeddings")
    if len(table) <= max(args.min_cluster_size, args.min_samples):
        raise ValueError("too few samples for the clustering settings")
    x = table["embedding"].combine_chunks().values.to_numpy().reshape(len(table), -1).astype(np.float64)
    xy = np.column_stack((points["umap_x"].to_numpy(), points["umap_y"].to_numpy()))
    source_manifest = json.loads((args.reference_run / "manifest.json").read_text())
    args.output.mkdir(parents=True)
    manifest = {
        "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
        "reference_run": str(args.reference_run.resolve()), "fit_pool": "baseline", "rows": len(table),
        "model": source_manifest["model"],
        "parameters": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "pca": {"svd_solver": "full", "whiten": False, "renormalize_after_projection": False},
        "clustering": {"algorithm": "HDBSCAN", "metric": "euclidean", "selection_method": "eom"},
        "notes": ["PCA dimension counts are selected from cumulative explained variance.",
                  "UMAP coordinates are reused for display only; they are never clustering inputs.",
                  "No SEO samples are used for fitting or evaluation. No documents are removed."],
        "input_checksums": {name: file_hash(args.reference_run / name) for name in ("embeddings.parquet", "points.parquet", "manifest.json")},
    }
    def save_manifest():
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    save_manifest()
    try:
        inputs = args.output / "inputs"
        inputs.mkdir()
        for path in (Path(__file__), project / "experiments/seo/embed_cluster.py", project / "pyproject.toml", project / "uv.lock"):
            shutil.copyfile(path, inputs / path.name)
        shutil.copyfile(args.reference_run / "manifest.json", inputs / "embedding_manifest.json")
        with threadpool_limits(limits=args.threads):
            pca = PCA(svd_solver="full", whiten=False).fit(x)
            scores = pca.transform(x)
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        selections = []
        for target in sorted(set(args.variance_targets)):
            n = min(len(cumulative), int(np.searchsorted(cumulative, target) + 1))
            selections.append({"target_variance": target, "components": n, "retained_variance": float(cumulative[n - 1])})
        pq.write_table(pa.table({
            "components": np.arange(1, len(cumulative) + 1),
            "explained_variance_ratio": pca.explained_variance_ratio_, "cumulative_explained_variance": cumulative,
        }), args.output / "explained_variance.parquet", compression="zstd")
        with (args.output / "pca.pkl").open("wb") as handle:
            pickle.dump(pca, handle, protocol=pickle.HIGHEST_PROTOCOL)
        vectors = pa.FixedSizeListArray.from_arrays(pa.array(scores.ravel()), scores.shape[1])
        reduced = table.drop(["embedding"]).append_column("pca_embedding", vectors)
        pq.write_table(reduced, args.output / "pca_embeddings.parquet", compression="zstd")
        variance_plot(cumulative, selections, args.output / "explained_variance.png", len(table))
        manifest["selected_dimensions"] = selections
        save_manifest()
        print("Variance curve saved. Selected dimensions:", selections, flush=True)
        results, labels_by_run = [], {}
        for selection in selections:
            n = selection["components"]
            if n in labels_by_run:
                continue
            print(f"Clustering {len(x):,} baseline samples in {n} PCA dimensions...", flush=True)
            retained = np.ascontiguousarray(scores[:, :n])
            with threadpool_limits(limits=args.threads):
                clusterer = HDBSCAN(
                    min_cluster_size=args.min_cluster_size, min_samples=args.min_samples,
                    metric="euclidean", n_jobs=args.threads, copy=True,
                ).fit(retained)
            labels = clusterer.labels_
            labels_by_run[n] = labels
            counts = {int(label): int(np.sum(labels == label)) for label in sorted(set(labels))}
            result = selection | {
                "clusters": len(set(labels) - {-1}), "assigned": int(np.sum(labels >= 0)),
                "unassigned": int(np.sum(labels < 0)), "assigned_fraction": float(np.mean(labels >= 0)),
                "largest_cluster": max((count for label, count in counts.items() if label >= 0), default=0),
            }
            results.append(result)
            run = args.output / f"components_{n:03d}"
            run.mkdir()
            assignments = pa.table({"sample_id": table["sample_id"], "cluster": labels, "probability": clusterer.probabilities_})
            pq.write_table(assignments, run / "assignments.parquet", compression="zstd")
            pq.write_table(pa.Table.from_pylist([{"cluster": label, "documents": count, "is_noise": label == -1} for label, count in counts.items()]), run / "clusters.parquet", compression="zstd")
            examples = []
            for label in sorted(set(labels) - {-1}):
                indices = np.flatnonzero(labels == label)
                distance = np.linalg.norm(retained[indices] - retained[indices].mean(axis=0), axis=1)
                for position in np.argsort(distance)[:3]:
                    index = int(indices[position])
                    row = table.slice(index, 1).drop(["embedding"]).to_pylist()[0]
                    examples.append(row | {"cluster": int(label), "distance_to_centroid": float(distance[position])})
            if examples:
                pq.write_table(pa.Table.from_pylist(examples), run / "cluster_examples.parquet", compression="zstd")
            pq.write_table(pa.Table.from_pylist(results), args.output / "comparison.parquet", compression="zstd")
            print(result, flush=True)
        comparison_plot(xy, results, labels_by_run, args.output / "cluster_comparison.png")
        manifest.update(status="completed", results=results)
        manifest["packages"] = {name: version(name) for name in ("numpy", "scikit-learn", "pyarrow", "matplotlib")}
        manifest["outputs"] = {str(p.relative_to(args.output)): file_hash(p) for p in sorted(args.output.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_manifest()


if __name__ == "__main__":
    main()
