"""Project another sample pool into a UMAP fitted only on reference samples."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def overlay_plot(reference_xy, query_xy, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(9, 7), constrained_layout=True)
    axis.scatter(*reference_xy.T, s=5, alpha=.4, color="#2878B5", linewidths=0,
                 label=f"Baseline · fit ({len(reference_xy):,})")
    axis.scatter(*query_xy.T, s=13, alpha=.8, color="#E66B32", linewidths=0,
                 label=f"SEO candidates · transform ({len(query_xy):,})")
    axis.set_title("SEO candidates projected onto baseline UMAP", loc="left", fontsize=14, fontweight="bold")
    axis.set(xlabel="UMAP 1", ylabel="UMAP 2", xticks=[], yticks=[])
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=True, loc="best", markerscale=2)
    fig.supxlabel("UMAP fitted on baseline only · SEO points added with transform · source colors are not quality labels", fontsize=9)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--query-run", type=Path, required=True)
    parser.add_argument("--query-pool", choices=("baseline", "seo_candidate"), default="seo_candidate")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    project = Path(__file__).resolve().parents[2]
    cache = project / "artifacts/.cache"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache / "numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    from umap import UMAP
    from embed_cluster import file_hash

    reference_manifest = json.loads((args.reference_run / "manifest.json").read_text())
    query_manifest = json.loads((args.query_run / "manifest.json").read_text())
    for field in ("id", "revision", "prefix", "pooling"):
        if reference_manifest["model"][field] != query_manifest["model"][field]:
            raise ValueError(f"embedding model mismatch: {field}")
    reference = pq.read_table(args.reference_run / "points.parquet")
    if set(reference["pool"].to_pylist()) != {"baseline"}:
        raise ValueError("the reference run must contain baseline samples only")
    query = pq.read_table(args.query_run / "embeddings.parquet")
    query = query.filter(pa.array([pool == args.query_pool for pool in query["pool"].to_pylist()]))
    if not len(query):
        raise ValueError("no matching query samples")
    x = np.asarray(reference["embedding"].to_pylist(), dtype=np.float32)
    new_x = np.asarray(query["embedding"].to_pylist(), dtype=np.float32)
    saved_xy = np.column_stack((reference["umap_x"].to_numpy(), reference["umap_y"].to_numpy()))
    args.output.mkdir(parents=True)
    manifest = {
        "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
        "reference_run": str(args.reference_run.resolve()), "query_run": str(args.query_run.resolve()),
        "fit_pool": "baseline", "fit_rows": len(reference),
        "transform_pool": args.query_pool, "transform_rows": len(query),
        "model": reference_manifest["model"],
        "parameters": reference_manifest["parameters"],
        "input_checksums": {
            "reference_points": file_hash(args.reference_run / "points.parquet"),
            "query_embeddings": file_hash(args.query_run / "embeddings.parquet"),
        },
    }
    def save_manifest():
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    save_manifest()
    try:
        inputs = args.output / "inputs"
        inputs.mkdir()
        for path in (Path(__file__), project / "experiments/seo/embed_cluster.py", project / "pyproject.toml", project / "uv.lock"):
            shutil.copyfile(path, inputs / path.name)
        reducer_path = args.reference_run / "umap.pkl"
        if reducer_path.is_file():
            with reducer_path.open("rb") as handle:
                reducer = pickle.load(handle)
            np.testing.assert_array_equal(reducer._raw_data, x)
            manifest["reducer_source"] = "saved reference reducer"
        else:
            p = reference_manifest["parameters"]
            print(f"Reconstructing UMAP using only {len(x):,} baseline embeddings...", flush=True)
            reducer = UMAP(
                n_components=2, n_neighbors=p["neighbors"], min_dist=p["min_dist"],
                metric="cosine", random_state=p["seed"], n_jobs=1,
            ).fit(x)
            manifest["reducer_source"] = "baseline-only refit; original run did not save a reducer"
        before = reducer.embedding_.copy()
        manifest["matches_original_baseline_coordinates"] = bool(np.array_equal(before, saved_xy))
        manifest["max_coordinate_difference_from_original"] = float(np.max(np.abs(before - saved_xy)))
        # Keep old and new reference coordinates available if library differences affect a refit.
        for i, name in enumerate(("umap_x", "umap_y")):
            reference = reference.set_column(reference.schema.get_field_index(name), name, pa.array(before[:, i]))
        with (args.output / "umap.pkl").open("wb") as handle:
            pickle.dump(reducer, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Transforming {len(new_x):,} query embeddings; baseline coordinates held fixed...", flush=True)
        query_xy = reducer.transform(new_x)
        np.testing.assert_array_equal(reducer.embedding_, before)
        if not np.isfinite(query_xy).all():
            raise ValueError("non-finite projected coordinates")
        query = query.append_column("umap_x", pa.array(query_xy[:, 0])).append_column("umap_y", pa.array(query_xy[:, 1]))
        reference = reference.append_column("projection_method", pa.array(["fit"] * len(reference)))
        query = query.append_column("projection_method", pa.array(["transform"] * len(query)))
        combined = pa.concat_tables([reference, query], promote_options="default")
        pq.write_table(combined, args.output / "points.parquet", compression="zstd")
        overlay_plot(before, query_xy, args.output / "umap.png")
        manifest["baseline_unchanged_by_transform"] = True
        manifest["status"] = "completed"
        manifest["outputs"] = {
            str(path.relative_to(args.output)): file_hash(path)
            for path in sorted(args.output.rglob("*")) if path.is_file() and path.name != "manifest.json"
        }
        print(json.dumps({key: manifest[key] for key in ("fit_rows", "transform_rows", "matches_original_baseline_coordinates", "max_coordinate_difference_from_original", "baseline_unchanged_by_transform")}, indent=2), flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_manifest()


if __name__ == "__main__":
    main()
