"""Recolor the saved retained-pool UMAP by verified full-pool HQ-Plus scores."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipelines.score_hq_plus import ROOT, checksum, now, write_json


def aligned(table, ids):
    lookup = {key: i for i, key in enumerate(table["sample_id"].to_pylist())}
    if len(lookup) != len(table) or len(set(ids)) != len(ids) or set(lookup) != set(ids):
        raise ValueError("Duplicate, missing or extra document IDs")
    result = table.take(pa.array([lookup[key] for key in ids], type=pa.int64()))
    assert result["sample_id"].to_pylist() == ids
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "artifacts/seo-filtering/hq-plus-retained-full-v2")
    parser.add_argument("--clusters", type=Path, default=ROOT / "artifacts/fw2-gpt95-chunk10-100k-clusters")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-scale", choices=["linear", "log"], default="linear")
    parser.add_argument("--score-floor", type=float, default=1e-10,
                        help="Lower color limit for logarithmic scale; scores stay unchanged")
    args = parser.parse_args()
    if not 0 < args.score_floor < 1:
        parser.error("score-floor must lie between zero and one")
    score_manifest = json.loads((args.scores / "manifest.json").read_text())
    cluster_manifest = json.loads((args.clusters / "manifest.json").read_text())
    assert score_manifest["status"] == cluster_manifest["status"] == "completed"
    paths = {"scores": args.scores / "scores.parquet", "display": args.clusters / "display.parquet",
             "assignments": args.clusters / "assignments_seed42.parquet", "catalog": args.clusters / "clusters.parquet"}
    hashes = {key: checksum(path) for key, path in paths.items()}
    assert hashes["scores"] == score_manifest["scores_sha256"]
    for key in ["display", "assignments", "catalog"]:
        assert hashes[key] == cluster_manifest["outputs"][paths[key].name]
    for source in score_manifest["source"]["files"]:
        assert cluster_manifest["input_checksums"][source["path"]] == source["sha256"]
    display = pq.read_table(paths["display"])
    ids = display["sample_id"].to_pylist()
    assignments = aligned(pq.read_table(paths["assignments"], columns=["sample_id", "cluster"]), ids)
    columns = ["sample_id", "hq_plus_score", "hq_plus_logit", "hq_truncated", "hq_input_tokens"]
    table = aligned(pq.read_table(paths["scores"], columns=columns), ids)
    assert len(ids) == score_manifest["sample"]["documents"] == cluster_manifest["documents"] == 70836
    scores, logits = table["hq_plus_score"].to_numpy(), table["hq_plus_logit"].to_numpy()
    xy = np.column_stack([display["x"].to_numpy(), display["y"].to_numpy()])
    labels = assignments["cluster"].to_numpy()
    assert np.isfinite(xy).all() and np.isfinite(scores).all() and np.isfinite(logits).all()
    assert ((scores >= 0) & (scores <= 1)).all()
    assert np.allclose(scores, 1 / (1 + np.exp(-logits)), rtol=1e-6, atol=1e-8)
    for threshold, count in score_manifest["distribution"]["threshold_counts"].items():
        assert int((scores >= float(threshold)).sum()) == count
    levels = [0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1]
    np.testing.assert_allclose(np.quantile(scores, levels),
                              list(score_manifest["distribution"]["score_quantiles"].values()), rtol=1e-6)
    truncated = int(table["hq_truncated"].to_numpy().sum())
    assert truncated == score_manifest["truncated_documents"]
    args.output.mkdir(parents=True, exist_ok=args.score_scale == "log")
    joined = display.append_column("cluster", assignments["cluster"])
    for name in columns[1:]:
        joined = joined.append_column(name, table[name])
    plot_data = args.output / "plot_data.parquet"
    if plot_data.exists():
        assert pq.read_table(plot_data).equals(joined), "Saved plot data changed"
    else:
        pq.write_table(joined, plot_data, compression="zstd")
    edges = [0, .01, .1, .5, .9, 1]
    counts = np.histogram(scores, edges)[0]
    bins = [dict(lower=low, upper=high, documents=int(count), percent=float(100 * count / len(ids)))
            for low, high, count in zip(edges[:-1], edges[1:], counts)]
    catalog = {row["cluster"]: row for row in pq.read_table(paths["catalog"]).to_pylist()}
    summaries = []
    for label in sorted(set(labels)):
        values = scores[labels == label]
        description = catalog[int(label)]
        summaries.append(dict(cluster=int(label), documents=len(values),
                              title=description["review_title"], keywords=description["keywords"],
                              mean=float(values.mean()), median=float(np.median(values)),
                              at_least_05=int((values >= .5).sum()), below_001=int((values < .01).sum())))
    if not (args.output / "cluster_scores.parquet").exists():
        pq.write_table(pa.Table.from_pylist(summaries), args.output / "cluster_scores.parquet")
    order = np.random.default_rng(42).permutation(len(ids))
    # Match the prior overview's categorical colors, opacity, point order and labels.
    colors = np.array([(.75, .77, .8, .25) if label < 0 else
                       plt.get_cmap("turbo")((int(label) * .618034) % 1) for label in labels])
    fig, axes = plt.subplots(1, 2, figsize=(17, 8), sharex=True, sharey=True, layout="constrained")
    axes[0].scatter(*xy[order].T, c=colors[order], s=2, linewidths=0, rasterized=True)
    largest = sorted([row for row in catalog.values() if row["cluster"] >= 0],
                     key=lambda row: -row["documents"])[:25]
    for row in largest:
        location = np.median(xy[labels == row["cluster"]], axis=0)
        axes[0].text(*location, str(row["cluster"]), fontsize=8,
                     bbox=dict(facecolor="white", alpha=.75, edgecolor="none", pad=.7))
    color_options = dict(norm=LogNorm(vmin=args.score_floor, vmax=1, clip=True)) if args.score_scale == "log" else dict(vmin=0, vmax=1)
    artist = axes[1].scatter(*xy[order].T, c=scores[order], cmap="viridis", **color_options,
                             s=2, linewidths=0, rasterized=True)
    axes[0].set_title("Previous cluster view · seed 42\n229 clusters; gray = retained HDBSCAN noise")
    axes[1].set_title(f"Same UMAP coordinates · HQ-Plus score ({args.score_scale} scale)\nAll documents colored, including HDBSCAN noise")
    for ax in axes:
        ax.set(xlabel="UMAP display 1", ylabel="UMAP display 2", aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
    clipped = int((scores < args.score_floor).sum()) if args.score_scale == "log" else 0
    colorbar = fig.colorbar(artist, ax=axes, label=f"HQ-Plus score · {args.score_scale} color scale",
                           shrink=.72, pad=.02, extend="min" if clipped else "neither")
    if args.score_scale == "log":
        colorbar.set_ticks([args.score_floor] + [10. ** n for n in [-8, -6, -4, -2, 0]
                                               if 10. ** n > args.score_floor])
    fig.suptitle("70,836 retained Italian pages · clusters and HQ-Plus scores", fontsize=17)
    fig.supxlabel("Saved Gemma UMAP display reused exactly; clustering was fitted in 10D. No refit or filtering.", fontsize=10)
    basename = "comparison-log" if args.score_scale == "log" else "comparison"
    fig.savefig(args.output / f"{basename}.png", dpi=220, facecolor="white")
    fig.savefig(args.output / f"{basename}.pdf", dpi=220, facecolor="white")
    plt.close(fig)
    inputs = args.output / "inputs"
    inputs.mkdir(exist_ok=True)
    snapshot_name = "plot_hq_plus_umap_log.py" if args.score_scale == "log" else Path(__file__).name
    shutil.copy2(__file__, inputs / snapshot_name)
    metadata = dict(status="completed", created_at=now(), command=sys.argv, documents=len(ids),
                    input_files={key: dict(path=str(path.resolve()), sha256=hashes[key]) for key,path in paths.items()},
                    code_sha256=checksum(Path(__file__)), draw_order_seed=42,
                    score_scale=args.score_scale, color_limits=[args.score_floor if args.score_scale == "log" else 0, 1],
                    scores_clipped_to_color_floor=clipped, scores_modified=False,
                    plot_data_sha256=checksum(plot_data),
                    geometry="Existing display.parquet x/y used exactly in both panels; no UMAP refit",
                    left_colors="Same turbo-based cluster palette, gray noise and opacity as prior overview",
                    validation="passed: complete exact-ID joins, unique IDs, shared retained-source hash, input checksums, finite coordinates/scores, sigmoid, thresholds, quantiles, truncation count",
                    distribution=score_manifest["distribution"], score_bins=bins, truncated_documents=truncated,
                    provenance=score_manifest["source_provenance"],
                    interpretation="HQ-Plus first-512-token scores; no calibration or new filtering. UMAP proximity does not establish document quality.")
    write_json(args.output / ("log-scale.json" if args.score_scale == "log" else "manifest.json"), metadata)
    print(json.dumps(dict(documents=len(ids), score_bins=bins, truncated_documents=truncated,
                          cluster_examples=[r for r in summaries if r["cluster"] in [-1, 9, 71, 140, 215]],
                          score_scale=args.score_scale, clipped_to_color_floor=clipped,
                          validation=metadata["validation"]), indent=2))


if __name__ == "__main__":
    main()
