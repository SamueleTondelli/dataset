"""Describe cluster score distributions and sample their lower/median/upper passages."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from pipelines.score_hq_plus import ROOT, ENCODER, ENCODER_REVISION, checksum, now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "artifacts/seo-filtering/hq-plus-retained-full-v2")
    parser.add_argument("--clusters", type=Path, default=ROOT / "artifacts/fw2-gpt95-chunk10-100k-clusters")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-tail", type=int, default=4)
    args = parser.parse_args()
    if args.per_tail < 1:
        parser.error("per-tail must be positive")
    plot_path = args.run / "umap-comparison/plot_data.parquet"
    scores_path = args.run / "scores.parquet"
    score_manifest = json.loads((args.run / "manifest.json").read_text())
    assert score_manifest["status"] == "completed"
    assert checksum(scores_path) == score_manifest["scores_sha256"]
    data = pq.read_table(plot_path)
    ids = data["sample_id"].to_pylist()
    assert len(ids) == len(set(ids)) == 70836
    labels = data["cluster"].to_numpy()
    scores = data["hq_plus_score"].to_numpy()
    assert np.isfinite(scores).all() and (scores > 0).all() and (scores <= 1).all()
    catalog_path = args.clusters / "clusters.parquet"
    catalog = {r["cluster"]: r for r in pq.read_table(catalog_path).to_pylist()}
    summaries = []
    for label in sorted(set(labels)):
        vals = scores[labels == label]
        description = catalog[int(label)]
        assert len(vals) == description["documents"]
        q = np.quantile(vals, [.1, .25, .5, .75, .9, .95])
        summaries.append(dict(cluster=int(label), documents=len(vals),
                              title=description["review_title"], keywords=description["keywords"],
                              mean=float(vals.mean()), q10=float(q[0]), q25=float(q[1]), median=float(q[2]),
                              q75=float(q[3]), q90=float(q[4]), q95=float(q[5]),
                              min=float(vals.min()), max=float(vals.max()),
                              below_001=int((vals < .01).sum()), below_001_share=float((vals < .01).mean()),
                              at_least_05=int((vals >= .5).sum()), at_least_05_share=float((vals >= .5).mean())))
    assigned = [r for r in summaries if r["cluster"] >= 0]
    for field in ["mean", "median"]:
        for rank, row in enumerate(sorted(assigned, key=lambda r: (-r[field], r["cluster"])), 1):
            row[f"rank_by_{field}"] = rank
    best = sorted(assigned, key=lambda r: (-r["median"], r["cluster"]))[:args.per_tail]
    worst = sorted(assigned, key=lambda r: (r["median"], r["cluster"]))[:args.per_tail]
    chosen = best + worst
    selections = {}
    for summary in chosen:
        indices = np.flatnonzero(labels == summary["cluster"])
        ordered = sorted(indices.tolist(), key=lambda i: (scores[i], ids[i]))
        for fraction in [.1, .5, .9]:
            index = ordered[round((len(ordered) - 1) * fraction)]
            assert ids[index] not in selections
            selections[ids[index]] = dict(cluster=summary["cluster"], rank_fraction=fraction,
                                          hq_plus_score=float(scores[index]),
                                          selection_group="highest_medians" if summary in best else "lowest_medians")
    # Scan text in small record batches; do not materialize the full corpus in Python.
    selected_ids = pa.array(list(selections))
    passages = []
    for batch in pq.ParquetFile(scores_path).iter_batches(batch_size=256, columns=[
            "sample_id", "url", "text", "hq_plus_score", "hq_input_tokens", "hq_truncated"]):
        subset = batch.filter(pc.is_in(batch.column("sample_id"), value_set=selected_ids))
        for row in subset.to_pylist():
            assert row["hq_plus_score"] == selections[row["sample_id"]]["hq_plus_score"]
            passages.append(row | selections[row["sample_id"]])
    assert len(passages) == len(selections)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=ENCODER_REVISION,
        cache_dir=str(ROOT / "artifacts/.cache/huggingface/hub"), local_files_only=True)
    for row in passages:
        encoded = tokenizer(row["text"], return_offsets_mapping=True, verbose=False)
        assert len(encoded["input_ids"]) == row["hq_input_tokens"]
        end = encoded["offset_mapping"][510][1] if row["hq_truncated"] else len(row["text"])
        row["scored_passage"] = row["text"][:end]
    passages.sort(key=lambda r: (r["selection_group"], r["cluster"], r["rank_fraction"]))
    args.output.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(summaries), args.output / "cluster_distributions.parquet")
    pq.write_table(pa.Table.from_pylist(passages), args.output / "review_passages.parquet", compression="zstd")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, layout="constrained")
    global_median = float(np.median(scores))
    for ax, selected, title, color in [(axes[0], best, "Highest cluster medians", "#2673b8"),
                                        (axes[1], worst, "Lowest cluster medians", "#dd6b20")]:
        ticks = [f'{r["cluster"]}: {", ".join(r["keywords"][:2])} (n={r["documents"]})' for r in selected]
        ax.boxplot([scores[labels == r["cluster"]] for r in selected], orientation="horizontal",
                   tick_labels=ticks, whis=(10, 90), showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=color, alpha=.45), medianprops=dict(color="black", linewidth=2))
        ax.axvline(global_median, color="#555555", linestyle="--", linewidth=1, label="All retained pages: median")
        ax.set(xscale="log", xlim=(1e-14, 1.2), title=title, xlabel="HQ-Plus score (logarithmic axis)")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    axes[1].legend(loc="lower right", fontsize=9)
    fig.suptitle("Cluster score distributions · selected by median, seed42 clusters", fontsize=15)
    fig.supxlabel("Boxes: 25th–75th percentiles; whiskers: 10th–90th. First 512 tokens scored; cluster ranks are not quality labels.", fontsize=10)
    fig.savefig(args.output / "cluster_distributions.png", dpi=180, facecolor="white")
    fig.savefig(args.output / "cluster_distributions.pdf", dpi=180, facecolor="white")
    plt.close(fig)
    (args.output / "inputs").mkdir()
    shutil.copy2(__file__, args.output / "inputs" / Path(__file__).name)
    manifest = dict(status="computed_pending_text_review", created_at=now(), command=sys.argv,
                    documents=len(ids), assigned_clusters=len(assigned), noise_documents=int((labels == -1).sum()),
                    ranking="Median sigmoid score; mean and >=0.5/<0.01 shares retained; noise excluded from ranking",
                    selected_best=best, selected_worst=worst, reviewed_passages=len(passages),
                    passage_selection="Deterministic nearest empirical 10th/50th/90th score-rank documents per selected cluster; ties broken by sample_id",
                    review_scope="Scored prefix passages only; selected diagnostic examples, not a random contamination audit",
                    inputs={str(p.resolve()):checksum(p) for p in [plot_path,scores_path,catalog_path,Path(__file__)]},
                    validation="Complete unique plot IDs, verified score checksum, cluster counts match catalog, selected scores match full outputs, tokenizer counts match saved counts",
                    synthetic=False)
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps(dict(best=best,worst=worst),indent=2))


if __name__ == "__main__":
    main()
