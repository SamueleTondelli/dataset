"""Compare two completed HQ-Plus sample runs without interpreting labels as truth."""

import argparse
import json
from pathlib import Path
import random
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipelines.score_hq_plus import checksum, write_json


def load_run(path):
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert checksum(path / "scores.parquet") == manifest["scores_sha256"]
    assert checksum(path / "sample.parquet") == manifest["sample"]["sha256"]
    table = pq.read_table(path / "scores.parquet")
    sample = pq.read_table(path / "sample.parquet", columns=["sample_id", "hq_source_row"])
    assert len(table) == manifest["sample"]["documents"]
    assert len(set(table["sample_id"].to_pylist())) == len(table)
    assert table["sample_id"].equals(sample["sample_id"])
    assert table["hq_source_row"].to_pylist() == random.Random(manifest["sample"]["seed"]).sample(
        range(manifest["source"]["documents"]), len(table))
    scores = table["hq_plus_score"].to_numpy()
    logits = table["hq_plus_logit"].to_numpy()
    assert np.isfinite(scores).all() and np.isfinite(logits).all()
    assert ((scores >= 0) & (scores <= 1)).all()
    assert np.allclose(scores, 1 / (1 + np.exp(-logits)), rtol=1e-6, atol=1e-8)
    for threshold, count in manifest["distribution"]["threshold_counts"].items():
        assert int((scores >= float(threshold)).sum()) == count
    assert int(table["hq_truncated"].to_numpy().sum()) == manifest["truncated_documents"]
    return manifest, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retained", type=Path, required=True)
    parser.add_argument("--rejected", type=Path, required=True)
    args = parser.parse_args()
    retained, kept = load_run(args.retained)
    rejected, dropped = load_run(args.rejected)
    assert not set(kept["sample_id"].to_pylist()) & set(dropped["sample_id"].to_pylist())
    for key in ["classifier", "encoder", "text_processing", "batch_size", "source_provenance"]:
        assert retained[key] == rejected[key], f"Incompatible scoring setting: {key}"
    assert retained["source_manifest_sha256"] == rejected["source_manifest_sha256"]
    edges = np.array([0, .01, .1, .5, .9, 1])
    bins, groups = [], []
    for label, table in [("retained", kept), ("rejected", dropped)]:
        scores = table["hq_plus_score"].to_numpy()
        for low, high, count in zip(edges[:-1], edges[1:], np.histogram(scores, edges)[0]):
            bins.append(dict(population=label, lower=float(low), upper=float(high),
                             documents=int(count), percent=float(100 * count / len(scores))))
        if label == "rejected":
            reasons = np.array([Path(p).parent.name for p in table["hq_source_file"].to_pylist()])
            for reason in sorted(set(reasons)):
                mask = reasons == reason
                subset = scores[mask]
                groups.append(dict(rejection_stage=reason, documents=len(subset),
                                   mean=float(subset.mean()), median=float(np.median(subset)),
                                   at_least_05=int((subset >= .5).sum()),
                                   truncated=int(table["hq_truncated"].to_numpy()[mask].sum())))
    report = {"validation": "passed: sampling, unique/disjoint IDs, checksums, row counts, finite scores, sigmoid, thresholds, truncation and matched model/settings",
              "source_runs": {"retained": str(args.retained.resolve()), "rejected": str(args.rejected.resolve())},
              "score_bins": bins, "rejection_stages": groups,
              "retained": retained["distribution"], "rejected": rejected["distribution"],
              "truncated_documents": {"retained": retained["truncated_documents"], "rejected": rejected["truncated_documents"]},
              "interpretation": "Previous filter decisions are not quality ground truth. First 512 tokens only. Rejection stages are sequential first-failure partitions, not independent filter evaluations."}
    write_json(args.rejected / "comparison.json", report)
    pq.write_table(pa.Table.from_pylist(bins), args.rejected / "comparison_bins.parquet")
    pq.write_table(pa.Table.from_pylist(groups), args.rejected / "rejection_stages.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    all_logits = np.concatenate([t["hq_plus_logit"].to_numpy() for t in [kept, dropped]])
    logit_edges = np.linspace(all_logits.min(), all_logits.max(), 61)
    for label, table, color in [("Retained", kept, "#2673b8"), ("Rejected", dropped, "#dd6b20")]:
        scores = table["hq_plus_score"].to_numpy()
        axes[0].hist(table["hq_plus_logit"].to_numpy(), bins=logit_edges, density=True,
                     histtype="step", linewidth=2, color=color, label=label)
        axes[1].plot(np.sort(scores), np.arange(1, len(scores) + 1) / len(scores), color=color, label=label)
    axes[0].set(xlabel="HQ-Plus logit", ylabel="Density")
    axes[1].set(xlabel="HQ-Plus score (log scale)", ylabel="Cumulative fraction", xscale="log", ylim=(0, 1))
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle("HQ-Plus: 5,000 retained vs 5,000 rejected Italian pages (first 512 tokens)")
    fig.tight_layout()
    fig.savefig(args.rejected / "comparison.png", dpi=160)
    plt.close(fig)
    shutil.copy2(__file__, args.rejected / "inputs" / Path(__file__).name)
    print(json.dumps({"validation": report["validation"], "score_bins": bins,
                      "rejection_stages": groups, "rejected": rejected["distribution"],
                      "truncated_documents": report["truncated_documents"]}, indent=2))


if __name__ == "__main__":
    main()
