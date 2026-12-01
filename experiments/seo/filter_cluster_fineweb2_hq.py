"""Apply post-HQ+ quality filters (XLM-R FFN, paired GPT95, Gemma chunk coherence) to the 20k FineWeb2-HQ sample and refit Gemma clusters."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import html
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/dataset-matplotlib")

from datatrove.data import Document
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.seo.cluster_fineweb2_hq import (
    align_text_vectors,
    plot_overview,
    render_text_catalog,
    summarize_text_clusters,
)
from experiments.seo.cluster_pipeline import now, save
from experiments.seo.cluster_retained import ROOT, SEEDS, cluster_fit, stability, write
from experiments.seo.embed_cluster import file_hash
from pipelines.filter_fineweb2 import ASSETS, validate_models
from pipelines.score_filters import ChunkScoreFilter, GPTScoreFilter, _ScoreFilter, _file_info


class XLMRClassifierFilter(_ScoreFilter):
    """Apply the frozen 3-class XLM-R FFN head (argmax == good_text) without the HQ-Plus head."""

    name = "XLM-R FFN classifier"
    score_key = "classifier_score"
    minimum = True

    def __init__(self, checkpoint, *, cache_dir=ROOT / "artifacts/.cache/huggingface/hub",
                 local_files_only=True, **kwargs):
        kwargs.setdefault("inference_batch_size", 8)
        super().__init__(0.0, **kwargs)
        self.checkpoint = Path(checkpoint)
        self.cache_dir = Path(cache_dir)
        self.local_files_only = local_files_only

    def _load(self):
        from experiments.seo.train_classifier import load_model
        from pipelines.hq_plus import XLMREncoder, embedding_metadata

        classifier, saved = load_model(self.checkpoint, self.device, embedding_metadata())
        for key in ("max_length", "dtype", "text_processing"):
            if saved["embedding_model"].get(key) != embedding_metadata()[key]:
                raise ValueError(f"Shared classifier embedding mismatch: {key}")
        if saved["input_dim"] != 768:
            raise ValueError("Shared classifier must use 768D XLM-R features")
        encoder = XLMREncoder(self.device, self.cache_dir, self.local_files_only)
        self._scorer = encoder, classifier

    def load(self):
        if self._scorer is None:
            self._load()

    def _score_batch(self, batch):
        import torch

        self.load()
        encoder, classifier = self._scorer
        scores = []
        with torch.inference_mode():
            for start in range(0, len(batch), self.inference_batch_size):
                group = batch[start:start + self.inference_batch_size]
                vectors, lengths = encoder.embed([doc.text for doc in group])
                probs = classifier(vectors).softmax(-1).cpu()
                for doc, row, length in zip(group, probs, lengths):
                    valid = bool(torch.isfinite(row).all())
                    pred = ("word_salad", "legible_bad", "good_text")[int(row.argmax())] if valid else None
                    score = float(row[2]) if valid else None
                    doc.metadata.update(
                        classifier_prediction=pred,
                        xlmr_input_tokens=int(length),
                        xlmr_scored_tokens=min(int(length), 512),
                        xlmr_truncated=bool(length > 512),
                    )
                    scores.append(score)
        return scores

    def filter_batch(self, batch):
        results = super().filter_batch(batch)
        out = []
        for doc, res in zip(batch, results):
            if res is not True:
                out.append(res)
            elif doc.metadata.get("classifier_prediction") != "good_text":
                out.append((False, "classifier_score"))
            else:
                out.append(True)
        return out

    def configuration(self):
        from pipelines.hq_plus import embedding_metadata

        return super().configuration() | dict(
            encoder=embedding_metadata(),
            checkpoint=_file_info(self.checkpoint),
            classifier_rule="argmax == good_text",
            threshold=None,
            comparison="argmax == good_text",
            local_files_only=self.local_files_only,
        )


def sync_device(device):
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def preload_stage(stage, device):
    sync_device(device)
    t0 = time.perf_counter()
    if hasattr(stage, "load"):
        stage.load()
    elif hasattr(stage, "_load"):
        stage._load()
    elif isinstance(stage, ChunkScoreFilter):
        from pipelines.score_filters import _Encoder
        stage._scorer = _Encoder(stage.encoder, stage.device, stage.cache_dir, stage.local_files_only)
    sync_device(device)
    return time.perf_counter() - t0


def run_post_hq_cascade(rows, stages, *, device, batch_size, progress_path=None, progress_seconds=15.0):
    """Run sequential post-HQ+ filters in fixed batches, measuring exact per-stage timing and drops."""
    stage_stats = {
        name: dict(documents_in=0, characters_in=0, documents_kept=0, documents_rejected=0, seconds=0.0)
        for name, _ in stages
    }
    rejected_reasons = Counter()
    classifier_predictions = Counter()
    decisions = []

    sync_device(device)
    started = time.perf_counter()
    last_report = started

    def emit_progress(processed, force=False):
        nonlocal last_report
        now_t = time.perf_counter()
        if not force and (now_t - last_report) < progress_seconds:
            return
        last_report = now_t
        elapsed = max(now_t - started, 1e-6)
        retained_so_far = sum(1 for d in decisions if d["retained"])
        payload = dict(
            updated_at=now(),
            processed_documents=processed,
            total_documents=len(rows),
            retained_documents=retained_so_far,
            rejected_documents=processed - retained_so_far,
            elapsed_seconds=round(elapsed, 2),
            input_docs_per_second=round(processed / elapsed, 2),
            rejected_reasons=dict(rejected_reasons),
            stage_seconds={k: round(v["seconds"], 2) for k, v in stage_stats.items()},
        )
        if progress_path is not None:
            save(progress_path, payload)
        print(
            f"[{payload['updated_at']}] processed={processed:,}/{len(rows):,} "
            f"retained={retained_so_far:,} rejected={processed - retained_so_far:,} "
            f"rate={payload['input_docs_per_second']:.2f} docs/s elapsed={elapsed:.1f}s "
            f"reasons={json.dumps(dict(rejected_reasons), sort_keys=True)}",
            flush=True,
        )

    for start in range(0, len(rows), batch_size):
        slice_rows = rows[start:start + batch_size]
        docs = [Document(id=r["sample_id"], text=r["text"], metadata=dict(index=start + i))
                for i, r in enumerate(slice_rows)]
        active = list(docs)
        outcomes = {}

        for name, stage in stages:
            if not active:
                break
            chars_in = sum(len(d.text) for d in active)
            sync_device(device)
            t0 = time.perf_counter()
            results = stage.filter_batch(active)
            sync_device(device)
            dt = time.perf_counter() - t0
            if len(results) != len(active):
                raise ValueError(f"{name} returned {len(results)} decisions for {len(active)} docs")

            st = stage_stats[name]
            st["documents_in"] += len(active)
            st["characters_in"] += chars_in
            st["seconds"] += dt

            kept = []
            for doc, result in zip(active, results):
                if name == "classifier":
                    classifier_predictions[doc.metadata.get("classifier_prediction") or "invalid"] += 1
                keep, reason = result if isinstance(result, tuple) else (result, None)
                if keep:
                    kept.append(doc)
                else:
                    reason = reason or name
                    if name == "classifier" and reason == "classifier_score":
                        pred = doc.metadata.get("classifier_prediction") or "unknown"
                        rejected_reasons[f"classifier/{pred}"] += 1
                    else:
                        rejected_reasons[f"{name}/{reason}"] += 1
                    outcomes[doc.id] = (False, name, reason)
            st["documents_kept"] += len(kept)
            st["documents_rejected"] += len(active) - len(kept)
            active = kept

        for doc in active:
            outcomes[doc.id] = (True, None, None)

        for row, doc in zip(slice_rows, docs):
            retained, rej_stage, rej_reason = outcomes[doc.id]
            meta = doc.metadata
            decisions.append(dict(
                sample_id=row["sample_id"],
                part_file=row["part_file"],
                source_shard=row["source_shard"],
                source_row=row["source_row"],
                char_length=row["char_length"],
                original_cluster_seed42=row["original_cluster_seed42"],
                retained=bool(retained),
                rejected_stage=rej_stage,
                filter_reason=rej_reason,
                classifier_score=meta.get("classifier_score"),
                classifier_prediction=meta.get("classifier_prediction"),
                xlmr_input_tokens=meta.get("xlmr_input_tokens"),
                xlmr_scored_tokens=meta.get("xlmr_scored_tokens"),
                xlmr_truncated=meta.get("xlmr_truncated"),
                gpt_score=meta.get("gpt_score"),
                chunk_distance=meta.get("chunk_distance"),
                chunk_count=meta.get("chunk_count"),
                chunk_score_status=meta.get("chunk_score_status"),
                text=row["text"],
            ))
        emit_progress(start + len(slice_rows))

    sync_device(device)
    filtering_seconds = time.perf_counter() - started
    emit_progress(len(rows), force=True)

    for st in stage_stats.values():
        sec = max(st["seconds"], 1e-9)
        st["docs_per_second"] = st["documents_in"] / sec
        st["chars_per_second"] = st["characters_in"] / sec

    return decisions, stage_stats, dict(rejected_reasons), dict(classifier_predictions), filtering_seconds


def plot_retention_overview(output, coords, decisions, orig_summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    order = np.random.default_rng(42).permutation(len(decisions))
    status = np.array([
        "retained" if d["retained"] else d["rejected_stage"]
        for d in decisions
    ])
    palette = {
        "retained": (0.18, 0.50, 0.72, 0.35),
        "classifier": (0.85, 0.16, 0.16, 0.85),
        "gpt": (0.95, 0.56, 0.08, 0.85),
        "chunk": (0.58, 0.25, 0.75, 0.70),
    }
    # Panel 1: retained in background, dropped on top so drops are visible
    for key, size in [("retained", 2), ("chunk", 4), ("gpt", 5), ("classifier", 6)]:
        mask = status == key
        if mask.any():
            axes[0].scatter(*coords[mask].T, color=palette[key], s=size, linewidths=0, rasterized=True)
    counts = Counter(status.tolist())
    axes[0].legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", color=palette[k][:3], markersize=6,
                   label=f"{label} ({counts.get(k, 0):,})")
            for k, label in [
                ("retained", "Retained"),
                ("classifier", "Dropped: XLM-R FFN"),
                ("gpt", "Dropped: GPT95"),
                ("chunk", "Dropped: Chunk >0.10"),
            ]
        ],
        frameon=True,
        fontsize=9,
        loc="best",
    )
    axes[0].set_title("Filter outcome on original 20k UMAP2 map")

    # Panel 2: per-original-cluster retention fraction
    orig_labels = np.array([d["original_cluster_seed42"] for d in decisions])
    ret_bool = np.array([d["retained"] for d in decisions], dtype=np.float32)
    cluster_ret = {}
    for cid in set(orig_labels.tolist()):
        m = orig_labels == cid
        cluster_ret[cid] = float(ret_bool[m].mean())
    noise_mask = orig_labels < 0
    assigned_mask = ~noise_mask
    if noise_mask.any():
        axes[1].scatter(*coords[noise_mask].T, color=(0.78, 0.80, 0.83, 0.25), s=2, linewidths=0, rasterized=True)
    if assigned_mask.any():
        idx = np.flatnonzero(assigned_mask)
        idx = idx[np.random.default_rng(42).permutation(len(idx))]
        vals = np.array([cluster_ret[int(orig_labels[i])] for i in idx], dtype=np.float32)
        artist = axes[1].scatter(*coords[idx].T, c=vals, vmin=0.0, vmax=1.0, cmap="RdYlGn", s=3, alpha=0.8, linewidths=0, rasterized=True)
        fig.colorbar(artist, ax=axes[1], label="Cluster retention fraction", shrink=0.7)
    # Annotate lowest-retention original clusters (top 15 lowest retention)
    lowest = sorted([(cluster_ret[c], c) for c in cluster_ret if c >= 0])[:15]
    for rate, cid in lowest:
        loc = np.median(coords[orig_labels == cid], axis=0)
        axes[1].text(*loc, f"{cid} ({rate:.0%})", fontsize=7.5,
                     bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=0.6))
    axes[1].set_title("Original seed42 cluster retention rate (lowest 15 labeled)")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("Original 20k UMAP display 1")
        ax.set_ylabel("Original 20k UMAP display 2")

    fig.suptitle(
        f"FineWeb2-HQ 20k post-HQ+ filtering · {counts.get('retained', 0):,} retained / {len(decisions) - counts.get('retained', 0):,} dropped",
        fontsize=15,
    )
    fig.savefig(output / "retention_overview.png", dpi=180, facecolor="white")
    plt.close(fig)


def plot_filtered_overview(output, retained_rows, labels, coordinates, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(20, 7), constrained_layout=True)
    order = np.random.default_rng(42).permutation(len(retained_rows))
    colors = np.array([
        (0.75, 0.77, 0.80, 0.25) if c < 0 else plt.get_cmap("turbo")((int(c) * 0.618034) % 1.0)
        for c in labels
    ])
    axes[0].scatter(*coordinates[order].T, c=colors[order], s=3, linewidths=0, rasterized=True)
    for row in sorted([r for r in summaries if r["cluster"] >= 0], key=lambda r: -r["documents"])[:25]:
        loc = np.median(coordinates[labels == row["cluster"]], axis=0)
        axes[0].text(*loc, str(row["cluster"]), fontsize=8,
                     bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.7))
    n_clusters = len(set(labels) - {-1})
    assigned_pct = 100.0 * float(np.mean(labels >= 0))
    axes[0].set_title(f"New seed42 clusters ({n_clusters} groups · {assigned_pct:.1f}% assigned · gray = noise)")

    short = np.array([r["chunk_score_status"] != "scored" for r in retained_rows])
    axes[1].scatter(*coordinates[order].T, c=np.where(short[order], "#dc7633", "#317f9a"),
                    s=3, alpha=0.55, linewidths=0, rasterized=True)
    axes[1].set_title(f"Orange = chunk abstained ({int(short.sum()):,})")

    gpt = np.array([r["gpt_score"] for r in retained_rows], dtype=np.float64)
    artist = axes[2].scatter(*coordinates[order].T, c=gpt[order], vmin=-2.0, vmax=-0.0656348421,
                             cmap="viridis", s=3, alpha=0.65, linewidths=0, rasterized=True)
    axes[2].set_title("GPT score · all pass frozen GPT95")
    fig.colorbar(artist, ax=axes[2], label="H_good − H_salad (bits/token)", shrink=0.7)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP display 1")
        ax.set_ylabel("UMAP display 2")

    fig.suptitle(
        f"Gemma · {len(retained_rows):,} post-HQ+ filtered FineWeb2-HQ Italian documents · UMAP10 + leaf HDBSCAN",
        fontsize=17,
    )
    fig.supxlabel(
        "Separate 2D UMAP is display only. Clustering uses 10D UMAP; no PCA. Geometry does not establish text quality.",
        fontsize=11,
    )
    fig.savefig(output / "overview.png", dpi=180, facecolor="white")
    plt.close(fig)


def original_cluster_retention_table(decisions, new_labels_lookup, orig_summaries):
    orig_kw = {s["cluster"]: s["keywords"] for s in orig_summaries}
    by_orig = defaultdict(list)
    for d in decisions:
        by_orig[d["original_cluster_seed42"]].append(d)
    rows = []
    for cid in sorted(by_orig):
        group = by_orig[cid]
        total = len(group)
        ret = [d for d in group if d["retained"]]
        drop_counts = Counter()
        for d in group:
            if not d["retained"]:
                if d["rejected_stage"] == "classifier":
                    drop_counts[f"classifier/{d['classifier_prediction']}"] += 1
                else:
                    drop_counts[f"{d['rejected_stage']}/{d['filter_reason']}"] += 1
        new_overlaps = Counter(new_labels_lookup[d["sample_id"]] for d in ret)
        rows.append(dict(
            original_cluster=int(cid),
            original_documents=total,
            retained_documents=len(ret),
            dropped_documents=total - len(ret),
            retention_fraction=len(ret) / total,
            dropped_classifier_word_salad=drop_counts["classifier/word_salad"],
            dropped_classifier_legible_bad=drop_counts["classifier/legible_bad"],
            dropped_gpt=drop_counts["gpt/gpt_score"],
            dropped_chunk=drop_counts["chunk/chunk_distance"],
            keywords=orig_kw.get(cid, []),
            top_new_clusters=[dict(cluster=int(k), documents=int(v)) for k, v in new_overlaps.most_common(5)],
        ))
    return rows


def run(args):
    import torch

    if args.filter_output.exists() or args.cluster_output.exists():
        raise ValueError("Output directories must not already exist")

    source_dir = args.source_run.resolve()
    source_manifest = json.loads((source_dir / "manifest.json").read_text())
    if source_manifest.get("status") != "completed":
        raise ValueError("Source 20k clustering run is not completed")

    samples_path = source_dir / "samples.parquet"
    embeddings_path = source_dir / "embeddings.parquet"
    orig_assign_path = source_dir / "assignments_seed42.parquet"
    orig_display_path = source_dir / "display.parquet"
    orig_clusters_path = source_dir / "clusters.parquet"
    for p in (samples_path, embeddings_path, orig_assign_path, orig_display_path, orig_clusters_path):
        rel = str(p.relative_to(source_dir))
        if file_hash(p) != source_manifest["outputs"][rel]:
            raise ValueError(f"Source checksum mismatch: {p}")

    # Validate frozen model bundle via pipelines.filter_fineweb2.validate_models
    model_args = argparse.Namespace(
        classifier_checkpoint=args.classifier_checkpoint,
        gpt_model_dir=args.gpt_model_dir,
        policy_manifest=args.policy_manifest,
    )
    policy, classifier_manifest_path, gpt_manifest_path = validate_models(model_args)

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False

    samples = pq.read_table(samples_path)
    orig_assign = pq.read_table(orig_assign_path, columns=["sample_id", "cluster"])
    orig_display = pq.read_table(orig_display_path)
    orig_summaries = pq.read_table(orig_clusters_path).to_pylist()
    if orig_assign["sample_id"].to_pylist() != samples["sample_id"].to_pylist():
        raise ValueError("Original assignment sample_id mismatch")
    if orig_display["sample_id"].to_pylist() != samples["sample_id"].to_pylist():
        raise ValueError("Original display sample_id mismatch")

    if args.limit is not None:
        samples = samples.slice(0, args.limit)
        orig_assign = orig_assign.slice(0, args.limit)
        orig_display = orig_display.slice(0, args.limit)

    rows = samples.to_pylist()
    orig_clusters_col = orig_assign["cluster"].to_pylist()
    for row, cid in zip(rows, orig_clusters_col):
        row["original_cluster_seed42"] = int(cid)

    orig_coords = np.column_stack([orig_display["x"].to_numpy(), orig_display["y"].to_numpy()])

    args.filter_output.mkdir(parents=True, exist_ok=False)
    filter_inputs = args.filter_output / "inputs"
    filter_inputs.mkdir()
    code_files = [
        Path(__file__),
        ROOT / "pipelines/filter_fineweb2.py",
        ROOT / "pipelines/score_filters.py",
        ROOT / "pipelines/hq_plus.py",
        ROOT / "experiments/seo/cluster_fineweb2_hq.py",
        ROOT / "experiments/seo/cluster_retained.py",
        ROOT / "pyproject.toml",
        ROOT / "uv.lock",
    ]
    for p in code_files:
        shutil.copyfile(p, filter_inputs / p.name)
    shutil.copyfile(source_dir / "manifest.json", filter_inputs / "source_20k_manifest.json")
    shutil.copyfile(classifier_manifest_path, filter_inputs / "classifier_manifest.json")
    shutil.copyfile(gpt_manifest_path, filter_inputs / "gpt_manifest.json")
    shutil.copyfile(args.policy_manifest, filter_inputs / "policy_manifest.json")

    stages = [
        ("classifier", XLMRClassifierFilter(
            args.classifier_checkpoint,
            device=args.device,
            batch_size=args.batch_size,
            inference_batch_size=args.inference_batch_size,
            cache_dir=args.model_cache_dir,
            local_files_only=True,
        )),
        ("gpt", GPTScoreFilter(
            args.gpt_model_dir,
            max_score=policy["gpt_cut"],
            device=args.device,
            batch_size=args.batch_size,
            inference_batch_size=args.inference_batch_size,
        )),
        ("chunk", ChunkScoreFilter(
            max_score=policy["chunk_cut"],
            device=args.device,
            batch_size=args.batch_size,
            inference_batch_size=args.inference_batch_size,
            cache_dir=args.model_cache_dir,
            local_files_only=True,
        )),
    ]

    filter_manifest_path = args.filter_output / "manifest.json"
    filter_manifest = dict(
        status="running",
        started_at=now(),
        command=shlex.join([
            "uv", "run", "--offline", "--no-sync", "--group", "embeddings", "--group", "gpt",
            "python", "-u", "-m", "experiments.seo.filter_cluster_fineweb2_hq", *sys.argv[1:],
        ]),
        source_run=str(source_dir),
        source_sample_sha256=file_hash(samples_path),
        source_embeddings_sha256=file_hash(embeddings_path),
        provenance=source_manifest["provenance"],
        policy=policy,
        stages_applied=[name for name, _ in stages],
        omitted_upstream_stages=["baseline (text-only FineWeb2-HQ lacks URL/language_score)", "hq_plus_score (already upstream FineWeb2-HQ)"],
        parameters=dict(
            limit=args.limit,
            device=args.device,
            batch_size=args.batch_size,
            inference_batch_size=args.inference_batch_size,
            threads=args.threads,
            smoke=bool(args.smoke),
        ),
        filters=[stage.configuration() for _, stage in stages],
        packages={p: version(p) for p in [
            "torch", "transformers", "sentencepiece", "datatrove",
            "numpy", "pyarrow", "umap-learn", "pynndescent", "scikit-learn", "matplotlib",
        ]},
    )
    save(filter_manifest_path, filter_manifest)

    # Pre-load models and time loading separately from steady-state filtering
    load_times = {}
    for name, stage in stages:
        load_times[name] = preload_stage(stage, args.device)
        print(f"Loaded {name} in {load_times[name]:.2f}s", flush=True)
    total_load_seconds = sum(load_times.values())

    decisions, stage_stats, rejected_reasons, classifier_preds, filtering_seconds = run_post_hq_cascade(
        rows,
        stages,
        device=args.device,
        batch_size=args.batch_size,
        progress_path=args.filter_output / "progress.json",
        progress_seconds=args.progress_seconds,
    )
    total_wall_seconds = total_load_seconds + filtering_seconds

    # Free filter models from GPU before clustering
    del stages
    if args.device == "cuda":
        torch.cuda.empty_cache()

    retained_rows = [d for d in decisions if d["retained"]]
    rejected_rows = [d for d in decisions if not d["retained"]]
    total_chars = sum(d["char_length"] for d in decisions)
    retained_chars = sum(d["char_length"] for d in retained_rows)
    chunk_abstained = sum(d["chunk_score_status"] == "fewer_than_two_chunks" for d in retained_rows)

    # Diagnostic only (not applied as filter): text-only baseline checks
    diag_baseline = dict(
        too_short_lt_500=sum(d["char_length"] < 500 for d in decisions),
        too_long_gt_50000=sum(d["char_length"] > 50_000 for d in decisions),
        non_alnum_gt_030=sum((sum(not c.isalnum() for c in d["text"]) / d["char_length"]) > 0.30 for d in decisions),
        retained_too_short_lt_500=sum(d["char_length"] < 500 for d in retained_rows),
        retained_too_long_gt_50000=sum(d["char_length"] > 50_000 for d in retained_rows),
        retained_non_alnum_gt_030=sum((sum(not c.isalnum() for c in d["text"]) / d["char_length"]) > 0.30 for d in retained_rows),
    )

    write(args.filter_output / "decisions.parquet", decisions)
    if retained_rows:
        write(args.filter_output / "retained.parquet", retained_rows)
    if rejected_rows:
        write(args.filter_output / "rejected.parquet", rejected_rows)

    throughput = dict(
        model_load_seconds=total_load_seconds,
        model_load_by_stage=load_times,
        filtering_seconds=filtering_seconds,
        total_wall_seconds=total_wall_seconds,
        steady_state_input_docs_per_second=len(decisions) / max(filtering_seconds, 1e-9),
        steady_state_input_chars_per_second=total_chars / max(filtering_seconds, 1e-9),
        steady_state_retained_docs_per_second=len(retained_rows) / max(filtering_seconds, 1e-9),
        steady_state_retained_chars_per_second=retained_chars / max(filtering_seconds, 1e-9),
        wall_input_docs_per_second=len(decisions) / max(total_wall_seconds, 1e-9),
        wall_input_chars_per_second=total_chars / max(total_wall_seconds, 1e-9),
        projected_hours_per_10b_chars_steady_state=(10_000_000_000 / (total_chars / max(filtering_seconds, 1e-9))) / 3600.0,
        per_stage=stage_stats,
    )
    summary = dict(
        counts=dict(
            input_documents=len(decisions),
            input_characters=total_chars,
            after_classifier=stage_stats["classifier"]["documents_kept"],
            after_gpt=stage_stats["gpt"]["documents_kept"],
            after_chunk=stage_stats["chunk"]["documents_kept"],
            retained_documents=len(retained_rows),
            retained_characters=retained_chars,
            dropped_documents=len(rejected_rows),
            dropped_characters=total_chars - retained_chars,
            retained_document_fraction=len(retained_rows) / len(decisions),
            retained_character_fraction=retained_chars / total_chars,
            chunk_abstained_retained=chunk_abstained,
            chunk_scored_retained=len(retained_rows) - chunk_abstained,
        ),
        classifier_predictions=classifier_preds,
        rejected=rejected_reasons,
        diagnostic_text_baseline=diag_baseline,
        throughput=throughput,
    )
    save(args.filter_output / "summary.json", summary)
    filter_manifest.update(
        status="completed",
        finished_at=now(),
        result=summary,
        outputs={
            str(p.relative_to(args.filter_output)): file_hash(p)
            for p in sorted(args.filter_output.rglob("*"))
            if p.is_file() and p != filter_manifest_path and p.suffix != ".log"
        },
    )
    save(filter_manifest_path, filter_manifest)
    print("=== FILTERING SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    # --- Refit Gemma clustering on retained documents, reusing verified 768D vectors ---
    args.cluster_output.mkdir(parents=True, exist_ok=False)
    cluster_inputs = args.cluster_output / "inputs"
    cluster_inputs.mkdir()
    for p in code_files:
        shutil.copyfile(p, cluster_inputs / p.name)
    shutil.copyfile(filter_manifest_path, cluster_inputs / "filter_manifest.json")

    vectors, chunks, tokens = align_text_vectors(retained_rows, pq.read_table(embeddings_path))
    if vectors.shape != (len(retained_rows), 768) or not np.isfinite(vectors).all():
        raise ValueError("Invalid aligned vectors")
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=2e-6)

    cluster_manifest_path = args.cluster_output / "manifest.json"
    cluster_manifest = dict(
        status="clustering",
        started_at=now(),
        documents=len(retained_rows),
        source_documents=len(decisions),
        total_characters=retained_chars,
        filter_run=str(args.filter_output.resolve()),
        embeddings_source=str(embeddings_path),
        embeddings_sha256=file_hash(embeddings_path),
        provenance=source_manifest["provenance"],
        policy=policy,
        embedding_model=source_manifest["embedding_model"],
        method=source_manifest["method"],
        results={},
    )
    save(cluster_manifest_path, cluster_manifest)

    labels_by_seed, probabilities, coordinates, neighbors = {}, {}, None, None
    for seed in SEEDS:
        start = time.monotonic()
        reduced, labels, probs, display, graph = cluster_fit(
            vectors, seed, epochs=30 if args.smoke else None, display=seed == 42,
        )
        if not np.isfinite(reduced).all() or not np.isfinite(probs).all() or not ((probs >= 0) & (probs <= 1)).all():
            raise ValueError("Invalid clustering output")
        labels_by_seed[seed], probabilities[seed] = labels, probs
        if display is not None:
            coordinates, neighbors = display, graph
        pq.write_table(
            pa.table(dict(
                sample_id=[r["sample_id"] for r in retained_rows],
                part_file=[r["part_file"] for r in retained_rows],
                source_shard=[r["source_shard"] for r in retained_rows],
                source_row=[r["source_row"] for r in retained_rows],
                cluster=labels,
                probability=probs,
                umap_embedding=pa.FixedSizeListArray.from_arrays(pa.array(reduced.ravel()), 10),
            )),
            args.cluster_output / f"assignments_seed{seed}.parquet",
            compression="zstd",
        )
        cluster_manifest["results"][str(seed)] = dict(
            clusters=len(set(labels) - {-1}),
            noise_documents=int((labels < 0).sum()),
            assigned_fraction=float((labels >= 0).mean()),
            seconds=time.monotonic() - start,
        )
        save(cluster_manifest_path, cluster_manifest)
        print(f"Seed {seed}: {json.dumps(cluster_manifest['results'][str(seed)])}", flush=True)

    consistency, matches = stability(labels_by_seed[42], labels_by_seed[43])
    assigned_count_42 = int((labels_by_seed[42] >= 0).sum())
    consistency["assigned_mass_jaccard_ge_07"] = float(
        sum(m["documents"] for m in matches if m["jaccard"] >= 0.7) / max(1, assigned_count_42)
    )
    cluster_manifest["stability"] = consistency
    if matches:
        write(args.cluster_output / "seed_matches.parquet", matches)
    else:
        pq.write_table(
            pa.table(dict(
                cluster=pa.array([], type=pa.int64()),
                documents=pa.array([], type=pa.int64()),
                matched_cluster=pa.array([], type=pa.int64()),
                overlap=pa.array([], type=pa.int64()),
                jaccard=pa.array([], type=pa.float64()),
                noise_in_other=pa.array([], type=pa.int64()),
            )),
            args.cluster_output / "seed_matches.parquet",
            compression="zstd",
        )

    summaries, examples = summarize_text_clusters(
        retained_rows, vectors, chunks, tokens, labels_by_seed[42], probabilities[42], matches,
    )
    for s in summaries:
        idx = np.flatnonzero(labels_by_seed[42] == s["cluster"])
        s["median_gpt_score"] = float(np.median([retained_rows[i]["gpt_score"] for i in idx]))
        s["chunk_abstained"] = int(sum(retained_rows[i]["chunk_score_status"] != "scored" for i in idx))
        orig_overlaps = Counter(retained_rows[i]["original_cluster_seed42"] for i in idx)
        s["original_20k_clusters"] = [dict(cluster=int(c), documents=int(n)) for c, n in orig_overlaps.most_common(5)]

    write(args.cluster_output / "clusters.parquet", summaries)
    write(args.cluster_output / "examples.parquet", examples)
    pq.write_table(
        pa.table(dict(sample_id=[r["sample_id"] for r in retained_rows], x=coordinates[:, 0], y=coordinates[:, 1])),
        args.cluster_output / "display.parquet",
        compression="zstd",
    )

    new_labels_lookup = {r["sample_id"]: int(c) for r, c in zip(retained_rows, labels_by_seed[42])}
    retention_table = original_cluster_retention_table(decisions, new_labels_lookup, orig_summaries)
    write(args.cluster_output / "original_cluster_retention.parquet", retention_table)

    render_text_catalog(
        args.cluster_output,
        summaries,
        examples,
        title=f"Gemma clusters · {len(retained_rows):,} post-HQ+ filtered FineWeb2-HQ Italian documents",
    )
    plot_filtered_overview(args.cluster_output, retained_rows, labels_by_seed[42], coordinates, summaries)
    plot_retention_overview(args.cluster_output, orig_coords, decisions, orig_summaries)

    assigned = labels_by_seed[42] >= 0
    cluster_manifest["neighbor_agreement"] = (
        float(np.mean(labels_by_seed[42][neighbors[assigned, 1:11]] == labels_by_seed[42][assigned, None]))
        if assigned.any()
        else None
    )
    short = np.array([r["chunk_score_status"] != "scored" for r in retained_rows])
    cluster_manifest["chunk_status"] = {
        name: dict(documents=int(mask.sum()), assigned_seed42=int((assigned & mask).sum()))
        for name, mask in [("abstained", short), ("scored", ~short)]
    }
    cluster_manifest["validation"] = dict(
        exact_source_ids_and_text=True,
        unit_vectors=True,
        finite_coordinates=True,
        valid_probabilities=True,
        reused_verified_embeddings=True,
    )
    cluster_manifest.update(status="completed", finished_at=now())
    cluster_manifest["outputs"] = {
        str(p.relative_to(args.cluster_output)): file_hash(p)
        for p in sorted(args.cluster_output.rglob("*"))
        if p.is_file() and p != cluster_manifest_path and p.suffix != ".log"
    }
    save(cluster_manifest_path, cluster_manifest)
    print(json.dumps(dict(status="completed", retained=len(retained_rows), stability=consistency)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=ROOT / "artifacts/fineweb2-hq-20k-clusters")
    parser.add_argument("--filter-output", type=Path, required=True)
    parser.add_argument("--cluster-output", type=Path, required=True)
    parser.add_argument("--classifier-checkpoint", type=Path, default=ASSETS / "classifier/model.pt")
    parser.add_argument("--gpt-model-dir", type=Path, default=ASSETS / "gpt")
    parser.add_argument("--policy-manifest", type=Path, default=ASSETS / "policy.json")
    parser.add_argument("--model-cache-dir", type=Path, default=ROOT / "artifacts/.cache/huggingface/hub")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--inference-batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--progress-seconds", type=float, default=15.0)
    parser.add_argument("--limit", type=int, help="Optional prefix for smoke check")
    parser.add_argument("--smoke", action="store_true", help="Reduced UMAP epochs (30) for smoke check")
    args = parser.parse_args()
    if args.inference_batch_size > 8 or args.batch_size <= 0:
        parser.error("batch-size must be positive and inference-batch-size <= 8")
    run(args)


if __name__ == "__main__":
    main()
