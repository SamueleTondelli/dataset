"""Sample pages and score their first XLM-R context with HQ-Plus.

Run with uv run --no-sync python -m pipelines.score_hq_plus --output <new-dir>.
Source text is preserved. Scores describe at most 512 tokens per document.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer
from pipelines.hq_plus import (MODEL, MODEL_REVISION, ENCODER, ENCODER_REVISION,
                               BinaryClassifier, tokenize_batch, mean_pool)


ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def distribution(scores, logits, output, label="retained"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    edges = np.linspace(0, 1, 21)
    counts, _ = np.histogram(scores, bins=edges)
    pq.write_table(pa.table({
        "lower": edges[:-1], "upper": edges[1:], "documents": counts,
        "fraction": counts / len(scores),
    }), output / "histogram.parquet")
    levels = [0, .01, .05, .10, .25, .50, .75, .90, .95, .99, 1]
    summary = {"documents": len(scores), "score_mean": float(np.mean(scores)),
               "score_std": float(np.std(scores)),
               "score_quantiles": dict(zip(map(str, levels), np.quantile(scores, levels).tolist())),
               "logit_quantiles": dict(zip(map(str, levels), np.quantile(logits, levels).tolist())),
               "threshold_counts": {str(t): int(np.sum(scores >= t))
                                    for t in [.01, .05, .1, .25, .5, .75, .9, .95, .99]},
               "interpretation": "Sigmoid classifier outputs; not calibrated probabilities of document quality. First 512 tokens only."}
    write_json(output / "distribution.json", summary)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(scores, bins=edges, edgecolor="white")
    axes[0].set(xlabel="HQ-Plus score (sigmoid)", ylabel="Documents", xlim=(0, 1))
    axes[1].hist(logits, bins=50, edgecolor="white")
    axes[1].set(xlabel="HQ-Plus logit", ylabel="Documents")
    fig.suptitle(f"HQ-Plus: {len(scores):,} random {label} Italian pages (first 512 tokens)")
    fig.tight_layout()
    fig.savefig(output / "distribution.png", dpi=160)
    plt.close(fig)
    return summary


def run(args, metadata):
    output = args.output
    tables, sources = [], []
    for path in args.source:
        table = pq.read_table(path)
        sources.append({"path": str(path), "sha256": checksum(path), "documents": len(table)})
        table = table.append_column("hq_source_file", pa.array([str(path)] * len(table)))
        table = table.append_column("hq_source_file_row", pa.array(range(len(table)), type=pa.int64()))
        tables.append(table)
    source = pa.concat_tables(tables, promote_options="default")
    del tables, table
    if len(set(source.column("sample_id").to_pylist())) != len(source):
        raise ValueError("Source union contains duplicate document IDs")
    if not 0 < args.sample_size <= len(source):
        raise ValueError("Sample size must be positive and no larger than the source")
    indices = random.Random(args.seed).sample(range(len(source)), args.sample_size)
    sample = source.take(pa.array(indices, type=pa.int64()))
    source_documents = len(source)
    del source
    sample = sample.append_column("hq_source_row", pa.array(indices, type=pa.int64()))
    if len(set(sample.column("sample_id").to_pylist())) != args.sample_size:
        raise ValueError("Sample contains duplicate document IDs")
    pq.write_table(sample, output / "sample.parquet", compression="zstd")
    metadata.update(source={"files": sources, "documents": source_documents},
                    sample={"documents": len(sample), "seed": args.seed,
                            "method": "Python random.Random.sample, uniform without replacement",
                            "sha256": checksum(output / "sample.parquet")})
    metadata["stage"] = "loading_models"
    write_json(output / "manifest.json", metadata)
    print(f"Sampled {len(sample)} / {source_documents} pages; loading pinned models", flush=True)
    cache = str(ROOT / "artifacts/.cache/huggingface/hub")
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=ENCODER_REVISION, cache_dir=cache)
    encoder = AutoModel.from_pretrained(
        ENCODER, revision=ENCODER_REVISION, cache_dir=cache,
        dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(args.device).eval()
    weights = hf_hub_download(MODEL, "model.pt", revision=MODEL_REVISION, cache_dir=cache)
    classifier = BinaryClassifier()
    classifier.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    classifier.to(args.device).eval()
    metadata["classifier"]["weights_sha256"] = checksum(weights)
    metadata["gpu"] = torch.cuda.get_device_name() if args.device == "cuda" else None
    @torch.inference_mode()
    def predict(rows):
        inputs = tokenizer.pad({"input_ids": rows}, padding=True, return_tensors="pt").to(args.device)
        hidden = encoder(**inputs).last_hidden_state.float()
        pooled = mean_pool(hidden, inputs["attention_mask"])
        return classifier(pooled).float().cpu().numpy()

    # Small pilot checks finite inference and padding-independent pooling before the full run.
    pilot_rows, _ = tokenize_batch(tokenizer, sample.slice(0, 2).column("text").to_pylist())
    pilot = predict(pilot_rows)
    singles = np.concatenate([predict([row]) for row in pilot_rows])
    if not np.isfinite(pilot).all() or not np.allclose(
            torch.sigmoid(torch.tensor(pilot)).numpy(),
            torch.sigmoid(torch.tensor(singles)).numpy(), atol=.02, rtol=0):
        raise ValueError("Pilot failed: nonfinite scores or excessive batching drift")
    metadata["pilot"] = {"documents": len(pilot), "logits": pilot.tolist(),
                         "single_logits": singles.tolist(), "passed": True,
                         "batch_score_absolute_tolerance": .02}
    del pilot_rows
    metadata["truncated_documents"] = 0
    metadata["tokenization_batch_size"] = args.batch_size
    metadata["stage"] = "scoring"
    write_json(output / "manifest.json", metadata)
    print(f"Pilot passed; scoring {len(sample)} pages on {args.device}", flush=True)
    logits = np.empty(len(sample), dtype=np.float32)
    started = time.monotonic()
    with pq.ParquetWriter(output / "scores.parquet", sample.schema
                         .append(pa.field("hq_plus_logit", pa.float32()))
                         .append(pa.field("hq_plus_score", pa.float32()))
                         .append(pa.field("hq_input_tokens", pa.int64()))
                         .append(pa.field("hq_scored_tokens", pa.int64()))
                         .append(pa.field("hq_truncated", pa.bool_())), compression="zstd") as writer:
        for start in range(0, len(sample), args.batch_size):
            end = min(start + args.batch_size, len(sample))
            batch = sample.slice(start, end - start)
            encoded, lengths = tokenize_batch(tokenizer, batch.column("text").to_pylist())
            batch_logits = predict(encoded)
            metadata["truncated_documents"] += int(np.sum(lengths > 512))
            if not np.isfinite(batch_logits).all():
                raise ValueError(f"Nonfinite logits at sample row {start}")
            logits[start:end] = batch_logits
            scores = torch.sigmoid(torch.from_numpy(batch_logits)).numpy()
            for name, values in [("hq_plus_logit", batch_logits), ("hq_plus_score", scores),
                                 ("hq_input_tokens", lengths),
                                 ("hq_scored_tokens", np.minimum(lengths, 512)),
                                 ("hq_truncated", lengths > 512)]:
                batch = batch.append_column(name, pa.array(values))
            writer.write_table(batch)
            write_json(output / "progress.json", {"status": "running", "updated_at": now(),
                       "scored": end, "total": len(sample), "scoring_seconds": time.monotonic() - started})
            if start == 0 or end % 128 == 0 or end == len(sample):
                print(f"Scored {end}/{len(sample)} ({time.monotonic()-started:.1f}s)", flush=True)
    if pq.ParquetFile(output / "scores.parquet").metadata.num_rows != args.sample_size:
        raise ValueError("Output row count mismatch")
    scores = torch.sigmoid(torch.from_numpy(logits)).numpy()
    summary = distribution(scores, logits, output, args.label)
    metadata.update(status="completed", stage="completed", finished_at=now(),
                    distribution=summary, scores_sha256=checksum(output / "scores.parquet"))
    write_json(output / "manifest.json", metadata)
    write_json(output / "progress.json", {"status": "completed", "scored": len(sample),
                                         "total": len(sample), "updated_at": now()})
    print("Completed scoring and saved distribution.json / distribution.png", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, nargs="+", default=[ROOT / "artifacts/fw2-gpt95-chunk10-100k/retained/000_00000.parquet"])
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--label", default="retained")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    args.output = args.output.resolve()
    args.source = [path.resolve() for path in args.source]
    if len(set(args.source)) != len(args.source):
        parser.error("Source files must be distinct")
    if args.source_manifest is None:
        args.source_manifest = args.source[0].parent.parent / "manifest.json"
    args.source_manifest = args.source_manifest.resolve()
    provenance = json.loads(args.source_manifest.read_text())["provenance"]
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    metadata = {"status": "running", "stage": "sampling", "started_at": now(), "pid": os.getpid(),
                "command": sys.argv, "batch_size": args.batch_size, "device": args.device,
                "classifier": {"id": MODEL, "revision": MODEL_REVISION, "license": "Apache-2.0"},
                "encoder": {"id": ENCODER, "revision": ENCODER_REVISION, "license": "MIT",
                            "dtype": "bfloat16", "pooling": "attention-masked mean, includes BOS/EOS; no normalization"},
                "text_processing": "Unmodified source text; first 512 tokens including specials; right truncation preserving EOS",
                "synthetic": bool(provenance.get("synthetic", False)), "label": args.label,
                "source_manifest_path": str(args.source_manifest),
                "source_manifest_sha256": checksum(args.source_manifest),
                "source_provenance": provenance,
                "versions": {p: version(p) for p in ["torch", "transformers", "huggingface-hub", "pyarrow", "numpy", "matplotlib"]}}
    inputs = args.output / "inputs"
    inputs.mkdir()
    for path in [Path(__file__), ROOT / "pyproject.toml", ROOT / "uv.lock", args.source_manifest]:
        shutil.copy2(path, inputs / path.name)
    metadata["input_checksums"] = {p.name: checksum(p) for p in inputs.iterdir()}
    write_json(args.output / "manifest.json", metadata)
    try:
        run(args, metadata)
    except BaseException:
        metadata.update(status="failed", finished_at=now(), error=traceback.format_exc())
        write_json(args.output / "manifest.json", metadata)
        raise


if __name__ == "__main__":
    main()
