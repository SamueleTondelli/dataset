"""Repeat the frozen Gemma clustering experiment on a completed filtering pipeline."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.seo.cluster_retained import (
    ROOT, SEEDS, align_vectors, cluster_fit, plot, render_catalog, stability, summarize, write,
)
from experiments.seo.embed_cluster import embed_checkpointed, file_hash

MODEL = "google/embeddinggemma-2"
REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
REFERENCE = "intfloat/multilingual-e5-small"
REFERENCE_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
PREFIX = "task: clustering | query: "


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def load_documents(run, limit=None):
    """Preserve source order and text; identify rows by pinned shard/row provenance."""
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError("Filtering pipeline is not complete")
    paths = sorted((run / "data").glob("*.parquet"))
    if not paths:
        raise ValueError("No pipeline data files")
    table = pq.read_table(paths)
    if len(table) != manifest["result"]["counts"]["retained_documents"]:
        raise ValueError("Retained row count mismatch")
    if limit:
        table = table.slice(0, limit)
    rows = table.to_pylist()
    for row in rows:
        if not row["text"].strip() or not row["id"]:
            raise ValueError("Empty text or missing original ID")
        row.update(sample_id=f"fineweb2:{row['source_shard']}:{row['source_row']}",
                   original_id=row["id"], subset="pipeline",
                   embedding_text=re.sub(r"<(?:EOS|BOS)>", "\n", row["text"]).strip())
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate source coordinates")
    if len({r["original_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate original document IDs")
    return pa.Table.from_pylist(rows), manifest, paths


def load_encoder(device):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    cache = str(ROOT / "artifacts/.cache/huggingface/hub")
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=cache, local_files_only=True)
    tokenizer.model_max_length = 8192
    reference = AutoTokenizer.from_pretrained(REFERENCE, revision=REFERENCE_REVISION,
                                             cache_dir=cache, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION, cache_dir=cache, local_files_only=True)
    config.vision_config = None
    config.audio_config = None
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, config=config, cache_dir=cache,
        local_files_only=True, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    return model, tokenizer, reference, str(dtype)


def run(args):
    import torch

    source, source_manifest, paths = load_documents(args.run, args.limit)
    checksums = {str(p.resolve()): file_hash(p) for p in
        [*paths, args.run / "manifest.json", Path(__file__),
         ROOT / "experiments/seo/embed_cluster.py", ROOT / "experiments/seo/cluster_retained.py",
         ROOT / "pyproject.toml", ROOT / "uv.lock"]}
    parameters = dict(run=str(args.run.resolve()), limit=args.limit, batch_size=args.batch_size,
                      device=args.device, input_checksums=checksums)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        metadata = json.loads(manifest_path.read_text())
        if metadata["parameters"] != parameters:
            raise ValueError("Resume inputs, code or parameters changed")
        if metadata["status"] == "completed":
            print("Already completed", flush=True)
            return
    else:
        inputs = args.output / "inputs"
        inputs.mkdir()
        for p in [Path(__file__), ROOT / "experiments/seo/embed_cluster.py",
                  ROOT / "experiments/seo/cluster_retained.py", ROOT / "pyproject.toml", ROOT / "uv.lock"]:
            shutil.copyfile(p, inputs / p.name)
        shutil.copyfile(args.run / "manifest.json", inputs / "filter_manifest.json")
        metadata = dict(status="prepared", started_at=now(), documents=len(source), parameters=parameters,
            command=shlex.join(["uv", "run", "--group", "embeddings", "python", "-u", "-m",
                               "experiments.seo.cluster_pipeline", *sys.argv[1:]]),
            provenance=source_manifest["provenance"] | {"revision": source_manifest["source"]["revision"]},
            policy=source_manifest["policy"], hq_min_score=source_manifest["hq_min_score"],
            embedding_model=dict(id=MODEL, revision=REVISION, license="Apache-2.0", dimension=768,
                prefix=PREFIX, pooling="reference-token-weighted mean of normalized chunk vectors, then L2 normalize",
                chunk_tokens=384, chunk_tokenizer=REFERENCE, chunk_tokenizer_revision=REFERENCE_REVISION,
                text_processing="Replace literal BOS/EOS markers with newline; otherwise preserve source text"),
            method=dict(reduction="UMAP only; no PCA", dimensions=10, metric="cosine", neighbors=30,
                min_dist=0., init="spectral", seeds=list(SEEDS),
                epochs="30 smoke; otherwise UMAP default (200 for full pool)",
                clusterer="sklearn HDBSCAN", min_cluster_size=50, min_samples=10,
                selection="leaf", cluster_metric="euclidean", threads=4,
                display="Separate raw-vector UMAP2, seed42, same neighbor graph",
                noise_policy="Retain all noise documents; clustering does not filter"),
            packages={p: version(p) for p in ["torch", "transformers", "numpy", "pyarrow",
                "umap-learn", "pynndescent", "scikit-learn", "matplotlib"]}, results={})
        save(manifest_path, metadata)
    started = time.monotonic()
    try:
        embedding_path = args.output / "embeddings.parquet"
        if embedding_path.exists():
            if file_hash(embedding_path) != metadata.get("embedding_sha256"):
                raise ValueError("Embedding checksum changed")
            vectors = align_vectors(source.to_pylist(), pq.read_table(embedding_path))
        else:
            model, tokenizer, reference, dtype = load_encoder(args.device)
            metadata.update(status="embedding", dtype=dtype)
            save(manifest_path, metadata)
            checkpoint_parameters = parameters | metadata["embedding_model"] | {"dtype": dtype}
            vectors, chunks, tokens = embed_checkpointed(source, model, tokenizer,
                args.output / "checkpoints", checkpoint_parameters, device=args.device,
                batch_size=args.batch_size, chunk_tokens=384, prefix=PREFIX, chunk_tokenizer=reference)
            columns = {k: source[k] for k in ["sample_id", "original_id", "text"]}
            embeddings = pa.table(columns | dict(chunks=chunks, tokens=tokens,
                embedding=pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), 768)))
            pq.write_table(embeddings, embedding_path, compression="zstd")
            metadata.update(embedding_sha256=file_hash(embedding_path), embedding_seconds=time.monotonic()-started,
                embedding_chunks=int(chunks.sum()), embedding_tokens=int(tokens.sum()))
            save(manifest_path, metadata)
            del model, embeddings
            if args.device == "cuda":
                torch.cuda.empty_cache()
        if vectors.shape != (len(source), 768) or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding dimensions or values")
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1., atol=2e-6)
        rows = source.to_pylist()
        labels_by_seed, probabilities, coordinates, neighbors = {}, {}, None, None
        metadata["status"] = "clustering"
        save(manifest_path, metadata)
        for seed in SEEDS:
            start = time.monotonic()
            reduced, labels, probs, display, graph = cluster_fit(vectors, seed,
                epochs=30 if args.limit else None, display=seed == 42)
            if not np.isfinite(reduced).all() or not np.isfinite(probs).all() or not ((probs >= 0) & (probs <= 1)).all():
                raise ValueError("Invalid clustering output")
            labels_by_seed[seed], probabilities[seed] = labels, probs
            if display is not None:
                coordinates, neighbors = display, graph
            pq.write_table(pa.table(dict(sample_id=source["sample_id"], original_id=source["original_id"],
                cluster=labels, probability=probs,
                umap_embedding=pa.FixedSizeListArray.from_arrays(pa.array(reduced.ravel()), 10))),
                args.output / f"assignments_seed{seed}.parquet", compression="zstd")
            metadata["results"][str(seed)] = dict(clusters=len(set(labels)-{-1}),
                noise_documents=int((labels < 0).sum()), assigned_fraction=float((labels >= 0).mean()),
                seconds=time.monotonic()-start)
            save(manifest_path, metadata)
            print(json.dumps(metadata["results"][str(seed)]), flush=True)
        consistency, matches = stability(labels_by_seed[42], labels_by_seed[43])
        metadata["stability"] = consistency
        write(args.output / "seed_matches.parquet", matches)
        summaries, examples = summarize(rows, vectors, labels_by_seed[42], probabilities[42], matches, {}, {})
        for summary in summaries:
            for key in ["documents_A", "reference_e5_clusters", "known_word_salad", "known_coherent", "conflicting_review_labels"]:
                summary.pop(key)
            indices = np.flatnonzero(labels_by_seed[42] == summary["cluster"])
            summary["median_hq_plus_score"] = float(np.median([rows[i]["hq_plus_score"] for i in indices]))
        # The catalog expects these fields; zero means no archived audits joined to this new sample.
        catalog_summaries = [s | dict(known_word_salad=0, known_coherent=0) for s in summaries]
        write(args.output / "clusters.parquet", summaries)
        write(args.output / "examples.parquet", examples)
        pq.write_table(pa.table(dict(sample_id=source["sample_id"], x=coordinates[:, 0], y=coordinates[:, 1])),
                       args.output / "display.parquet", compression="zstd")
        if not np.isfinite(coordinates).all():
            raise ValueError("Nonfinite display coordinates")
        render_catalog(args.output, catalog_summaries, examples,
                       title=f"Gemma clusters · {len(rows):,} HQ-Plus/classifier/GPT/chunk survivors")
        plot(args.output, rows, labels_by_seed[42], coordinates, summaries)
        assigned = labels_by_seed[42] >= 0
        metadata["neighbor_agreement"] = float(np.mean(labels_by_seed[42][neighbors[assigned, 1:11]] ==
            labels_by_seed[42][assigned, None])) if assigned.any() else None
        short = np.array([r["chunk_score_status"] != "scored" for r in rows])
        metadata["chunk_status"] = {name: dict(documents=int(mask.sum()), assigned_seed42=int((assigned & mask).sum()))
            for name, mask in [("abstained", short), ("scored", ~short)]}
        for seed in SEEDS:
            assignments = pq.read_table(args.output / f"assignments_seed{seed}.parquet")
            if assignments["sample_id"].to_pylist() != source["sample_id"].to_pylist():
                raise ValueError("Assignment identity or order mismatch")
        if any(file_hash(Path(p)) != digest for p, digest in checksums.items()):
            raise ValueError("Source or code changed during execution")
        metadata["validation"] = dict(exact_source_ids_and_text=True, unit_vectors=True,
            finite_coordinates=True, valid_probabilities=True, assignment_ids_complete_and_ordered=True,
            source_and_code_hashes_unchanged=True, archived_audits_joined=False)
        metadata.update(status="completed", finished_at=now())
        # Completed embeddings supersede intermediate blocks. Preserve the checkpoint provenance.
        shutil.copyfile(args.output / "checkpoints/manifest.json", args.output / "inputs/embedding_checkpoints.json")
        shutil.rmtree(args.output / "checkpoints")
        metadata["outputs"] = {str(p.relative_to(args.output)): file_hash(p)
            for p in args.output.rglob("*") if p.is_file() and p != manifest_path and p.suffix != ".log"}
        save(manifest_path, metadata)
        print(json.dumps(dict(status="completed", documents=len(rows), stability=consistency)), flush=True)
    except BaseException as error:
        metadata.update(status="interrupted", error=f"{type(error).__name__}: {error}")
        save(manifest_path, metadata)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "artifacts/fineweb2-fw2hq-cls-gpt-chunk")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="Prefix for a small smoke check; reduced UMAP epochs")
    args = parser.parse_args()
    if args.batch_size <= 0 or (args.limit is not None and args.limit <= 50):
        parser.error("batch-size must be positive; smoke limit must exceed 50")
    run(args)


if __name__ == "__main__":
    main()
