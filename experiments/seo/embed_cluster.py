"""Sample baseline/SEO candidates, save embeddings, cluster, and plot joint UMAP."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import re
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sample_source(path, count, pool, rng):
    """Uniform row sampling over all files, retaining exact source row locations."""
    path = Path(path)
    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"no input files in {path}")
    sizes = [pq.read_metadata(file).num_rows for file in files]
    total = sum(sizes)
    if not 0 < count <= total:
        raise ValueError(f"requested {count} {pool} rows, but source contains {total}")
    selected = np.sort(rng.choice(total, count, replace=False))
    rows = []
    offset = 0
    for file, size in zip(files, sizes):
        local = selected[(selected >= offset) & (selected < offset + size)] - offset
        offset += size
        if not len(local):
            continue
        with pq.ParquetFile(file) as reader:
            columns = [name for name in ("text", "id", "url", "rank", "delta", "start_token", "target_tokens") if name in reader.schema_arrow.names]
            group_start = 0
            for group in range(reader.num_row_groups):
                group_end = group_start + reader.metadata.row_group(group).num_rows
                indices = local[(local >= group_start) & (local < group_end)]
                if len(indices):
                    records = reader.read_row_group(group, columns=columns).take(indices - group_start).to_pylist()
                    for source_row, record in zip(indices, records):
                        text = record["text"]
                        cleaned = re.sub(r"<(?:EOS|BOS)>", "\n", text).strip()
                        if not cleaned:
                            raise ValueError(f"empty text at {file}:{source_row}")
                        rows.append({
                            "sample_id": f"{pool}:{file.name}:{source_row}", "pool": pool,
                            "source_file": str(file.resolve()), "source_row": int(source_row),
                            "original_id": record.get("id"), "url": record.get("url"),
                            "seo_rank": record.get("rank"), "delta": record.get("delta"),
                            "seo_start_token": record.get("start_token"),
                            "seo_target_tokens": record.get("target_tokens"),
                            "text": text, "embedding_text": cleaned,
                        })
                group_start = group_end
    assert len(rows) == count
    return rows, [{"path": str(file.resolve()), "rows": size, "sha256": file_hash(file)} for file, size in zip(files, sizes)]


def embedding_dimension(model):
    config = getattr(model.config, "text_config", model.config)
    return getattr(config, "embedding_dim", None) or config.hidden_size


def embed_documents(texts, model, tokenizer, *, device, batch_size, chunk_tokens, prefix, chunk_tokenizer=None):
    """Normalize each chunk, token-weight its contribution, normalize each document."""
    import torch
    import torch.nn.functional as functional

    dimension = embedding_dimension(model)
    chunk_tokenizer = chunk_tokenizer or tokenizer
    sums = np.zeros((len(texts), dimension), dtype=np.float32)
    chunk_counts = np.zeros(len(texts), dtype=np.int32)
    token_counts = np.zeros(len(texts), dtype=np.int32)
    pending, owners, weights = [], [], []
    context_limit = tokenizer.model_max_length

    def flush():
        if not pending:
            return
        batch = tokenizer(pending, padding=True, truncation=False, return_tensors="pt")
        if batch["input_ids"].shape[1] > context_limit:
            raise ValueError("chunk and prefix exceed the model context; decrease --chunk-tokens")
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.inference_mode():
            output = model(**batch).last_hidden_state.float()
            if output.shape[-1] != dimension:
                raise ValueError("model output dimension differs from its embedding configuration")
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (output * mask).sum(dim=1) / mask.sum(dim=1)
            vectors = functional.normalize(pooled, p=2, dim=1).float().cpu().numpy()
        np.add.at(sums, owners, vectors * np.asarray(weights, dtype=np.float32)[:, None])
        pending.clear()
        owners.clear()
        weights.clear()

    for index, text in enumerate(texts):
        ids = chunk_tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
        if not ids:
            raise ValueError(f"document {index} has no tokens")
        token_counts[index] = len(ids)
        for start in range(0, len(ids), chunk_tokens):
            chunk = ids[start:start + chunk_tokens]
            pending.append(prefix + chunk_tokenizer.decode(chunk, skip_special_tokens=True, clean_up_tokenization_spaces=False))
            owners.append(index)
            weights.append(len(chunk))
            chunk_counts[index] += 1
            if len(pending) >= batch_size:
                flush()
        if (index + 1) % 100 == 0:
            print(f"Embedded {index + 1:,}/{len(texts):,} texts", flush=True)
    flush()
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    if not np.all(np.isfinite(sums)) or np.any(norms == 0):
        raise ValueError("non-finite or zero document embedding")
    return (sums / norms).astype(np.float32), chunk_counts, token_counts


def embed_checkpointed(table, model, tokenizer, directory, parameters, **kwargs):
    """Cache completed 1,000-document blocks, validating input and model settings."""
    import fcntl

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory / "manifest.json"
        metadata = json.loads(path.read_text()) if path.exists() else {"parameters": parameters, "parts": {}}
        if metadata["parameters"] != parameters:
            raise ValueError("checkpoint inputs or model settings differ; use a new checkpoint directory")
        def save():
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(metadata, indent=2) + "\n")
            temporary.replace(path)
        save()
        arrays, chunks, tokens = [], [], []
        for start in range(0, len(table), 1000):
            sample = table.slice(start, min(1000, len(table) - start))
            name = f"{start:09d}.parquet"
            part = directory / name
            if part.exists():
                block = pq.read_table(part)
                digest = file_hash(part)
                if name in metadata["parts"] and metadata["parts"][name] != digest:
                    raise ValueError(f"checkpoint checksum mismatch: {part}")
                if block["sample_id"].to_pylist() != sample["sample_id"].to_pylist():
                    raise ValueError(f"checkpoint sample IDs differ: {part}")
                vectors = block["embedding"].combine_chunks().values.to_numpy().reshape(len(sample), -1)
                counts = block["chunks"].to_numpy(); lengths = block["tokens"].to_numpy()
            else:
                vectors, counts, lengths = embed_documents(sample["embedding_text"].to_pylist(), model, tokenizer, **kwargs)
                block = pa.table({"sample_id": sample["sample_id"],
                                  "embedding": pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), vectors.shape[1]),
                                  "chunks": counts, "tokens": lengths})
                temporary = part.with_suffix(".tmp")
                pq.write_table(block, temporary, compression="zstd")
                temporary.replace(part)
                digest = file_hash(part)
            if vectors.shape[1] != embedding_dimension(model) or not np.isfinite(vectors).all():
                raise ValueError("invalid checkpoint vectors")
            np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-6)
            assert np.all(counts > 0) and np.all(lengths > 0)
            arrays.append(vectors); chunks.append(counts); tokens.append(lengths)
            metadata["parts"][name] = digest; save()
            print(f"Checkpointed {start + len(sample):,}/{len(table):,} documents", flush=True)
        return np.concatenate(arrays), np.concatenate(chunks), np.concatenate(tokens)


def analyze(table, output, args):
    from sklearn.cluster import HDBSCAN
    from umap import UMAP

    vectors = table["embedding"].combine_chunks().values.to_numpy().reshape(len(table), -1)
    # Labels are never supplied to clustering or dimensionality reduction.
    clusterer = None if args.skip_clustering else HDBSCAN(
        min_cluster_size=args.min_cluster_size, min_samples=args.min_samples,
        metric="euclidean", n_jobs=args.threads, copy=True,
    ).fit(vectors)
    labels = np.full(len(table), -1) if clusterer is None else clusterer.labels_
    reducer = UMAP(
        n_components=2, n_neighbors=args.neighbors, min_dist=args.min_dist,
        metric="cosine", random_state=args.seed, n_jobs=1,
    ).fit(vectors)
    coordinates = reducer.embedding_
    with (output / "umap.pkl").open("wb") as handle:
        pickle.dump(reducer, handle, protocol=pickle.HIGHEST_PROTOCOL)
    points = table
    if clusterer is not None:
        points = points.append_column("cluster", pa.array(labels)).append_column("cluster_probability", pa.array(clusterer.probabilities_))
    points = points.append_column("umap_x", pa.array(coordinates[:, 0])).append_column("umap_y", pa.array(coordinates[:, 1]))
    pq.write_table(points, output / "points.parquet", compression="zstd")
    pools = np.asarray(table["pool"].to_pylist())
    if clusterer is None:
        plot(coordinates, pools, labels, output / "umap.png", args.seed)
        return {"embedding_dimension": vectors.shape[1], "clustering": "skipped",
                "source_counts": {pool: int(np.sum(pools == pool)) for pool in sorted(set(pools))}}
    summaries, examples = [], []
    for label in sorted(set(labels)):
        indices = np.flatnonzero(labels == label)
        seo_count = int(np.sum(pools[indices] == "seo_candidate"))
        summaries.append({
            "cluster": int(label), "documents": len(indices),
            "baseline_count": len(indices) - seo_count, "seo_candidate_count": seo_count,
            "seo_candidate_fraction": seo_count / len(indices), "is_noise": bool(label == -1),
        })
        if label == -1:
            continue
        centroid = vectors[indices].mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        similarity = vectors @ centroid
        for pool in ("baseline", "seo_candidate"):
            group = indices[pools[indices] == pool]
            for index in sorted(group, key=lambda i: similarity[i], reverse=True)[:3]:
                row = table.slice(int(index), 1).drop(["embedding"]).to_pylist()[0]
                examples.append(row | {"cluster": int(label), "centroid_similarity": float(similarity[index])})
    pq.write_table(pa.Table.from_pylist(summaries), output / "clusters.parquet", compression="zstd")
    if examples:
        pq.write_table(pa.Table.from_pylist(examples), output / "cluster_examples.parquet", compression="zstd")
    plot(coordinates, pools, labels, output / "umap.png", args.seed)
    return {
        "clusters": int(len(set(labels) - {-1})), "noise_documents": int(np.sum(labels == -1)),
        "embedding_dimension": vectors.shape[1],
        "clustering": "HDBSCAN on normalized document embeddings, Euclidean metric",
        "source_counts": {pool: int(np.sum(pools == pool)) for pool in sorted(set(pools))},
    }


def plot(coordinates, pools, labels, path, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    if len(set(pools)) == 1:
        name = "FW2 baseline" if pools[0] == "baseline" else "SEO candidates"
        color = "#2878B5" if pools[0] == "baseline" else "#E66B32"
        fig, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
        axis.scatter(*coordinates.T, color=color, s=16, alpha=.7, linewidths=0)
        axis.set_title(f"{name} · {len(pools):,} samples", loc="left", fontsize=14, fontweight="bold")
        axis.set(xlabel="UMAP 1", ylabel="UMAP 2", xticks=[], yticks=[])
        axis.spines[["top", "right"]].set_visible(False)
        fig.supxlabel("Projection fitted only to these samples · multilingual E5 embeddings", fontsize=9)
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    order = np.random.default_rng(seed).permutation(len(pools))
    colors = np.where(pools == "baseline", "#2878B5", "#E66B32")
    axes[0].scatter(*coordinates[order].T, c=colors[order], s=13, alpha=.65, linewidths=0)
    axes[0].set_title("Source pools" if len(set(pools)) > 1 else "FW2 baseline" if pools[0] == "baseline" else "SEO candidates", loc="left", fontweight="bold")
    axes[0].legend(handles=[
        Line2D([], [], marker="o", linestyle="", color=color,
               label=f"{name} ({np.sum(pools == pool):,})")
        for pool, name, color in (("baseline", "FW2 baseline", "#2878B5"), ("seo_candidate", "SEO candidates", "#E66B32"))
        if np.any(pools == pool)
    ], frameon=True, fontsize=9)
    palette = plt.get_cmap("tab20")
    cluster_colors = ["#C5CBD3" if label == -1 else palette(int(label) % 20) for label in labels]
    axes[1].scatter(*coordinates[order].T, c=[cluster_colors[i] for i in order], s=13, alpha=.7, linewidths=0)
    for label in sorted(set(labels) - {-1}):
        center = np.median(coordinates[labels == label], axis=0)
        axes[1].annotate(str(label), center, fontsize=9, fontweight="bold",
                         bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": 1.5})
    axes[1].set_title("Embedding clusters · gray = unassigned", loc="left", fontweight="bold")
    for axis in axes:
        axis.set_xlabel("UMAP 1")
        axis.set_ylabel("UMAP 2")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.spines[["top", "right"]].set_visible(False)
    title = "Italian web text · baseline and loss-ranked SEO candidates" if len(set(pools)) > 1 else "Italian web text · FW2 baseline only" if pools[0] == "baseline" else "Italian web text · SEO candidates only"
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.supxlabel("UMAP is fitted only to the selected samples. Clusters are fitted in the original embedding space.", fontsize=9)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--baseline", type=Path, default=ROOT / "artifacts/fineweb2/raw-baseline-1b/data")
    parser.add_argument("--seo", type=Path, default=ROOT / "artifacts/seo-samples/top_50000_delta.parquet")
    parser.add_argument("--baseline-samples", type=positive, default=1000)
    parser.add_argument("--seo-samples", type=positive, default=1000)
    parser.add_argument("--model", default="intfloat/multilingual-e5-small")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--prefix", default="query: ", help="embedding model's clustering prefix")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=positive, default=32)
    parser.add_argument("--chunk-tokens", type=positive, default=384)
    parser.add_argument("--min-cluster-size", type=positive, default=20)
    parser.add_argument("--min-samples", type=positive, default=5)
    parser.add_argument("--neighbors", type=positive, default=15)
    parser.add_argument("--min-dist", type=float, default=.1)
    parser.add_argument("--threads", type=positive, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-embeddings", type=Path, help="saved embeddings; skip sampling and inference")
    parser.add_argument("--samples-file", type=Path, help="canonical sample rows selected separately; skip sampling")
    parser.add_argument("--embeddings-only", action="store_true", help="save document embeddings without fitting UMAP or clustering")
    parser.add_argument("--checkpoint-dir", type=Path, help="reusable 1,000-document embedding checkpoints for a samples-file")
    parser.add_argument("--skip-clustering", action="store_true", help="save embeddings and UMAP without clustering the original vectors")
    parser.add_argument("--pool", choices=("all", "baseline", "seo_candidate"), default="all", help="source pool to embed or select from saved embeddings")
    parser.add_argument("--output", type=Path, required=True, help="new experiment directory")
    args = parser.parse_args(argv)
    if args.samples_file and args.reuse_embeddings:
        parser.error("samples-file and reuse-embeddings are mutually exclusive")
    if args.checkpoint_dir and not args.samples_file:
        parser.error("checkpoint-dir requires samples-file")
    if args.output.exists():
        parser.error("output directory already exists; choose a new directory")
    if args.neighbors < 2 or args.min_cluster_size < 2 or not 0 <= args.min_dist <= 1:
        parser.error("neighbors/cluster size must be >= 2, and min-dist must be between 0 and 1")
    cache = ROOT / "artifacts/.cache"
    os.environ.setdefault("HF_HOME", str(cache / "huggingface"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache / "numba"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args.output.mkdir(parents=True)
    manifest = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
                "parameters": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                "notes": ["Source pools are provenance, not quality labels.",
                          "Cluster composition reflects the sampled mixture, not corpus prevalence.",
                          "UMAP is for visualization; no baseline documents are removed."]}
    manifest_path = args.output / "manifest.json"
    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    save_manifest()
    try:
        inputs = args.output / "inputs"
        inputs.mkdir()
        for path in (Path(__file__), ROOT / "pyproject.toml", ROOT / "uv.lock"):
            shutil.copyfile(path, inputs / path.name)
        if args.reuse_embeddings:
            table = pq.read_table(args.reuse_embeddings)
            if args.pool != "all":
                table = table.filter(pa.array([pool == args.pool for pool in table["pool"].to_pylist()]))
            manifest["reused_embeddings"] = {"path": str(args.reuse_embeddings.resolve()), "sha256": file_hash(args.reuse_embeddings)}
            parent_manifest = args.reuse_embeddings.parent / "manifest.json"
            if parent_manifest.is_file():
                shutil.copyfile(parent_manifest, inputs / "embedding_manifest.json")
        else:
            import torch
            from huggingface_hub import HfApi
            from transformers import AutoModel, AutoTokenizer
            torch.set_num_threads(args.threads)
            torch.manual_seed(args.seed)
            device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
            rngs = [np.random.default_rng(seed) for seed in np.random.SeedSequence(args.seed).spawn(2)]
            if args.samples_file:
                table = pq.read_table(args.samples_file)
                required = {"sample_id", "pool", "text", "embedding_text", "source_file", "source_row"}
                if not required.issubset(table.column_names):
                    raise ValueError("samples-file must contain canonical sample rows")
                if args.pool != "all":
                    table = table.filter(pa.array([pool == args.pool for pool in table["pool"].to_pylist()]))
                if len(set(table["sample_id"].to_pylist())) != len(table):
                    raise ValueError("sample IDs must be unique")
                manifest["selected_samples"] = {"path": str(args.samples_file.resolve()), "sha256": file_hash(args.samples_file)}
            else:
                rows, source_files = [], {}
                for path, count, pool, rng in ((args.baseline, args.baseline_samples, "baseline", rngs[0]), (args.seo, args.seo_samples, "seo_candidate", rngs[1])):
                    if args.pool in ("all", pool):
                        sampled, files = sample_source(path, count, pool, rng)
                        rows.extend(sampled)
                        source_files[pool] = files
                table = pa.Table.from_pylist(rows)
                manifest["source_files"] = source_files
            pq.write_table(table, args.output / "samples.parquet", compression="zstd")
            revision = HfApi().model_info(args.model, revision=args.revision).sha
            manifest["model"] = {"id": args.model, "revision": revision, "device": device, "prefix": args.prefix,
                                 "pooling": "token-weighted mean of normalized chunk vectors, then L2 normalize"}
            save_manifest()
            tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
            model = AutoModel.from_pretrained(args.model, revision=revision).to(device).eval()
            if args.chunk_tokens + len(tokenizer.encode(args.prefix)) + 8 > tokenizer.model_max_length:
                raise ValueError("chunk size leaves insufficient room for the prefix and special tokens")
            print(f"Embedding {len(table):,} texts with {args.model}@{revision} on {device}", flush=True)
            options = dict(device=device, batch_size=args.batch_size, chunk_tokens=args.chunk_tokens, prefix=args.prefix)
            if args.checkpoint_dir:
                parameters = {"sample_sha256": manifest["selected_samples"]["sha256"], "model": args.model,
                              "revision": revision, "block_documents": 1000, **options}
                vectors, chunks, tokens = embed_checkpointed(table, model, tokenizer, args.checkpoint_dir, parameters, **options)
                manifest["checkpoint_manifest"] = {"path": str((args.checkpoint_dir / "manifest.json").resolve()),
                                                   "sha256": file_hash(args.checkpoint_dir / "manifest.json")}
            else:
                vectors, chunks, tokens = embed_documents(table["embedding_text"].to_pylist(), model, tokenizer, **options)
            embedding_array = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), vectors.shape[1])
            table = table.append_column("embedding", embedding_array).append_column("chunks", pa.array(chunks)).append_column("tokens", pa.array(tokens))
            manifest["model"]["chunks"] = int(chunks.sum())
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        if len(table) <= max(args.neighbors, args.min_cluster_size, args.min_samples):
            raise ValueError("sample must be larger than neighbors and cluster-size settings")
        pq.write_table(table, args.output / "embeddings.parquet", compression="zstd")
        if args.embeddings_only:
            manifest["result"] = {"documents": len(table), "clustering": "skipped", "umap": "skipped"}
        else:
            print("Embeddings saved; fitting UMAP" + ("..." if args.skip_clustering else " and clustering..."), flush=True)
            manifest["result"] = analyze(table, args.output, args)
        manifest["packages"] = {name: version(name) for name in ("torch", "transformers", "umap-learn", "scikit-learn", "matplotlib", "pyarrow")}
        manifest["outputs"] = {str(path.relative_to(args.output)): file_hash(path) for path in sorted(args.output.rglob("*")) if path.is_file() and path != manifest_path}
        manifest["status"] = "completed"
        print(json.dumps(manifest["result"], indent=2), flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_manifest()


if __name__ == "__main__":
    main()
