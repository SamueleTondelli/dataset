"""Sample random FineWeb2-HQ Italian documents and repeat the frozen Gemma clustering experiment."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import html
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
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/dataset-matplotlib")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.seo.cluster_pipeline import (
    MODEL,
    PREFIX,
    REFERENCE,
    REFERENCE_REVISION,
    REVISION,
    load_encoder,
    now,
    save,
)
from experiments.seo.cluster_retained import ROOT, SEEDS, cluster_fit, stability, write
from experiments.seo.embed_cluster import embed_checkpointed, file_hash


STOP_WORDS = sorted(set(
    "della delle degli dello dalla dalle dagli dallo nella nelle negli nello sulla sulle sullo "
    "alla alle allo agli dell all nell per con che una uno gli del dei nel non sono come più anche "
    "questo questa quello quella essere loro suo sua tuoi delle dei degli dai tra fra agli nei sui "
    "ci si le lo la il un di da in su al ed ma ad ha ho hai hanno era stato stati stata erano può "
    "solo tutto tutti tutte ogni cosa quando quanto quale quali dove dopo prima molto fare sempre "
    "ancora perché quindi senza oppure secondo essere se ne ci noi voi esso essa www http https com "
    "it articolo articoli pagina sito clicca leggi qui cookies cookie privacy continua commenti "
    "condividi grazie vorrei fatto viene ciao bene molto invece sempre poco oggi avere altro altra "
    "altri altre tempo dire così tanto anni anno giorni giorno possono parte stesso stessa modo cose "
    "tutte essere fa già noi voi lui lei se mi ti vi mio mia chi tra dal ai o e a i è".split()
))


def sample_fineweb2_hq(source_dir, sample_size, seed):
    """Uniformly sample rows without replacement across FineWeb2-HQ text shards."""
    source_dir = Path(source_dir)
    manifest = json.loads((source_dir / "manifest.json").read_text())
    if manifest.get("status") != "complete":
        raise ValueError("FineWeb2-HQ source manifest is not complete")
    outputs = manifest.get("outputs") or []
    if not outputs:
        raise ValueError("No output shards recorded in FineWeb2-HQ manifest")

    shard_entries = []
    total_rows = 0
    for entry in outputs:
        path = source_dir / entry["file"]
        if not path.is_file():
            raise ValueError(f"Missing FineWeb2-HQ shard: {path}")
        actual_rows = pq.read_metadata(path).num_rows
        if actual_rows != entry["rows"]:
            raise ValueError(f"Row count mismatch in {path}: expected {entry['rows']}, got {actual_rows}")
        shard_entries.append((path, entry))
        total_rows += actual_rows
    if total_rows != manifest["rows"]:
        raise ValueError(f"Total row count mismatch: expected {manifest['rows']}, got {total_rows}")
    if not 0 < sample_size <= total_rows:
        raise ValueError(f"Requested {sample_size} samples, but source contains {total_rows}")

    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(total_rows, sample_size, replace=False))

    rows = []
    offset = 0
    for path, entry in shard_entries:
        size = entry["rows"]
        local = selected[(selected >= offset) & (selected < offset + size)] - offset
        offset += size
        if not len(local):
            continue
        with pq.ParquetFile(path) as reader:
            if "text" not in reader.schema_arrow.names:
                raise ValueError(f"Missing text column in {path}")
            group_start = 0
            for group in range(reader.num_row_groups):
                group_end = group_start + reader.metadata.row_group(group).num_rows
                indices = local[(local >= group_start) & (local < group_end)]
                if len(indices):
                    texts = reader.read_row_group(group, columns=["text"]).take(indices - group_start)["text"].to_pylist()
                    for source_row, text in zip(indices, texts):
                        if text is None:
                            raise ValueError(f"Null text at {path.name}:{int(source_row)}")
                        cleaned = re.sub(r"<(?:EOS|BOS)>", "\n", text).strip()
                        if not cleaned:
                            raise ValueError(f"Empty text at {path.name}:{int(source_row)}")
                        rows.append(dict(
                            sample_id=f"fineweb2-hq:{entry['file']}:{int(source_row)}",
                            part_file=entry["file"],
                            source_shard=entry["source_shard"],
                            source_row=int(source_row),
                            last_row_truncated=bool(entry.get("last_row_truncated") and int(source_row) == size - 1),
                            char_length=len(text),
                            text=text,
                            embedding_text=cleaned,
                        ))
                group_start = group_end

    if len(rows) != sample_size:
        raise ValueError(f"Sampled {len(rows)} rows, expected {sample_size}")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs")
    return pa.Table.from_pylist(rows), manifest, [path for path, _ in shard_entries]


def align_text_vectors(rows, table):
    """Exact sample_id and text join for cached embeddings."""
    ids = table["sample_id"].to_pylist()
    lookup = {key: i for i, key in enumerate(ids)}
    if len(lookup) != len(ids) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs")
    indices = [lookup[r["sample_id"]] for r in rows]
    selected = table.take(pa.array(indices))
    if selected["text"].to_pylist() != [r["text"] for r in rows]:
        raise ValueError("Cached embedding text differs from sample text")
    values = selected["embedding"].combine_chunks()
    vectors = values.values.to_numpy().reshape(len(rows), values.type.list_size).copy()
    chunks = selected["chunks"].to_numpy().copy()
    tokens = selected["tokens"].to_numpy().copy()
    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite document embeddings")
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1., atol=2e-6)
    return vectors, chunks, tokens


def summarize_text_clusters(rows, vectors, chunks, tokens, labels, probabilities, matches):
    """Compute TF-IDF keywords, cohesion/length stats, and representative examples per cluster."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    min_df = 5 if len(rows) >= 500 else (2 if len(rows) >= 10 else 1)
    max_df = 0.5 if len(rows) >= 10 else 1.0
    tfidf = TfidfVectorizer(
        lowercase=True,
        stop_words=STOP_WORDS,
        min_df=min_df,
        max_df=max_df,
        max_features=25000,
        sublinear_tf=True,
        dtype=np.float32,
        token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
    )
    counts = tfidf.fit_transform([r["text"] for r in rows])
    terms = tfidf.get_feature_names_out()
    rng = np.random.default_rng(42)
    match_lookup = {r["cluster"]: r for r in matches}
    char_lengths = np.array([r["char_length"] for r in rows], dtype=np.int64)

    summaries, examples = [], []
    for group in sorted(set(labels)):
        indices = np.flatnonzero(labels == group)
        term_scores = np.asarray(counts[indices].mean(axis=0)).ravel()
        top_k = min(12, len(terms))
        keywords = terms[np.argsort(term_scores)[-top_k:][::-1]].tolist() if top_k else []
        center = vectors[indices].mean(0)
        center /= np.linalg.norm(center)
        similarities = vectors[indices] @ center
        matching = match_lookup.get(int(group), {})
        summaries.append(dict(
            cluster=int(group),
            documents=len(indices),
            keywords=keywords,
            mean_cosine_distance=float(np.mean(1.0 - similarities)),
            median_char_length=float(np.median(char_lengths[indices])),
            mean_char_length=float(np.mean(char_lengths[indices])),
            median_tokens=float(np.median(tokens[indices])),
            mean_chunks=float(np.mean(chunks[indices])),
            seed43_best_cluster=int(matching.get("matched_cluster", -1)),
            seed43_jaccard=float(matching.get("jaccard", 0.0)),
            seed43_noise_in_other=int(matching.get("noise_in_other", 0)),
        ))
        if group == -1:
            selections = [("random_noise", int(i)) for i in rng.choice(indices, min(12, len(indices)), replace=False)]
        else:
            selections = [("centroid", int(indices[i])) for i in np.argsort(similarities)[-2:][::-1]]
            selections += [("boundary", int(i)) for i in indices[np.argsort(probabilities[indices])[:2]]]
            selections += [("random", int(i)) for i in rng.choice(indices, min(2, len(indices)), replace=False)]
        for role, i in selections:
            row = rows[i]
            examples.append(dict(
                sample_id=row["sample_id"],
                part_file=row["part_file"],
                source_shard=row["source_shard"],
                source_row=row["source_row"],
                char_length=row["char_length"],
                tokens=int(tokens[i]),
                chunks=int(chunks[i]),
                cluster=int(group),
                role=role,
                cluster_probability=float(probabilities[i]),
                text=row["text"],
            ))
    return summaries, examples


def render_text_catalog(output, summaries, examples, *, title):
    by_cluster = defaultdict(list)
    for row in examples:
        by_cluster[row["cluster"]].append(row)
    cards = []
    for cluster in sorted(summaries, key=lambda r: -r["documents"]):
        c = cluster["cluster"]
        parts = []
        for row in by_cluster[c]:
            parts.append(
                f'<details><summary>{html.escape(row["role"])} · {html.escape(row["sample_id"])} · '
                f'{row["char_length"]:,} chars · {row["tokens"]:,} ref tokens · prob {row["cluster_probability"]:.3f}</summary>'
                f'<p>Source shard: {html.escape(row["source_shard"])} (row {row["source_row"]})</p>'
                f'<pre>{html.escape(row["text"])}</pre></details>'
            )
        cards.append(
            f'<section id="c{c}"><h2>Cluster {c} · {cluster["documents"]:,} documents</h2>'
            f'<p>{html.escape(", ".join(cluster["keywords"]))}</p>'
            f'<p>Median chars: {cluster["median_char_length"]:,.0f} · Median ref tokens: {cluster["median_tokens"]:,.0f} · '
            f'Mean cosine dist: {cluster["mean_cosine_distance"]:.3f} · '
            f'Seed43 best: {cluster["seed43_best_cluster"]} (Jaccard {cluster["seed43_jaccard"]:.3f})</p>'
            f'{"".join(parts)}</section>'
        )
    page = (
        '<!doctype html><meta charset="utf-8"><title>FineWeb2-HQ Gemma clusters</title>'
        '<style>body{max-width:1100px;margin:3em auto;font:16px system-ui;background:#fafafa;color:#222}'
        'section{padding:1em;background:white;margin:1em 0;border:1px solid #ddd}'
        'pre{white-space:pre-wrap;line-height:1.5}summary{cursor:pointer;padding:.6em}p{color:#555}</style>'
        f'<h1>{html.escape(title)}</h1>'
        '<p>Cluster IDs are specific to seed42. Gray/noise cluster -1 remains retained. '
        'TF-IDF keywords and selected examples are descriptive aids, not cluster-wide quality labels.</p>'
        '<label>Search topics, keywords, shards or cluster IDs '
        '<input id="search" type="search" style="width:50%;padding:.6em"></label>'
        + "".join(cards)
        + '<script>document.querySelector("#search").addEventListener("input", e=>{'
        'let q=e.target.value.toLocaleLowerCase();'
        'document.querySelectorAll("section").forEach(s=>s.hidden=!s.textContent.toLocaleLowerCase().includes(q));});</script>'
    )
    (output / "catalog.html").write_text(page)


def plot_overview(output, rows, labels, coordinates, summaries, tokens):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(20, 7), constrained_layout=True)
    order = np.random.default_rng(42).permutation(len(rows))
    colors = np.array([
        (0.75, 0.77, 0.80, 0.25) if c < 0 else plt.get_cmap("turbo")((int(c) * 0.618034) % 1.0)
        for c in labels
    ])
    axes[0].scatter(*coordinates[order].T, c=colors[order], s=3, linewidths=0, rasterized=True)
    for row in sorted([r for r in summaries if r["cluster"] >= 0], key=lambda r: -r["documents"])[:25]:
        location = np.median(coordinates[labels == row["cluster"]], axis=0)
        axes[0].text(
            *location,
            str(row["cluster"]),
            fontsize=8,
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.7),
        )
    assigned_pct = 100.0 * float(np.mean(labels >= 0))
    n_clusters = len(set(labels) - {-1})
    axes[0].set_title(f"Seed42 clusters ({n_clusters} groups · {assigned_pct:.1f}% assigned · gray = noise)")

    log_tokens = np.log10(np.maximum(tokens.astype(np.float64), 1.0))
    vmin, vmax = float(np.percentile(log_tokens, 2)), float(np.percentile(log_tokens, 98))
    if vmax <= vmin:
        vmax = vmin + 1.0
    len_artist = axes[1].scatter(
        *coordinates[order].T,
        c=log_tokens[order],
        vmin=vmin,
        vmax=vmax,
        cmap="viridis",
        s=3,
        alpha=0.6,
        linewidths=0,
        rasterized=True,
    )
    axes[1].set_title("Document length (reference E5 tokens)")
    fig.colorbar(len_artist, ax=axes[1], label="log10(reference tokens)", shrink=0.7)

    jaccard_map = {r["cluster"]: r["seed43_jaccard"] for r in summaries if r["cluster"] >= 0}
    noise_mask = labels < 0
    assigned_mask = ~noise_mask
    if noise_mask.any():
        axes[2].scatter(
            *coordinates[noise_mask].T,
            color=(0.78, 0.80, 0.83, 0.25),
            s=3,
            linewidths=0,
            rasterized=True,
        )
    if assigned_mask.any():
        assigned_idx = np.flatnonzero(assigned_mask)
        assigned_order = assigned_idx[np.random.default_rng(42).permutation(len(assigned_idx))]
        jaccards = np.array([jaccard_map[int(labels[i])] for i in assigned_order], dtype=np.float32)
        stab_artist = axes[2].scatter(
            *coordinates[assigned_order].T,
            c=jaccards,
            vmin=0.0,
            vmax=1.0,
            cmap="plasma",
            s=3,
            alpha=0.75,
            linewidths=0,
            rasterized=True,
        )
        fig.colorbar(stab_artist, ax=axes[2], label="Seed42→43 best-match Jaccard", shrink=0.7)
    axes[2].set_title("Cross-seed cluster stability (gray = noise)")

    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlabel("UMAP display 1")
        axis.set_ylabel("UMAP display 2")

    fig.suptitle(
        f"Gemma · {len(rows):,} random FineWeb2-HQ Italian documents · UMAP10 + leaf HDBSCAN",
        fontsize=17,
    )
    fig.supxlabel(
        "Separate 2D UMAP is display only. Clustering uses 10D UMAP; no PCA. Geometry does not establish text quality.",
        fontsize=11,
    )
    fig.savefig(output / "overview.png", dpi=180, facecolor="white")
    plt.close(fig)


def run(args):
    import torch

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    sample_path = args.output / "samples.parquet"

    source_manifest = json.loads((args.source / "manifest.json").read_text())
    code_files = [
        Path(__file__),
        ROOT / "experiments/seo/cluster_pipeline.py",
        ROOT / "experiments/seo/embed_cluster.py",
        ROOT / "experiments/seo/cluster_retained.py",
        ROOT / "pyproject.toml",
        ROOT / "uv.lock",
    ]
    shard_paths = [args.source / entry["file"] for entry in source_manifest["outputs"]]
    checksums = {str(p.resolve()): file_hash(p) for p in [*shard_paths, args.source / "manifest.json", *code_files]}

    parameters = dict(
        source=str(args.source.resolve()),
        sample_size=args.sample_size,
        sample_seed=args.sample_seed,
        batch_size=args.batch_size,
        device=args.device,
        smoke=bool(args.smoke),
        input_checksums=checksums,
    )

    if manifest_path.exists():
        metadata = json.loads(manifest_path.read_text())
        if metadata["parameters"] != parameters:
            raise ValueError("Resume inputs, code or parameters changed")
        if metadata["status"] == "completed":
            print("Already completed", flush=True)
            return
        if not sample_path.exists() or file_hash(sample_path) != metadata.get("sample_sha256"):
            raise ValueError("Sample file missing or checksum changed")
        source = pq.read_table(sample_path)
    else:
        source, source_manifest, _ = sample_fineweb2_hq(args.source, args.sample_size, args.sample_seed)
        pq.write_table(source, sample_path, compression="zstd")
        inputs = args.output / "inputs"
        inputs.mkdir()
        for p in code_files:
            shutil.copyfile(p, inputs / p.name)
        shutil.copyfile(args.source / "manifest.json", inputs / "source_manifest.json")
        total_chars = int(sum(source["char_length"].to_pylist()))
        truncated_sampled = int(sum(source["last_row_truncated"].to_pylist()))
        metadata = dict(
            status="prepared",
            started_at=now(),
            documents=len(source),
            total_characters=total_chars,
            truncated_rows_sampled=truncated_sampled,
            sample_sha256=file_hash(sample_path),
            parameters=parameters,
            command=shlex.join([
                "uv", "run", "--offline", "--no-sync", "--group", "embeddings",
                "python", "-u", "-m", "experiments.seo.cluster_fineweb2_hq", *sys.argv[1:],
            ]),
            provenance=dict(
                dataset="epfml/FineWeb2-HQ",
                source_url=source_manifest["source"],
                config=source_manifest["config"],
                split=source_manifest["split"],
                revision=source_manifest["revision"],
                license=source_manifest["license"],
                synthetic=False,
                source_rows=source_manifest["rows"],
                source_characters=source_manifest["characters"],
                sampling=f"Uniform without replacement using numpy.random.default_rng({args.sample_seed}) across {len(shard_paths)} shards",
            ),
            embedding_model=dict(
                id=MODEL,
                revision=REVISION,
                license="Apache-2.0",
                dimension=768,
                prefix=PREFIX,
                pooling="reference-token-weighted mean of normalized chunk vectors, then L2 normalize",
                chunk_tokens=384,
                chunk_tokenizer=REFERENCE,
                chunk_tokenizer_revision=REFERENCE_REVISION,
                text_processing="Replace literal BOS/EOS markers with newline; otherwise preserve source text",
            ),
            method=dict(
                reduction="UMAP only; no PCA",
                dimensions=10,
                metric="cosine",
                neighbors=30,
                min_dist=0.0,
                init="spectral",
                seeds=list(SEEDS),
                epochs="30 smoke; otherwise UMAP default (200 for full 20k sample)",
                clusterer="sklearn HDBSCAN",
                min_cluster_size=50,
                min_samples=10,
                selection="leaf",
                cluster_metric="euclidean",
                threads=4,
                display="Separate raw-vector UMAP2, seed42, same neighbor graph",
                noise_policy="Retain all noise documents; clustering does not filter",
            ),
            packages={p: version(p) for p in [
                "torch", "transformers", "numpy", "pyarrow",
                "umap-learn", "pynndescent", "scikit-learn", "matplotlib",
            ]},
            results={},
        )
        save(manifest_path, metadata)

    started = time.monotonic()
    try:
        rows = source.to_pylist()
        embedding_path = args.output / "embeddings.parquet"
        if embedding_path.exists():
            if file_hash(embedding_path) != metadata.get("embedding_sha256"):
                raise ValueError("Embedding checksum changed")
            vectors, chunks, tokens = align_text_vectors(rows, pq.read_table(embedding_path))
        else:
            model, tokenizer, reference, dtype = load_encoder(args.device)
            metadata.update(status="embedding", dtype=dtype)
            save(manifest_path, metadata)
            checkpoint_parameters = parameters | metadata["embedding_model"] | {
                "dtype": dtype,
                "sample_sha256": metadata["sample_sha256"],
            }
            vectors, chunks, tokens = embed_checkpointed(
                source,
                model,
                tokenizer,
                args.output / "checkpoints",
                checkpoint_parameters,
                device=args.device,
                batch_size=args.batch_size,
                chunk_tokens=384,
                prefix=PREFIX,
                chunk_tokenizer=reference,
            )
            columns = {k: source[k] for k in ["sample_id", "part_file", "source_shard", "source_row", "char_length", "text"]}
            embeddings = pa.table(columns | dict(
                chunks=pa.array(chunks),
                tokens=pa.array(tokens),
                embedding=pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), 768),
            ))
            pq.write_table(embeddings, embedding_path, compression="zstd")
            metadata.update(
                embedding_sha256=file_hash(embedding_path),
                embedding_seconds=time.monotonic() - started,
                embedding_chunks=int(chunks.sum()),
                embedding_tokens=int(tokens.sum()),
            )
            save(manifest_path, metadata)
            del model, embeddings
            if args.device == "cuda":
                torch.cuda.empty_cache()

        if vectors.shape != (len(source), 768) or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding dimensions or values")
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=2e-6)

        labels_by_seed, probabilities, coordinates, neighbors = {}, {}, None, None
        metadata["status"] = "clustering"
        save(manifest_path, metadata)
        for seed in SEEDS:
            start = time.monotonic()
            reduced, labels, probs, display, graph = cluster_fit(
                vectors,
                seed,
                epochs=30 if args.smoke else None,
                display=seed == 42,
            )
            if not np.isfinite(reduced).all() or not np.isfinite(probs).all() or not ((probs >= 0) & (probs <= 1)).all():
                raise ValueError("Invalid clustering output")
            labels_by_seed[seed], probabilities[seed] = labels, probs
            if display is not None:
                coordinates, neighbors = display, graph
            pq.write_table(
                pa.table(dict(
                    sample_id=source["sample_id"],
                    part_file=source["part_file"],
                    source_shard=source["source_shard"],
                    source_row=source["source_row"],
                    cluster=labels,
                    probability=probs,
                    umap_embedding=pa.FixedSizeListArray.from_arrays(pa.array(reduced.ravel()), 10),
                )),
                args.output / f"assignments_seed{seed}.parquet",
                compression="zstd",
            )
            metadata["results"][str(seed)] = dict(
                clusters=len(set(labels) - {-1}),
                noise_documents=int((labels < 0).sum()),
                assigned_fraction=float((labels >= 0).mean()),
                seconds=time.monotonic() - start,
            )
            save(manifest_path, metadata)
            print(json.dumps(metadata["results"][str(seed)]), flush=True)

        consistency, matches = stability(labels_by_seed[42], labels_by_seed[43])
        assigned_count_42 = int((labels_by_seed[42] >= 0).sum())
        mass_ge_07 = sum(m["documents"] for m in matches if m["jaccard"] >= 0.7) / max(1, assigned_count_42)
        consistency["assigned_mass_jaccard_ge_07"] = float(mass_ge_07)
        metadata["stability"] = consistency
        if matches:
            write(args.output / "seed_matches.parquet", matches)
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
                args.output / "seed_matches.parquet",
                compression="zstd",
            )

        summaries, examples = summarize_text_clusters(
            rows, vectors, chunks, tokens, labels_by_seed[42], probabilities[42], matches,
        )
        write(args.output / "clusters.parquet", summaries)
        write(args.output / "examples.parquet", examples)
        pq.write_table(
            pa.table(dict(sample_id=source["sample_id"], x=coordinates[:, 0], y=coordinates[:, 1])),
            args.output / "display.parquet",
            compression="zstd",
        )
        if not np.isfinite(coordinates).all():
            raise ValueError("Nonfinite display coordinates")

        render_text_catalog(
            args.output,
            summaries,
            examples,
            title=f"Gemma clusters · {len(rows):,} random FineWeb2-HQ Italian documents",
        )
        plot_overview(args.output, rows, labels_by_seed[42], coordinates, summaries, tokens)

        assigned = labels_by_seed[42] >= 0
        metadata["neighbor_agreement"] = (
            float(np.mean(labels_by_seed[42][neighbors[assigned, 1:11]] == labels_by_seed[42][assigned, None]))
            if assigned.any()
            else None
        )

        for seed in SEEDS:
            assignments = pq.read_table(args.output / f"assignments_seed{seed}.parquet")
            if assignments["sample_id"].to_pylist() != source["sample_id"].to_pylist():
                raise ValueError("Assignment identity or order mismatch")
        if any(file_hash(Path(p)) != digest for p, digest in checksums.items()):
            raise ValueError("Source or code changed during execution")

        metadata["validation"] = dict(
            exact_source_ids_and_text=True,
            unit_vectors=True,
            finite_coordinates=True,
            valid_probabilities=True,
            assignment_ids_complete_and_ordered=True,
            source_and_code_hashes_unchanged=True,
        )
        metadata.update(status="completed", finished_at=now())

        checkpoints_dir = args.output / "checkpoints"
        if checkpoints_dir.exists():
            shutil.copyfile(checkpoints_dir / "manifest.json", args.output / "inputs/embedding_checkpoints.json")
            shutil.rmtree(checkpoints_dir)

        metadata["outputs"] = {
            str(p.relative_to(args.output)): file_hash(p)
            for p in sorted(args.output.rglob("*"))
            if p.is_file() and p != manifest_path and p.suffix != ".log"
        }
        save(manifest_path, metadata)
        print(json.dumps(dict(status="completed", documents=len(rows), stability=consistency)), flush=True)
    except BaseException as error:
        metadata.update(status="interrupted", error=f"{type(error).__name__}: {error}")
        save(manifest_path, metadata)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts/fineweb2-hq/ita_Latn-text-10b")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=20000)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--smoke", action="store_true", help="Reduced UMAP epochs (30) for small smoke check")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.sample_size <= 50:
        parser.error("batch-size must be positive; sample-size must exceed 50")
    run(args)


if __name__ == "__main__":
    main()
