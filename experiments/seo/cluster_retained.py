"""Refit UMAP-only Gemma clusters on a completed local filter run and inspect them."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import html
from importlib.metadata import version
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import time
from urllib.parse import urlsplit

os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/dataset-matplotlib")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.seo.embed_cluster import file_hash


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
SEEDS = (42, 43)


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")


def align_vectors(rows, table):
    """Exact-ID and exact-text join; never trust subset positions or row ordering."""
    ids = table["sample_id"].to_pylist()
    lookup = {key: i for i, key in enumerate(ids)}
    if len(lookup) != len(ids) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs")
    indices = [lookup[r["sample_id"]] for r in rows]
    selected = table.take(pa.array(indices))
    for key in ("original_id", "text"):
        if selected[key].to_pylist() != [r[key] for r in rows]:
            raise ValueError(f"Retained {key} differs from cached source")
    values = selected["embedding"].combine_chunks()
    vectors = values.values.to_numpy().reshape(len(rows), values.type.list_size).copy()
    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite document embeddings")
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1., atol=2e-6)
    return vectors


def stability(a, b):
    from sklearn.metrics import adjusted_rand_score

    sizes_a, sizes_b = Counter(a), Counter(b)
    overlaps = Counter(zip(a, b))
    matches = []
    for cluster in sorted(set(a) - {-1}):
        candidates = [(count / (sizes_a[cluster] + sizes_b[other] - count), count, other)
                      for (group, other), count in overlaps.items() if group == cluster and other >= 0]
        score, count, other = max(candidates, default=(0., 0, -1))
        matches.append(dict(cluster=int(cluster), documents=sizes_a[cluster], matched_cluster=int(other),
                            overlap=count, jaccard=score, noise_in_other=overlaps[cluster, -1]))
    both = (a >= 0) & (b >= 0)
    return dict(ari_all=float(adjusted_rand_score(a, b)),
                ari_both_assigned=float(adjusted_rand_score(a[both], b[both])) if both.any() else None,
                both_assigned_fraction=float(both.mean()),
                weighted_best_jaccard=sum(r["documents"] * r["jaccard"] for r in matches) / max(1, sum(a >= 0))), matches


def cluster_fit(vectors, seed, *, epochs=None, display=False):
    from pynndescent import NNDescent
    from sklearn.cluster import HDBSCAN
    from threadpoolctl import threadpool_limits
    from umap import UMAP

    with threadpool_limits(limits=4):
        neighbors = NNDescent(vectors, n_neighbors=30, metric="cosine", random_state=seed,
                              n_jobs=4, low_memory=True, verbose=True)
        graph = (*neighbors.neighbor_graph, neighbors)
        reduced = UMAP(n_components=10, n_neighbors=30, min_dist=0., metric="cosine",
                       init="spectral", random_state=seed, n_jobs=1, n_epochs=epochs,
                       precomputed_knn=graph, verbose=True).fit_transform(vectors)
        fitted = HDBSCAN(min_cluster_size=50, min_samples=10, cluster_selection_method="leaf",
                         metric="euclidean", n_jobs=4, copy=True).fit(reduced)
        coordinates = None
        if display:
            coordinates = UMAP(n_components=2, n_neighbors=30, min_dist=0., metric="cosine",
                init="spectral", random_state=seed, n_jobs=1, n_epochs=epochs,
                precomputed_knn=graph, verbose=True).fit_transform(vectors)
    return reduced, fitted.labels_, fitted.probabilities_, coordinates, neighbors.neighbor_graph[0]


def audit_evidence():
    paths = [ARTIFACTS / "seo-filtering/ffn-gemma2-v2-report/writing_audit_decisions.parquet",
             ARTIFACTS / "seo-filtering/cluster-salad-mining-v1/reviewed_evidence.parquet"]
    evidence = defaultdict(list)
    for path in paths:
        for row in pq.read_table(path).to_pylist():
            evidence[row["sample_id"]].append(row | {"evidence_file": str(path)})
    return evidence, paths


def summarize(rows, vectors, labels, probabilities, matches, evidence, old_labels):
    from sklearn.feature_extraction.text import TfidfVectorizer

    stop = "della delle degli dello dalla dalle dagli dallo nella nelle negli nello sulla sulle sullo alla alle allo agli dell all nell per con che una uno gli del dei nel non sono come più anche questo questa quello quella essere loro suo sua tuoi delle dei degli dai tra fra agli nei sui ci si le lo la il un di da in su al ed ma ad ha ho hai hanno era stato stati stata erano può solo tutto tutti tutte ogni cosa quando quanto quale quali dove dopo prima molto fare sempre ancora perché quindi senza oppure secondo essere se ne ci noi voi esso essa www http https com it articolo articoli pagina sito clicca leggi qui cookies cookie privacy continua commenti condividi grazie vorrei fatto viene ciao bene molto invece sempre poco oggi avere altro altra altri altre tempo dire così tanto anni anno giorni giorno possono parte stesso stessa modo cose tutte essere fa già noi voi lui lei se mi ti vi mio mia chi tra dal ai o e a i è".split()
    tfidf = TfidfVectorizer(lowercase=True, stop_words=sorted(set(stop)), min_df=5, max_df=.5,
                           max_features=25000, sublinear_tf=True, dtype=np.float32,
                           token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
    counts = tfidf.fit_transform([r["text"] for r in rows])
    terms = tfidf.get_feature_names_out()
    hosts = [urlsplit(r.get("url") or "").hostname or "" for r in rows]
    rng = np.random.default_rng(42)
    match_lookup = {r["cluster"]: r for r in matches}
    summaries, examples = [], []
    for group in sorted(set(labels)):
        indices = np.flatnonzero(labels == group)
        local_hosts = Counter(hosts[i] for i in indices)
        top_host, top_count = local_hosts.most_common(1)[0]
        term_scores = np.asarray(counts[indices].mean(axis=0)).ravel()
        keywords = terms[np.argsort(term_scores)[-12:][::-1]].tolist()
        overlaps = Counter(old_labels.get(rows[i]["sample_id"], -1) for i in indices)
        known = [(i, {r["writing"] for r in evidence.get(rows[i]["sample_id"], [])}) for i in indices]
        center = vectors[indices].mean(0)
        center /= np.linalg.norm(center)
        similarities = vectors[indices] @ center
        matching = match_lookup.get(int(group), {})
        summaries.append(dict(cluster=int(group), documents=len(indices), keywords=keywords,
            unique_hosts=len(local_hosts), largest_host=top_host, largest_host_fraction=top_count / len(indices),
            top_hosts=[f"{host}: {count}" for host, count in local_hosts.most_common(5)],
            mean_cosine_distance=float(np.mean(1 - similarities)),
            median_gpt_score=float(np.median([rows[i]["gpt_score"] for i in indices])),
            chunk_abstained=sum(rows[i]["chunk_score_status"] != "scored" for i in indices),
            documents_A=sum(rows[i]["subset"] == "A" for i in indices),
            known_word_salad=sum(writing == {"word_salad"} for _, writing in known),
            known_coherent=sum(writing == {"coherent"} for _, writing in known),
            conflicting_review_labels=sum(len(writing) > 1 for _, writing in known),
            seed43_best_cluster=matching.get("matched_cluster", -1),
            seed43_jaccard=matching.get("jaccard", 0.),
            reference_e5_clusters=[dict(cluster=int(c), overlap=int(n)) for c, n in overlaps.most_common(5)]))
        if group == -1:
            selections = [("random_noise", int(i)) for i in rng.choice(indices, min(12, len(indices)), replace=False)]
        else:
            selections = [("centroid", int(indices[i])) for i in np.argsort(similarities)[-2:][::-1]]
            selections += [("boundary", int(i)) for i in indices[np.argsort(probabilities[indices])[:2]]]
            selections += [("random", int(i)) for i in rng.choice(indices, min(2, len(indices)), replace=False)]
        selections += [("known_review", int(i)) for i, writing in known if "word_salad" in writing]
        for role, i in selections:
            row = rows[i]
            examples.append({k: row[k] for k in ["sample_id", "original_id", "url", "text", "gpt_score",
                "classifier_score", "chunk_distance", "chunk_count", "chunk_score_status"]} |
                dict(cluster=int(group), role=role, cluster_probability=float(probabilities[i]),
                     known_writing=sorted({r["writing"] for r in evidence.get(row["sample_id"], [])})))
    return summaries, examples


def render_catalog(output, summaries, examples, *, title="Gemma UMAP10 clusters · retained GPT95/chunk.10 documents"):
    by_cluster = defaultdict(list)
    for row in examples:
        by_cluster[row["cluster"]].append(row)
    cards = []
    for cluster in sorted(summaries, key=lambda r: -r["documents"]):
        c = cluster["cluster"]
        parts = []
        for row in by_cluster[c]:
            parts.append(f'<details><summary>{html.escape(row["role"])} · {html.escape(row["url"] or "")} · GPT {row["gpt_score"]:.3f}</summary>'
                         f'<p>{html.escape(row["sample_id"])}</p><pre>{html.escape(row["text"])}</pre></details>')
        title = cluster.get("review_title") or ""
        note = cluster.get("review_observation") or ""
        cards.append(f'<section id="c{c}"><h2>Cluster {c} · {cluster["documents"]:,} documents · {html.escape(title)}</h2>'
            f'<p>{html.escape(", ".join(cluster["keywords"]))}</p>'
            f'<p>Hosts: {cluster["unique_hosts"]} · Largest host: {html.escape(cluster["largest_host"])} '
            f'({cluster["largest_host_fraction"]:.1%}) · Chunk abstained: {cluster["chunk_abstained"]} · '
            f'Seed43 Jaccard: {cluster["seed43_jaccard"]:.3f} · Known salad/coherent: '
            f'{cluster["known_word_salad"]}/{cluster["known_coherent"]}</p><p>{html.escape(note)}</p>{"".join(parts)}</section>')
    page = '<!doctype html><meta charset="utf-8"><title>Retained Gemma clusters</title><style>body{max-width:1100px;margin:3em auto;font:16px system-ui;background:#fafafa;color:#222}section{padding:1em;background:white;margin:1em 0;border:1px solid #ddd}pre{white-space:pre-wrap;line-height:1.5}summary{cursor:pointer;padding:.6em}p{color:#555}</style>'
    page += f'<h1>{html.escape(title)}</h1><p>Cluster IDs are specific to seed42. Gray/noise cluster -1 remains retained. Examples and known audits are selected evidence, not corpus-purity estimates.</p><label>Search topics, hosts or cluster IDs <input id="search" type="search" style="width:50%;padding:.6em"></label>' + ''.join(cards)
    page += '<script>document.querySelector("#search").addEventListener("input", e=>{let q=e.target.value.toLocaleLowerCase();document.querySelectorAll("section").forEach(s=>s.hidden=!s.textContent.toLocaleLowerCase().includes(q));});</script>'
    (output / "catalog.html").write_text(page)


def plot(output, rows, labels, coordinates, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(20, 7), constrained_layout=True)
    order = np.random.default_rng(42).permutation(len(rows))
    colors = np.array([(.75, .77, .8, .25) if c < 0 else plt.get_cmap("turbo")((int(c) * .618034) % 1) for c in labels])
    axes[0].scatter(*coordinates[order].T, c=colors[order], s=2, linewidths=0, rasterized=True)
    for row in sorted([r for r in summaries if r["cluster"] >= 0], key=lambda r: -r["documents"])[:25]:
        location = np.median(coordinates[labels == row["cluster"]], axis=0)
        axes[0].text(*location, str(row["cluster"]), fontsize=8, bbox=dict(facecolor="white", alpha=.7, edgecolor="none", pad=.7))
    axes[0].set_title("Seed42 clusters · gray = retained noise")
    short = np.array([r["chunk_score_status"] != "scored" for r in rows])
    axes[1].scatter(*coordinates[order].T, c=np.where(short[order], "#dc7633", "#317f9a"), s=2, alpha=.5, linewidths=0)
    axes[1].set_title(f"Orange = chunk abstained ({short.sum():,})")
    gpt = np.array([r["gpt_score"] for r in rows])
    artist = axes[2].scatter(*coordinates[order].T, c=gpt[order], vmin=-2, vmax=-.0656348421,
                             cmap="viridis", s=2, alpha=.6, linewidths=0)
    axes[2].set_title("GPT score · all pass frozen GPT95")
    fig.colorbar(artist, ax=axes[2], label="H_good − H_salad (bits/token)", shrink=.7)
    for axis in axes:
        axis.set_xticks([]); axis.set_yticks([])
        axis.set_xlabel("UMAP display 1"); axis.set_ylabel("UMAP display 2")
    fig.suptitle(f"Gemma · {len(rows):,} retained Italian web documents · UMAP10 + leaf HDBSCAN", fontsize=17)
    fig.supxlabel("Separate 2D UMAP is display only. Clustering uses 10D UMAP; no PCA. Geometry does not establish text quality.", fontsize=11)
    fig.savefig(output / "overview.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ARTIFACTS / "fw2-gpt95-chunk10-100k")
    parser.add_argument("--embeddings", type=Path, default=ARTIFACTS / "seo-embeddings/gemma2-100k/embeddings.parquet")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="small prefix for an initial smoke check")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new output directory")
    original = json.loads((args.run / "manifest.json").read_text())
    if original["status"] != "completed":
        raise ValueError("Filtering run is not complete")
    paths = sorted((args.run / "retained").glob("*.parquet"))
    for path in paths:
        if file_hash(path) != original["output_checksums"][str(path.relative_to(args.run))]:
            raise ValueError(f"Retained source checksum changed: {path}")
    expected = original["result"]["partitions"]["retained"]["documents"]
    table = pq.read_table(paths)
    if len(table) != expected:
        raise ValueError("Retained row count mismatch")
    if file_hash(args.embeddings) != original["source"]["sha256"]:
        raise ValueError("Cached embedding source changed")
    if args.limit:
        table = table.slice(0, args.limit)
    rows = table.to_pylist()
    vectors = align_vectors(rows, pq.read_table(args.embeddings, columns=["sample_id", "original_id", "text", "embedding"]))
    evidence, audit_paths = audit_evidence()
    reference_path = ARTIFACTS / "seo-embeddings/joint-100k/joint/umap10_seed42_leaf50_10/assignments.parquet"
    old_labels = {r["sample_id"]: r["cluster"] for r in pq.read_table(reference_path).to_pylist()}
    args.output.mkdir(parents=True)
    inputs = args.output / "inputs"
    inputs.mkdir()
    shutil.copyfile(__file__, inputs / Path(__file__).name)
    shutil.copyfile(args.run / "manifest.json", inputs / "filter_manifest.json")
    shutil.copyfile(ROOT / "uv.lock", inputs / "uv.lock")
    sources = paths + [args.embeddings, args.embeddings.with_name("manifest.json"),
                      args.run / "manifest.json", reference_path, *audit_paths]
    manifest = dict(status="running", started_at=datetime.now(timezone.utc).isoformat(),
        documents=len(rows), retained_source_documents=expected, smoke_limit=args.limit,
        embedding_model=json.loads(args.embeddings.with_name("manifest.json").read_text())["model"],
        provenance=original["provenance"], policy=original["policy"],
        method=dict(reduction="UMAP only; no PCA", dimensions=10, metric="cosine", neighbors=30,
            min_dist=0., init="spectral", seeds=list(SEEDS), epochs="UMAP default (200 for full pool)",
            clusterer="sklearn HDBSCAN", min_cluster_size=50, min_samples=10, selection="leaf",
            cluster_metric="euclidean", threads=4, display="separate raw-vector UMAP2, seed42, same neighbor graph"),
        validation=dict(exact_ids_and_text=True, unit_vectors=True, verified_source_hashes=True),
        input_checksums={str(p.resolve()): file_hash(p) for p in sources},
        packages={p: version(p) for p in ["numpy", "pyarrow", "umap-learn", "pynndescent", "scikit-learn"]},
        command=shlex.join(["uv", "run", "--group", "embeddings", "python", "-m",
                            "experiments.seo.cluster_retained", *sys.argv[1:]]), results={})
    save(args.output / "manifest.json", manifest)
    all_labels, probabilities, coordinates, neighbors = {}, {}, None, None
    try:
        for seed in SEEDS:
            start = time.monotonic()
            reduced, labels, probs, display, graph = cluster_fit(vectors, seed, display=seed == 42)
            all_labels[seed], probabilities[seed] = labels, probs
            if display is not None:
                coordinates, neighbors = display, graph
            assignment = pa.table(dict(sample_id=[r["sample_id"] for r in rows], cluster=labels, probability=probs,
                umap_embedding=pa.FixedSizeListArray.from_arrays(pa.array(reduced.ravel()), 10)))
            pq.write_table(assignment, args.output / f"assignments_seed{seed}.parquet", compression="zstd")
            manifest["results"][str(seed)] = dict(clusters=len(set(labels) - {-1}),
                noise_documents=int(sum(labels == -1)), assigned_fraction=float(np.mean(labels >= 0)),
                seconds=time.monotonic() - start)
            save(args.output / "manifest.json", manifest)
            print(json.dumps(manifest["results"][str(seed)]), flush=True)
        consistency, matches = stability(all_labels[42], all_labels[43])
        manifest["stability"] = consistency
        write(args.output / "seed_matches.parquet", matches)
        summaries, examples = summarize(rows, vectors, all_labels[42], probabilities[42], matches, evidence, old_labels)
        write(args.output / "clusters.parquet", summaries)
        write(args.output / "examples.parquet", examples)
        write(args.output / "display.parquet", [dict(sample_id=r["sample_id"], x=float(x), y=float(y)) for r, (x, y) in zip(rows, coordinates)])
        assigned = all_labels[42] >= 0
        manifest["neighbor_agreement"] = float(np.mean(all_labels[42][neighbors[assigned, 1:11]] == all_labels[42][assigned, None])) if assigned.any() else None
        retained_lookup = {r["sample_id"]: i for i, r in enumerate(rows)}
        audits = []
        for key, records in evidence.items():
            i = retained_lookup.get(key)
            audits.append(dict(sample_id=key, writing=sorted({r["writing"] for r in records}),
                retained=i is not None, cluster_seed42=int(all_labels[42][i]) if i is not None else None,
                cluster_seed43=int(all_labels[43][i]) if i is not None else None,
                url=records[0].get("url"), fitting_document=any(r.get("fitting_document", r.get("added_to_training", False)) for r in records)))
        write(args.output / "known_review_fates.parquet", audits)
        render_catalog(args.output, summaries, examples)
        plot(args.output, rows, all_labels[42], coordinates, summaries)
        manifest.update(status="completed", finished_at=datetime.now(timezone.utc).isoformat())
        manifest["outputs"] = {str(p.relative_to(args.output)): file_hash(p) for p in args.output.rglob("*") if p.is_file() and p.name != "manifest.json"}
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
