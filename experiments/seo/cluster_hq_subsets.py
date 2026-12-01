"""Independently refit the prior Gemma clustering recipe on HQ-Plus top fractions."""

import argparse
from collections import Counter
import gc
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/dataset-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from experiments.seo.cluster_retained import cluster_fit
from experiments.seo.embed_cluster import file_hash


ROOT = Path(__file__).resolve().parents[2]


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def top_indices(table, fraction):
    """Exact nested ceil-sized subsets; rank by score, then original sample ID."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    ids = table["sample_id"].to_pylist()
    scores = table["hq_plus_score"].to_numpy()
    if len(set(ids)) != len(ids) or not np.isfinite(scores).all():
        raise ValueError("Duplicate IDs or nonfinite scores")
    ranked = sorted(range(len(table)), key=lambda i: (-float(scores[i]), ids[i]))
    return ranked[:math.ceil(len(table) * fraction)]


def catalog(rows, vectors, labels, probabilities, old_labels, seed):
    from sklearn.feature_extraction.text import TfidfVectorizer

    stop = "a ad ai al alla alle agli allo all anche ancora anno anni altri altro altre altra avere che chi ci come con cosa cui da dal dai dalla dalle dagli dallo dei del della delle degli dello dell di dove dopo due e ed è era erano essere fa fare fatto fra gli ha hai hanno ho i il in la le lo loro lui lei ma mi mio mia molto nei nel nella nelle negli nello nell ne non noi o ogni per più poi prima proprio quale quali quando quanto questa queste questo questi quella quello se secondo senza si sia solo sono su sui sul sulla sulle sullo suo sua sullo stato stati stata stesso stessa tra tre tu tuoi tutti tutte tutto una uno un vi voi viene vita volta www http https com it articolo articoli pagina sito leggi qui cookie cookies privacy continua commenti condividi grazie oggi tempo perché può possono sarà lavoro".split()
    tfidf = TfidfVectorizer(min_df=3, max_df=.6, max_features=20000, sublinear_tf=True,
        stop_words=sorted(set(stop)), dtype=np.float32, token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
    matrix = tfidf.fit_transform([r["text"] for r in rows])
    terms = tfidf.get_feature_names_out()
    summaries, examples = [], []
    rng = np.random.default_rng(seed)
    for label in sorted(set(labels)):
        indices = np.flatnonzero(labels == label)
        weights = np.asarray(matrix[indices].mean(axis=0)).ravel()
        keywords = terms[np.argsort(weights)[-10:][::-1]].tolist()
        scores = np.array([rows[i]["hq_plus_score"] for i in indices])
        overlaps = Counter(old_labels[rows[i]["sample_id"]] for i in indices)
        summaries.append(dict(cluster=int(label), documents=len(indices), keywords=keywords,
            mean_score=float(scores.mean()), median_score=float(np.median(scores)),
            at_least_05=int((scores >= .5).sum()),
            original_cluster_overlaps=[dict(cluster=int(k), documents=int(n)) for k,n in overlaps.most_common(6)]))
        center = vectors[indices].mean(0)
        center /= np.linalg.norm(center)
        nearest = indices[np.argsort(vectors[indices] @ center)[-2:][::-1]]
        selections = [("centroid", int(i)) for i in nearest]
        selections += [("random", int(rng.choice(indices)))]
        for role, index in selections:
            examples.append(dict(sample_id=rows[index]["sample_id"], cluster=int(label), role=role,
                url=rows[index]["url"], text=rows[index]["text"],
                score=rows[index]["hq_plus_score"], probability=float(probabilities[index])))
    return summaries, examples


def draw(ax, coordinates, labels, summaries, title, seed):
    order = np.random.default_rng(seed).permutation(len(labels))
    colors = np.array([(.7, .72, .75, .3) if c < 0 else
                       plt.get_cmap("turbo")((int(c) * .618034) % 1) for c in labels])
    ax.scatter(*coordinates[order].T, c=colors[order], s=3, linewidths=0, rasterized=True)
    for group in sorted([r for r in summaries if r["cluster"] >= 0], key=lambda r: -r["documents"])[:12]:
        ax.text(*np.median(coordinates[labels == group["cluster"]], axis=0), str(group["cluster"]),
                fontsize=8, bbox=dict(facecolor="white", alpha=.8, edgecolor="none", pad=.7))
    ax.set(title=title, xlabel="Fresh UMAP display 1", ylabel="Fresh UMAP display 2", aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])


def run(args, metadata):
    source_path = args.scores / "scores.parquet"
    embedding_path = args.embeddings
    score_manifest = json.loads((args.scores / "manifest.json").read_text())
    old_manifest = json.loads((args.previous / "manifest.json").read_text())
    assert score_manifest["status"] == old_manifest["status"] == "completed"
    assert file_hash(source_path) == score_manifest["scores_sha256"]
    assert file_hash(embedding_path) == old_manifest["input_checksums"][str(embedding_path.resolve())]
    assert all(old_manifest["input_checksums"][r["path"]] == r["sha256"] for r in score_manifest["source"]["files"])
    scores = pq.read_table(source_path, columns=["sample_id", "hq_plus_score", "hq_plus_logit", "hq_source_file_row"])
    assert len(scores) == 70836
    old_assignments = pq.read_table(args.previous / "assignments_seed42.parquet", columns=["sample_id", "cluster"])
    old_labels = dict(zip(old_assignments["sample_id"].to_pylist(), old_assignments["cluster"].to_pylist()))
    assert set(old_labels) == set(scores["sample_id"].to_pylist())
    selections = {fraction:top_indices(scores, fraction) for fraction in args.fractions}
    for small, large in zip(sorted(selections), sorted(selections)[1:]):
        assert set(selections[small]) <= set(selections[large])
    max_selection = selections[max(args.fractions)]
    score_rows = scores.to_pylist()
    wanted = {score_rows[i]["sample_id"] for i in max_selection}
    records = {}
    wanted_array = pa.array(sorted(wanted))
    columns = ["sample_id", "original_id", "url", "text", "hq_plus_score", "hq_plus_logit", "hq_source_file_row", "hq_truncated"]
    for batch in pq.ParquetFile(source_path).iter_batches(batch_size=256, columns=columns):
        selected = batch.filter(pc.is_in(batch.column("sample_id"), value_set=wanted_array))
        for row in selected.to_pylist():
            records[row["sample_id"]] = row
    assert set(records) == wanted
    embeddings = pq.read_table(embedding_path, columns=["sample_id", "original_id", "embedding"])
    lookup = {key:i for i,key in enumerate(embeddings["sample_id"].to_pylist())}
    assert len(lookup) == len(embeddings)
    wanted_ids = sorted(wanted)
    selected = embeddings.take(pa.array([lookup[key] for key in wanted_ids], type=pa.int64()))
    assert selected["original_id"].to_pylist() == [records[key]["original_id"] for key in wanted_ids]
    values = selected["embedding"].combine_chunks()
    all_vectors = values.values.to_numpy().reshape(len(wanted_ids), 768).copy()
    del embeddings, selected, values, lookup
    lookup = {key:i for i,key in enumerate(wanted_ids)}
    assert np.isfinite(all_vectors).all()
    np.testing.assert_allclose(np.linalg.norm(all_vectors, axis=1), 1, atol=2e-6)
    metadata.update(source_documents=len(scores), source_score_manifest=str((args.scores / "manifest.json").resolve()),
        source_provenance=score_manifest["source_provenance"], embedding_model=old_manifest["embedding_model"],
        input_checksums={str(p.resolve()):file_hash(p) for p in [source_path,embedding_path,args.previous / "assignments_seed42.parquet"]},
        validation=dict(nested_top_subsets=True, exact_ids_and_original_ids=True, unit_vectors=True, source_hashes=True))
    save(args.output / "manifest.json", metadata)
    fig, axes = plt.subplots(1, len(args.fractions), figsize=(7*len(args.fractions), 7), squeeze=False, layout="constrained")
    previous_ids = set()
    for position, fraction in enumerate(sorted(args.fractions)):
        start = time.monotonic()
        ranked = selections[fraction]
        if args.smoke_limit:
            ranked = ranked[:args.smoke_limit]
        rank_lookup = {score_rows[i]["sample_id"]:rank+1 for rank,i in enumerate(selections[fraction])}
        ids = sorted([score_rows[i]["sample_id"] for i in ranked], key=lambda key:records[key]["hq_source_file_row"])
        if not args.smoke_limit:
            assert previous_ids <= set(ids)
            previous_ids = set(ids)
        rows = [records[key] | dict(hq_rank=rank_lookup[key]) for key in ids]
        vectors = all_vectors[[lookup[key] for key in ids]]
        path = args.output / f"top-{int(round(fraction*100)):02d}"
        path.mkdir()
        pq.write_table(pa.Table.from_pylist(rows), path / "documents.parquet", compression="zstd")
        cutoff = float(min(r["hq_plus_score"] for r in rows))
        state = dict(status="fitting", fraction=fraction, documents=len(rows), score_cutoff=cutoff,
                     rounding="ceil(N*fraction)", tie_break="Descending score, then ascending sample_id; exact count",
                     fit_order="Original retained source row order", smoke_limit=args.smoke_limit)
        save(path / "manifest.json", state)
        print(f"Fitting top {fraction:.0%}: {len(rows)} pages, minimum score {cutoff:.8g}", flush=True)
        reduced, labels, probabilities, coordinates, graph = cluster_fit(vectors, args.seed,
            epochs=30 if args.smoke_limit else None, display=True)
        assert reduced.shape == (len(rows),10) and coordinates.shape == (len(rows),2)
        assert np.isfinite(reduced).all() and np.isfinite(coordinates).all()
        assert len(labels) == len(probabilities) == len(rows)
        summaries, examples = catalog(rows,vectors,labels,probabilities,old_labels,args.seed)
        assignment = pa.table(dict(sample_id=ids, hq_plus_score=[r["hq_plus_score"] for r in rows], cluster=labels,
            probability=probabilities, umap_embedding=pa.FixedSizeListArray.from_arrays(pa.array(reduced.ravel()),10)))
        pq.write_table(assignment, path / "assignments.parquet", compression="zstd")
        pq.write_table(pa.table(dict(sample_id=ids, x=coordinates[:,0], y=coordinates[:,1])), path / "display.parquet")
        pq.write_table(pa.Table.from_pylist(summaries), path / "clusters.parquet")
        pq.write_table(pa.Table.from_pylist(examples), path / "examples.parquet", compression="zstd")
        original_counts = Counter(old_labels.values())
        subset_counts = Counter(old_labels[key] for key in ids)
        pq.write_table(pa.Table.from_pylist([dict(original_cluster=int(c), original_documents=n,
            selected_documents=subset_counts[c], selected_fraction=subset_counts[c]/n) for c,n in sorted(original_counts.items())]),
            path / "source_cluster_retention.parquet")
        assigned = labels >= 0
        state.update(status="completed", clusters=len(set(labels)-{-1}), noise_documents=int((labels<0).sum()),
            assigned_fraction=float(assigned.mean()), seconds=time.monotonic()-start,
            neighbor_agreement=float(np.mean(labels[graph[assigned,1:11]]==labels[assigned,None])) if assigned.any() else None,
            validation=dict(exact_subset_ids=True, finite_coordinates=True,
                            probability_range=bool(((probabilities>=0)&(probabilities<=1)).all())))
        assert state["validation"]["probability_range"]
        title=f"Top {fraction:.0%} · {len(rows):,} pages\n{state['clusters']} clusters · {state['noise_documents']/len(rows):.1%} noise"
        draw(axes[0,position],coordinates,labels,summaries,title,args.seed)
        own, ax = plt.subplots(figsize=(9,8), layout="constrained")
        draw(ax,coordinates,labels,summaries,title,args.seed)
        own.savefig(path / "overview.png", dpi=180, facecolor="white")
        plt.close(own)
        state["output_checksums"]={p.name:file_hash(p) for p in path.iterdir() if p.is_file() and p.name!="manifest.json"}
        save(path / "manifest.json", state)
        metadata["variants"][str(fraction)]=state
        save(args.output / "manifest.json", metadata)
        print(json.dumps(state | {"output_checksums":"in variant manifest"}),flush=True)
        del vectors, rows, reduced, labels, probabilities, coordinates, graph, summaries, examples, assignment
        gc.collect()
    fig.suptitle("Independent Gemma UMAP and clustering after HQ-Plus selection", fontsize=17)
    fig.supxlabel("Each panel is independently fitted; positions and cluster colors are not shared. Gray = retained HDBSCAN noise.",fontsize=11)
    fig.savefig(args.output / "comparison.png", dpi=180, facecolor="white")
    fig.savefig(args.output / "comparison.pdf", dpi=180, facecolor="white")
    plt.close(fig)
    metadata.update(status="completed", finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
    save(args.output / "manifest.json", metadata)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores",type=Path,default=ROOT / "artifacts/seo-filtering/hq-plus-retained-full-v2")
    parser.add_argument("--embeddings",type=Path,default=ROOT / "artifacts/seo-embeddings/gemma2-100k/embeddings.parquet")
    parser.add_argument("--previous",type=Path,default=ROOT / "artifacts/fw2-gpt95-chunk10-100k-clusters")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--fractions",type=float,nargs="+",default=[.1,.25,.5])
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--smoke-limit",type=int)
    args=parser.parse_args()
    if len(set(args.fractions))!=len(args.fractions) or any(not 0<f<=1 for f in args.fractions):
        parser.error("fractions must be distinct and in (0,1]")
    args.fractions=sorted(args.fractions)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output / "inputs").mkdir()
    for path in [Path(__file__),ROOT / "experiments/seo/cluster_retained.py", ROOT / "uv.lock"]:
        shutil.copy2(path,args.output / "inputs" / path.name)
    metadata=dict(status="running",started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),command=sys.argv,
        seed=args.seed, variants={}, smoke_limit=args.smoke_limit, synthetic=False,
        method=dict(encoder="Frozen cached Gemma vectors; no inference or PCA", umap_dimensions=10,
            metric="cosine",neighbors=30,min_dist=0,init="spectral",epochs="default: 500 below 10k, 200 otherwise; 30 for smoke test",
            clustering="sklearn HDBSCAN",min_cluster_size=50,min_samples=10,selection="leaf",cluster_metric="euclidean",
            display="Fresh separate 2D UMAP per subset, same neighbor graph",seed=args.seed,threads=4),
        packages={p:version(p) for p in ["numpy","pyarrow","umap-learn","pynndescent","scikit-learn"]})
    save(args.output / "manifest.json",metadata)
    try:
        run(args,metadata)
    except BaseException:
        metadata.update(status="failed",error=traceback.format_exc())
        save(args.output / "manifest.json",metadata)
        raise


if __name__=="__main__":
    main()
