"""Compare independent XLM-R chunks and shared HQ token states on frozen reviews.

Exploratory ranking comparison only: no threshold fitting or pipeline changes.
"""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
import torch

from pipelines.hq_plus import XLMREncoder, embedding_metadata, mean_pool, load_hq_head
from pipelines.score_hq_plus import ROOT, checksum, now, write_json


SIZE = 128
CACHE = ROOT / "artifacts/.cache/huggingface/hub"


def adjacent_distance(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    if len(vectors) < 2:
        return None
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or (norms == 0).any():
        raise ValueError("Expected finite nonzero chunk vectors")
    vectors = vectors / norms
    return float(np.mean(1 - np.clip((vectors[:-1] * vectors[1:]).sum(1), -1, 1)))


def pool_windows(states, lengths, size=SIZE):
    """Pool contiguous content chunks, including chunks crossing a context boundary.

    States exclude BOS/EOS/padding. Incomplete document tails are discarded.
    """
    content = np.concatenate([row[:length] for row, length in zip(states, lengths)])
    count = len(content) // size
    return content[:count * size].reshape(count, size, content.shape[-1]).mean(1)


@torch.inference_mode()
def encode_rows(encoder, rows, batch_size):
    pooled, states = [], []
    for start in range(0, len(rows), batch_size):
        group = rows[start:start + batch_size]
        inputs = encoder.tokenizer.pad({"input_ids": group}, padding=True, return_tensors="pt").to(encoder.device)
        hidden = encoder.model(**inputs).last_hidden_state
        pooled.extend(mean_pool(hidden, inputs["attention_mask"]).cpu().numpy())
        states.extend(hidden[i, 1:len(row) - 1].float().cpu().numpy() for i, row in enumerate(group))
    return np.asarray(pooled), states


def metrics(rows, keys, seed):
    # Identical eligible IDs for every primary comparison; separate coverage below.
    matched = [row for row in rows if all(row[key] is not None for key in keys)]
    labels = np.array([r["writing"] == "word_salad" for r in matched])
    scores = {key: np.array([r[key] for r in matched]) for key in keys}
    rng = np.random.default_rng(seed)
    positives, negatives = np.flatnonzero(labels), np.flatnonzero(~labels)
    draws = [np.r_[rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))]
             for _ in range(2000)]
    values = {key: [roc_auc_score(labels[ix], score[ix]) for ix in draws] for key, score in scores.items()}
    result = dict(documents=len(matched), classes=dict(Counter(r["writing"] for r in matched)), methods={})
    for key, score in scores.items():
        cluster_aucs = []
        for cluster in sorted({r["cluster"] for r in matched}):
            ix = np.array([i for i, r in enumerate(matched) if r["cluster"] == cluster])
            if len(set(labels[ix])) == 2:
                cluster_aucs.append(roc_auc_score(labels[ix], score[ix]))
        result["methods"][key] = dict(auc=float(roc_auc_score(labels, score)),
            bootstrap95=np.quantile(values[key], [.025, .975]).tolist(),
            macro_cluster_auc=float(np.mean(cluster_aucs)) if cluster_aucs else None,
            quantiles=np.quantile(score, [0, .1, .5, .9, 1]).tolist())
        if key != "gemma_full":
            result["methods"][key]["auc_delta_vs_gemma95"] = np.quantile(
                np.array(values[key]) - values["gemma_full"], [.025, .975]).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="First N reviewed IDs for a smoke run")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261110)
    args = parser.parse_args()
    if args.limit < 0 or args.batch_size < 1:
        parser.error("limit must be nonnegative and batch-size positive")
    reviews_path = ROOT / "artifacts/seo-filtering/gpt-cluster-distributions-v1/reviewed_scores.parquet"
    baseline_path = ROOT / "artifacts/seo-filtering/score-cascade-pilot-v2/scores.parquet"
    feature_manifest = ROOT / "artifacts/seo-embeddings/xlmr-hq-labels-v1/manifest.json"
    source_manifest = json.loads(feature_manifest.read_text())
    source_path = Path(source_manifest["source"]["path"])
    if checksum(source_path) != source_manifest["source"]["sha256"]:
        raise ValueError("Frozen source checksum mismatch")
    baseline = {r["sample_id"]: r for r in pq.read_table(baseline_path).to_pylist()}
    reviews = [r for r in pq.read_table(reviews_path).to_pylist()
               if r["writing"] in ("word_salad", "coherent")]
    if args.limit:
        reviews = reviews[:args.limit]
    assert len({r["sample_id"] for r in reviews}) == len(reviews)
    assert all(not r["gpt_fitting_document"] and not r["gpt_fitting_domain"] for r in reviews)
    wanted = {r["sample_id"] for r in reviews}
    texts = {}
    for batch in pq.ParquetFile(source_path).iter_batches(batch_size=256, columns=["sample_id", "text"]):
        for r in batch.to_pylist():
            if r["sample_id"] in wanted:
                texts[r["sample_id"]] = r["text"]
    assert set(texts) == wanted <= baseline.keys()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "inputs").mkdir()
    paths = [reviews_path, baseline_path, source_path, feature_manifest, Path(__file__),
             ROOT / "pipelines/hq_plus.py", ROOT / "uv.lock"]
    manifest = dict(status="running", started_at=now(), argv=sys.argv, seed=args.seed,
        documents=len(reviews), classes=dict(Counter(r["writing"] for r in reviews)),
        encoder=embedding_metadata(), device=args.device, batch_size=args.batch_size,
        chunk_tokens=SIZE, source_provenance=source_manifest["provenance"],
        input_checksums={str(p): checksum(p) for p in paths},
        methods=dict(gemma_full="Cached independent full-document 128 Gemma-token chunks; collapsed whitespace",
            xlmr_independent_full="Independent 128 XLM-R-token chunks, BOS/EOS included in mean; collapsed whitespace",
            xlmr_independent_prefix="First three independently encoded chunks (384 content tokens)",
            xlmr_shared_prefix="Three 128-token content means from the exact raw-text HQ prefix hidden states",
            xlmr_shared_full="Raw text; contiguous 128-token content means across all 510-content-token windows; BOS/EOS excluded"),
        tail_policy="Discard incomplete 128-token document tails; shared full chunks can span windows",
        hypothesis="Larger mean adjacent cosine distance ranks word salad higher; do not flip signs or tune thresholds",
        limitations="Known targeted/score-stratified reviews, not a new benchmark; tokenizers/coverage/context/pooling differ; document bootstrap ignores domain dependence",
        pipeline_changed=False, synthetic=False)
    for p in [Path(__file__), ROOT / "pipelines/hq_plus.py", ROOT / "uv.lock"]:
        shutil.copy2(p, args.output / "inputs" / p.name)
    write_json(args.output / "manifest.json", manifest)
    pq.write_table(pa.Table.from_pylist([dict(sample_id=r["sample_id"], text=texts[r["sample_id"]],
        writing=r["writing"], cluster=r["cluster"], domain=r["domain"], audit_origin=r["audit_origin"])
        for r in reviews]), args.output / "documents.parquet", compression="zstd")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    encoder = XLMREncoder(args.device, CACHE, local_files_only=True)
    head, _ = load_hq_head(args.device, CACHE, local_files_only=True)
    tokenizer = encoder.tokenizer
    output, vectors_out, checks = [], [], []
    workload = Counter()
    started = time.monotonic()
    for index, review in enumerate(reviews):
        key = review["sample_id"]
        text = texts[key]
        raw_ids = tokenizer(text, truncation=False, verbose=False)["input_ids"]
        content = raw_ids[1:-1]
        assert raw_ids == [tokenizer.bos_token_id] + content + [tokenizer.eos_token_id]
        windows = [[tokenizer.bos_token_id] + content[i:i + 510] + [tokenizer.eos_token_id]
                   for i in range(0, len(content), 510)]
        prefix_start = time.monotonic()
        pooled, states = encode_rows(encoder, windows[:1], args.batch_size)
        if args.device == "cuda":
            torch.cuda.synchronize()
        workload["hq_prefix_seconds"] += time.monotonic() - prefix_start
        prefix_vectors = pool_windows(states, [len(windows[0]) - 2])
        with torch.inference_mode():
            hq_score = float(head(torch.tensor(pooled[:1], device=args.device)).sigmoid().item())
        # Verify the exact document feature path while doing the first small sample.
        if index < 8:
            expected, _ = encoder.embed([text])
            error = float(np.max(np.abs(pooled[0] - expected[0].cpu().numpy())))
            np.testing.assert_allclose(pooled[0], expected[0].cpu().numpy(), atol=.002, rtol=1e-4)
            checks.append(error)
        extra_start = time.monotonic()
        if len(windows) > 1:
            _, extra = encode_rows(encoder, windows[1:], args.batch_size)
            states.extend(extra)
        shared = pool_windows(states, [len(w) - 2 for w in windows])
        if args.device == "cuda":
            torch.cuda.synchronize()
        workload["shared_extra_seconds"] += time.monotonic() - extra_start
        collapsed = tokenizer(" ".join(text.split()), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        independent_rows = [[tokenizer.bos_token_id] + collapsed[i:i + SIZE] + [tokenizer.eos_token_id]
                            for i in range(0, len(collapsed) - SIZE + 1, SIZE)]
        independent_start = time.monotonic()
        independent, _ = encode_rows(encoder, independent_rows, args.batch_size)
        if args.device == "cuda":
            torch.cuda.synchronize()
        workload["independent_seconds"] += time.monotonic() - independent_start
        row = dict(sample_id=key, writing=review["writing"], cluster=review["cluster"], domain=review["domain"],
            audit_origin=review["audit_origin"], gemma_full=baseline[key]["chunk_distance"],
            gemma_chunks=baseline[key]["chunks"], gpt_score=baseline[key]["gpt_score"],
            xlmr_independent_full=adjacent_distance(independent),
            xlmr_independent_prefix=adjacent_distance(independent[:3]),
            xlmr_shared_prefix=adjacent_distance(prefix_vectors), xlmr_shared_full=adjacent_distance(shared),
            xlmr_independent_chunks=len(independent), xlmr_shared_chunks=len(shared),
            xlmr_prefix_chunks=len(prefix_vectors), raw_content_tokens=len(content), hq_plus_score=hq_score)
        output.append(row)
        for method, vectors in [("independent", independent), ("shared", shared)]:
            vectors_out.extend(dict(sample_id=key, method=method, chunk_index=i, embedding=v.tolist())
                               for i, v in enumerate(vectors))
        workload.update(hq_prefix_inputs=1, shared_extra_inputs=len(windows) - 1,
                        independent_inputs=len(independent_rows),
                        hq_prefix_tokens=len(windows[0]), shared_extra_tokens=sum(map(len, windows[1:])),
                        independent_tokens=sum(map(len, independent_rows)))
        if (index + 1) % 32 == 0 or index == 0:
            print(f"Scored {index + 1}/{len(reviews)}", flush=True)
    pq.write_table(pa.Table.from_pylist(output), args.output / "scores.parquet", compression="zstd")
    schema = pa.schema([("sample_id", pa.string()), ("method", pa.string()), ("chunk_index", pa.int64()),
                        ("embedding", pa.list_(pa.float32(), 768))])
    pq.write_table(pa.Table.from_pylist(vectors_out, schema=schema), args.output / "chunks.parquet", compression="zstd")
    if not args.limit:
        keys = ["gemma_full", "xlmr_independent_full", "xlmr_independent_prefix", "xlmr_shared_prefix", "xlmr_shared_full", "gpt_score"]
        report = dict(matched_all=metrics(output, keys, args.seed),
            matched_full_document=metrics(output, ["gemma_full", "xlmr_independent_full", "xlmr_shared_full"], args.seed),
            coverage={k: dict(scored=sum(r[k] is not None for r in output),
                missing_classes=dict(Counter(r["writing"] for r in output if r[k] is None))) for k in keys})
        write_json(args.output / "comparison.json", report)
        print(json.dumps(report, indent=2))
    manifest.update(status="completed", finished_at=now(), elapsed_seconds=time.monotonic() - started,
        workload=dict(workload), feature_parity_checks=len(checks), max_prefix_feature_error=max(checks),
        versions={p: version(p) for p in ["torch", "transformers", "numpy", "pyarrow", "scikit-learn"]},
        hardware=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        outputs={p.name: checksum(p) for p in args.output.glob("*.parquet")})
    if (args.output / "comparison.json").exists():
        manifest["outputs"]["comparison.json"] = checksum(args.output / "comparison.json")
    write_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
