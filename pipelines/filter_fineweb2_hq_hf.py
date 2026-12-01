"""Filter the full Italian FineWeb2-HQ (278 shards) in parallel Colab chunks and upload to one HF dataset repo.

Applies:
  1. BaselineFilter (language_score >= 0.98, 500 <= chars <= 50_000, bad_domains, non_alnum <= 0.30)
  2. Shared XLM-R 3-class FFN classifier (argmax == good_text; length-sorted GPU batches)
  3. Paired GPT95 filter (H_good - H_salad <= -0.06563484210991356)

Chunk coherence filtering is omitted.

Multiple collaborators can run disjoint chunks concurrently against the SAME HF dataset repo:
  python -u -m pipelines.filter_fineweb2_hq_hf --repo-id <org/repo> --num-chunks 6 --chunk 1
  python -u -m pipelines.filter_fineweb2_hq_hf --repo-id <org/repo> --num-chunks 6 --chunk 4

After all chunks finish, aggregate top-level manifest.json and dataset card:
  python -u -m pipelines.filter_fineweb2_hq_hf --repo-id <org/repo> --num-chunks 6 --finalize
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from urllib.parse import urlsplit

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipelines.download_fineweb2_hq import NON_EMBEDDING_COLUMNS, fetch_remote_shard


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "models/quality_filter"
SOURCE_DATASET = "epfml/FineWeb2-HQ"
SOURCE_CONFIG = "ita_Latn"
SOURCE_REVISION = "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e"
SOURCE_LICENSE = "odc-by"

EXTRA_FIELDS = [
    pa.field("source_shard", pa.string()),
    pa.field("source_row", pa.int64()),
    pa.field("classifier_score", pa.float64()),
    pa.field("classifier_prediction", pa.string()),
    pa.field("gpt_score", pa.float64()),
]


@dataclass(frozen=True)
class BaselineConfig:
    min_language_score: float = 0.98
    max_non_alphanumeric_ratio: float = 0.30
    min_chars: int = 500
    max_chars: int = 50_000

    def validate(self):
        for name in ("min_language_score", "max_non_alphanumeric_ratio"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 1 <= self.min_chars <= self.max_chars:
            raise ValueError("length bounds must satisfy 1 <= min_chars <= max_chars")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def hostname(value: str) -> str:
    try:
        host = urlsplit(value if "://" in value else f"//{value}").hostname
        return host.rstrip(".").encode("idna").decode("ascii").lower() if host else ""
    except (ValueError, UnicodeError):
        return ""


def load_bad_domains(folder: Path) -> set[str]:
    files = sorted(folder.glob("*.txt"))
    if not files:
        raise ValueError(f"no domain lists found in {folder}")
    domains = set()
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            entry = line.split("#", 1)[0].strip()
            if not entry:
                continue
            domain = hostname(entry)
            if not domain:
                raise ValueError(f"invalid domain in {path}:{number}: {entry!r}")
            domains.add(domain)
    return domains


def baseline_check(text: str, url: str | None, language_score, config: BaselineConfig, bad_domains: set[str]) -> str | None:
    """Exact datatrove-free equivalent of pipelines.fineweb2.BaselineFilter.filter; returns None if kept."""
    if (
        not isinstance(language_score, (int, float))
        or isinstance(language_score, bool)
        or not math.isfinite(language_score)
        or not 0 <= language_score <= 1
    ):
        return "invalid_language_score"
    if language_score < config.min_language_score:
        return "language_score"
    length = len(text)
    if length < config.min_chars:
        return "too_short"
    if length > config.max_chars:
        return "too_long"
    host = hostname(url or "")
    if not host:
        return "invalid_url"
    labels = host.split(".")
    if any(".".join(labels[i:]) in bad_domains for i in range(len(labels))):
        return "bad_domain"
    ratio = sum(not char.isalnum() for char in text) / length
    if ratio > config.max_non_alphanumeric_ratio:
        return "non_alphanumeric"
    return None


def chunk_slice(items: list, num_chunks: int, chunk: int) -> list:
    """Return disjoint contiguous slice for 1-indexed chunk in 1..num_chunks."""
    if not 1 <= chunk <= num_chunks:
        raise ValueError(f"chunk ({chunk}) must be in 1..{num_chunks}")
    if num_chunks > len(items):
        raise ValueError(f"num_chunks ({num_chunks}) exceeds item count ({len(items)})")
    start = ((chunk - 1) * len(items)) // num_chunks
    end = (chunk * len(items)) // num_chunks
    return items[start:end]


def list_upstream_shards(revision: str = SOURCE_REVISION) -> list[str]:
    from huggingface_hub import HfApi, RepoFile

    api = HfApi()
    shards = sorted(
        entry.path
        for entry in api.list_repo_tree(
            SOURCE_DATASET,
            repo_type="dataset",
            revision=revision,
            path_in_repo=SOURCE_CONFIG,
            recursive=False,
        )
        if isinstance(entry, RepoFile) and entry.path.endswith(".parquet")
    )
    if not shards:
        raise ValueError(f"No parquet shards found at {SOURCE_DATASET}@{revision}/{SOURCE_CONFIG}")
    return shards


def load_policy_and_verify_models(assets_dir: Path) -> dict:
    from pipelines.hq_plus import embedding_metadata

    policy_path = assets_dir / "policy.json"
    policy_doc = json.loads(policy_path.read_text(encoding="utf-8"))
    selected = [p for p in policy_doc["policies"] if p["name"] == "cascade_95_0.10"]
    if len(selected) != 1:
        raise ValueError("cascade_95_0.10 policy not found in policy.json")
    policy = selected[0]

    cls_dir = assets_dir / "classifier"
    cls_manifest = json.loads((cls_dir / "manifest.json").read_text(encoding="utf-8"))
    if cls_manifest.get("status") != "completed" or cls_manifest.get("embedding_model") != embedding_metadata():
        raise ValueError("Classifier manifest does not match frozen XLM-R contract")
    if sha256(cls_dir / "model.pt") != cls_manifest["outputs"]["model.pt"]:
        raise ValueError("Classifier model.pt checksum mismatch")

    gpt_dir = assets_dir / "gpt"
    gpt_manifest = json.loads((gpt_dir / "manifest.json").read_text(encoding="utf-8"))
    if gpt_manifest.get("status") not in ("completed", "evaluated"):
        raise ValueError("GPT manifest is not complete")
    pilot_hashes = policy_doc["input_checksums"]
    for name in ("manifest.json", "classifier.json"):
        if sha256(gpt_dir / name) != pilot_hashes[f"artifacts/seo-classifier/gpt-sentencepiece-v1/{name}"]:
            raise ValueError(f"GPT {name} checksum mismatch")
    for name in ("sentencepiece.model", "good_augmented.pt", "salad_augmented.pt"):
        if sha256(gpt_dir / name) != gpt_manifest["outputs"][name]:
            raise ValueError(f"GPT {name} checksum mismatch")

    return policy


class FastQualityScorer:
    """Length-sorted batched XLM-R FFN + paired GPT95 scorer using the exact frozen contracts."""

    def __init__(self, assets_dir: Path, *, gpt_cut: float, device: str, xlmr_batch_size: int,
                 gpt_batch_size: int, cache_dir: Path | None = None, local_files_only: bool = False):
        import sentencepiece as spm
        import torch
        from experiments.seo.train_classifier import load_model
        from experiments.seo.train_gpt import GPTLM
        from experiments.seo.train_gru import load_pair
        from pipelines.hq_plus import XLMREncoder, embedding_metadata

        self.device = device
        self.gpt_cut = float(gpt_cut)
        self.xlmr_batch_size = xlmr_batch_size
        self.gpt_batch_size = gpt_batch_size

        t0 = time.perf_counter()
        self.classifier, _ = load_model(assets_dir / "classifier/model.pt", device, embedding_metadata())
        self.encoder = XLMREncoder(device, cache_dir or (ROOT / "artifacts/.cache/huggingface/hub"), local_files_only)
        self.xlmr_load_seconds = time.perf_counter() - t0

        t1 = time.perf_counter()
        gpt_dir = assets_dir / "gpt"
        self.gpt_selected, self.gpt_models = load_pair(gpt_dir, device, GPTLM)
        self.sp = spm.SentencePieceProcessor(model_file=str(gpt_dir / "sentencepiece.model"))
        self.gpt_load_seconds = time.perf_counter() - t1

    def _sync(self):
        if self.device == "cuda":
            import torch
            torch.cuda.synchronize()

    def score_classifier(self, texts: list[str]) -> tuple[list[float | None], list[str | None], float]:
        import torch
        from pipelines.hq_plus import mean_pool, tokenize_batch

        if not texts:
            return [], [], 0.0
        self._sync()
        t0 = time.perf_counter()
        rows, _ = tokenize_batch(self.encoder.tokenizer, texts)
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        scores: list[float | None] = [None] * len(texts)
        preds: list[str | None] = [None] * len(texts)

        with torch.inference_mode():
            for start in range(0, len(order), self.xlmr_batch_size):
                idx = order[start:start + self.xlmr_batch_size]
                batch_rows = [rows[i] for i in idx]
                inputs = self.encoder.tokenizer.pad(
                    {"input_ids": batch_rows}, padding=True, return_tensors="pt"
                ).to(self.device)
                hidden = self.encoder.model(**inputs).last_hidden_state
                vectors = mean_pool(hidden, inputs["attention_mask"])
                probs = self.classifier(vectors).softmax(-1).cpu()
                for orig_i, prob_row in zip(idx, probs):
                    if bool(torch.isfinite(prob_row).all()):
                        scores[orig_i] = float(prob_row[2])
                        preds[orig_i] = ("word_salad", "legible_bad", "good_text")[int(prob_row.argmax())]
        self._sync()
        return scores, preds, time.perf_counter() - t0

    def score_gpt(self, texts: list[str]) -> tuple[list[float], float]:
        from experiments.seo.train_gru import losses, normalize

        if not texts:
            return [], 0.0
        self._sync()
        t0 = time.perf_counter()
        ids = [self.sp.encode(normalize(t)) for t in texts]
        good, bad = [
            losses(model, ids, self.gpt_selected["context"], batch_size=self.gpt_batch_size, device=self.device)
            for model in self.gpt_models
        ]
        self._sync()
        return (good - bad).tolist(), time.perf_counter() - t0


def filter_table(
    table: pa.Table,
    source_shard: str,
    baseline_config: BaselineConfig,
    bad_domains: set[str],
    scorer: FastQualityScorer,
    *,
    buffer_docs: int = 1024,
    max_docs: int | None = None,
) -> tuple[pa.Table, dict]:
    """Filter one in-memory Arrow table through Baseline -> XLM-R FFN -> paired GPT95."""
    if max_docs is not None and len(table) > max_docs:
        table = table.slice(0, max_docs)

    source_schema = table.schema.remove_metadata()
    out_schema = pa.schema(list(source_schema) + EXTRA_FIELDS)

    counts = Counter()
    rejected = Counter()
    classifier_preds = Counter()
    stage_seconds = dict(baseline=0.0, classifier=0.0, gpt=0.0)
    stage_docs_in = dict(baseline=0, classifier=0, gpt=0)
    stage_chars_in = dict(baseline=0, classifier=0, gpt=0)

    kept_indices = []
    kept_cls_scores = []
    kept_cls_preds = []
    kept_gpt_scores = []

    texts_col = table["text"].to_pylist()
    urls_col = table["url"].to_pylist()
    lang_col = table["language_score"].to_pylist()

    pending_idx = []
    pending_texts = []

    def flush_gpu():
        nonlocal pending_idx, pending_texts
        if not pending_idx:
            return
        n_cls = len(pending_idx)
        c_cls = sum(len(t) for t in pending_texts)
        cls_scores, cls_preds, dt_cls = scorer.score_classifier(pending_texts)
        stage_seconds["classifier"] += dt_cls
        stage_docs_in["classifier"] += n_cls
        stage_chars_in["classifier"] += c_cls

        gpt_idx, gpt_texts, gpt_cscores, gpt_cpreds = [], [], [], []
        for orig_i, txt, sc, pr in zip(pending_idx, pending_texts, cls_scores, cls_preds):
            classifier_preds[pr or "invalid"] += 1
            if sc is None or not math.isfinite(sc):
                rejected["classifier/invalid_classifier_score"] += 1
            elif pr != "good_text":
                rejected[f"classifier/{pr}"] += 1
            else:
                gpt_idx.append(orig_i)
                gpt_texts.append(txt)
                gpt_cscores.append(sc)
                gpt_cpreds.append(pr)
        counts["after_classifier"] += len(gpt_idx)

        if gpt_idx:
            n_gpt = len(gpt_idx)
            c_gpt = sum(len(t) for t in gpt_texts)
            gpt_scores, dt_gpt = scorer.score_gpt(gpt_texts)
            stage_seconds["gpt"] += dt_gpt
            stage_docs_in["gpt"] += n_gpt
            stage_chars_in["gpt"] += c_gpt

            for orig_i, txt, csc, cpr, gsc in zip(gpt_idx, gpt_texts, gpt_cscores, gpt_cpreds, gpt_scores):
                if gsc is None or not math.isfinite(gsc):
                    rejected["gpt/invalid_gpt_score"] += 1
                elif gsc > scorer.gpt_cut:
                    rejected["gpt/gpt_score"] += 1
                else:
                    counts["retained_documents"] += 1
                    counts["retained_characters"] += len(txt)
                    kept_indices.append(orig_i)
                    kept_cls_scores.append(csc)
                    kept_cls_preds.append(cpr)
                    kept_gpt_scores.append(float(gsc))
            counts["after_gpt"] = counts["retained_documents"]

        pending_idx = []
        pending_texts = []

    t_b0 = time.perf_counter()
    for i, (txt, url, lscore) in enumerate(zip(texts_col, urls_col, lang_col)):
        counts["input_documents"] += 1
        counts["input_characters"] += len(txt)
        stage_docs_in["baseline"] += 1
        stage_chars_in["baseline"] += len(txt)
        reason = baseline_check(txt, url, lscore, baseline_config, bad_domains)
        if reason is None:
            counts["after_baseline"] += 1
            pending_idx.append(i)
            pending_texts.append(txt)
            if len(pending_idx) >= buffer_docs:
                stage_seconds["baseline"] += time.perf_counter() - t_b0
                flush_gpu()
                t_b0 = time.perf_counter()
        else:
            rejected[f"baseline/{reason}"] += 1
    stage_seconds["baseline"] += time.perf_counter() - t_b0
    flush_gpu()

    if counts["input_documents"] != counts["retained_documents"] + sum(rejected.values()):
        raise ValueError(f"Count reconciliation failed on {source_shard}")

    if kept_indices:
        selected = table.take(pa.array(kept_indices, type=pa.int64())).replace_schema_metadata(None)
        out_table = (
            selected
            .append_column("source_shard", pa.array([source_shard] * len(kept_indices), type=pa.string()))
            .append_column("source_row", pa.array(kept_indices, type=pa.int64()))
            .append_column("classifier_score", pa.array(kept_cls_scores, type=pa.float64()))
            .append_column("classifier_prediction", pa.array(kept_cls_preds, type=pa.string()))
            .append_column("gpt_score", pa.array(kept_gpt_scores, type=pa.float64()))
        )
    else:
        out_table = pa.Table.from_pylist([], schema=out_schema)

    return out_table, dict(
        counts=dict(counts),
        rejected=dict(rejected),
        classifier_predictions=dict(classifier_preds),
        stage_seconds=stage_seconds,
        stage_docs_in=stage_docs_in,
        stage_chars_in=stage_chars_in,
    )


def commit_batch_with_retry(repo_id: str, operations: list, commit_message: str, *,
                            revision: str = "main", token: str | None = None, max_retries: int = 8):
    """Commit disjoint shard files to a shared HF dataset repo, retrying safely on concurrent 412/429."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            return api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                operations=operations,
                commit_message=commit_message,
            )
        except Exception as exc:
            last_error = exc
            if attempt == max_retries:
                break
            base_wait = min(60.0, 2.0 ** attempt)
            wait = base_wait + random.uniform(1.0, 5.0)
            print(f"[HF commit retry {attempt}/{max_retries}] {type(exc).__name__}: {exc} (sleep {wait:.1f}s)", flush=True)
            time.sleep(wait)
    raise last_error


def finalize_repo(args, token: str | None):
    """Aggregate runs/chunk-*/manifest.json from the HF repo and push top-level manifest.json + README.md."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi(token=token)
    repo_files = set(api.list_repo_files(args.repo_id, repo_type="dataset", revision=args.hf_revision))
    all_shards = list_upstream_shards(args.source_revision)
    expected_data = {f"data/{Path(s).name}" for s in all_shards}
    present_data = expected_data & repo_files
    missing_data = sorted(expected_data - repo_files)
    if missing_data:
        raise ValueError(f"Cannot finalize: {len(missing_data)} data shards missing (first 5: {missing_data[:5]})")

    agg_counts = Counter()
    agg_rejected = Counter()
    agg_preds = Counter()
    total_bytes = 0
    chunks_summary = {}

    for k in range(1, args.num_chunks + 1):
        rel = f"runs/chunk-{k:02d}/manifest.json"
        if rel not in repo_files:
            raise ValueError(f"Missing chunk manifest in repo: {rel}")
        local_path = Path(hf_hub_download(
            args.repo_id, rel, repo_type="dataset", revision=args.hf_revision, token=token
        ))
        cm = json.loads(local_path.read_text(encoding="utf-8"))
        if cm.get("status") != "completed":
            raise ValueError(f"Chunk {k} manifest status is {cm.get('status')!r}, expected 'completed'")
        tot = cm["totals"]
        agg_counts.update(tot["counts"])
        agg_rejected.update(tot["rejected"])
        agg_preds.update(tot["classifier_predictions"])
        total_bytes += tot["output_bytes"]
        chunks_summary[str(k)] = dict(
            shards=len(cm["assigned_shards"]),
            counts=tot["counts"],
            output_bytes=tot["output_bytes"],
            finished_at=cm.get("finished_at"),
        )

    in_docs = agg_counts["input_documents"]
    in_chars = agg_counts["input_characters"]
    ret_docs = agg_counts["retained_documents"]
    ret_chars = agg_counts["retained_characters"]

    top_manifest = dict(
        status="completed",
        finalized_at=now(),
        source=dict(
            dataset=SOURCE_DATASET,
            config=SOURCE_CONFIG,
            split="train",
            revision=args.source_revision,
            license=SOURCE_LICENSE,
            synthetic=False,
            shards=len(all_shards),
        ),
        num_chunks=args.num_chunks,
        counts=dict(agg_counts),
        retained_document_fraction=ret_docs / max(in_docs, 1),
        retained_character_fraction=ret_chars / max(in_chars, 1),
        rejected=dict(agg_rejected),
        classifier_predictions=dict(agg_preds),
        output_bytes=total_bytes,
        chunks=chunks_summary,
    )

    work = args.work_dir / "finalize"
    work.mkdir(parents=True, exist_ok=True)
    manifest_path = work / "manifest.json"
    save_json(manifest_path, top_manifest)

    readme_path = work / "README.md"
    readme_path.write_text(
        f"""---
license: {SOURCE_LICENSE}
language:
- it
configs:
- config_name: default
  data_files:
  - split: train
    path: data/*.parquet
---

# FineWeb2-HQ Italian (Filtered)

Filtered Italian subset of [`epfml/FineWeb2-HQ`](https://huggingface.co/datasets/epfml/FineWeb2-HQ) (`ita_Latn`, revision `{args.source_revision}`, license `ODC-By 1.0`, non-synthetic).

## Filter Pipeline
1. **BaselineFilter:** `language_score >= 0.98`, `500 <= chars <= 50,000`, `non_alphanumeric <= 0.30`, bad-domain blocklist.
2. **XLM-R 3-class FFN classifier:** `FacebookAI/xlm-roberta-base` prefix features (`argmax == good_text`).
3. **Paired GPT95 filter:** `H_good - H_salad <= -0.06563484210991356`.

## Totals ({len(all_shards)} shards)
- **Input:** {in_docs:,} documents · {in_chars:,} characters
- **Retained:** {ret_docs:,} documents ({100*ret_docs/max(in_docs,1):.2f}%) · {ret_chars:,} characters ({100*ret_chars/max(in_chars,1):.2f}%) · {total_bytes/1e9:.2f} GB Zstd Parquet
""",
        encoding="utf-8",
    )

    ops = [
        CommitOperationAdd(path_in_repo="manifest.json", path_or_fileobj=str(manifest_path)),
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_path)),
    ]
    commit_batch_with_retry(
        args.repo_id,
        ops,
        f"Finalize dataset manifest and README ({len(present_data)} shards, {ret_docs:,} docs)",
        revision=args.hf_revision,
        token=token,
    )
    print(json.dumps(top_manifest, indent=2), flush=True)


def run_chunk(args):
    import torch
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    all_shards = list_upstream_shards(args.source_revision)
    if args.show_plan:
        print(f"Source: {SOURCE_DATASET}@{args.source_revision} ({len(all_shards)} shards) -> {args.num_chunks} chunks:")
        for k in range(1, args.num_chunks + 1):
            sl = chunk_slice(all_shards, args.num_chunks, k)
            print(f"  Chunk {k:02d}/{args.num_chunks:02d}: {Path(sl[0]).name} .. {Path(sl[-1]).name} ({len(sl)} shards)")
        return

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if args.finalize:
        if not args.repo_id:
            raise ValueError("--finalize requires --repo-id")
        finalize_repo(args, token)
        return

    if args.chunk is None:
        raise ValueError("--chunk is required (unless --show-plan or --finalize is set)")

    baseline_config = BaselineConfig(
        args.min_language_score, args.max_non_alphanumeric_ratio, args.min_chars, args.max_chars
    )
    baseline_config.validate()
    bad_domains = load_bad_domains(args.assets_dir / "bad_domains")
    policy = load_policy_and_verify_models(args.assets_dir)

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False

    assigned_shards = chunk_slice(all_shards, args.num_chunks, args.chunk)
    if args.limit_shards is not None:
        assigned_shards = assigned_shards[:args.limit_shards]

    chunk_tag = f"chunk-{args.chunk:02d}"
    chunk_work = args.work_dir / chunk_tag
    local_data_dir = chunk_work / "data"
    local_data_dir.mkdir(parents=True, exist_ok=True)
    local_manifest_path = chunk_work / "manifest.json"
    remote_manifest_rel = f"runs/{chunk_tag}/manifest.json"

    # Discover already-completed shards (from HF repo if uploading, or local work dir if --local-only)
    already_uploaded: set[str] = set()
    completed_shards: dict[str, dict] = {}
    if not args.local_only:
        if not args.repo_id:
            raise ValueError("Provide --repo-id <org/dataset> or pass --local-only for local testing")
        api = HfApi(token=token)
        api.create_repo(args.repo_id, repo_type="dataset", private=not args.public, exist_ok=True)
        repo_files = set(api.list_repo_files(args.repo_id, repo_type="dataset", revision=args.hf_revision))
        already_uploaded = {Path(p).name for p in repo_files if p.startswith("data/") and p.endswith(".parquet")}
        if remote_manifest_rel in repo_files:
            prev_path = Path(hf_hub_download(
                args.repo_id, remote_manifest_rel, repo_type="dataset", revision=args.hf_revision, token=token
            ))
            completed_shards = json.loads(prev_path.read_text(encoding="utf-8")).get("completed_shards", {})
    elif local_manifest_path.exists():
        completed_shards = json.loads(local_manifest_path.read_text(encoding="utf-8")).get("completed_shards", {})
        already_uploaded = {
            fname for fname, info in completed_shards.items()
            if (local_data_dir / fname).is_file() and sha256(local_data_dir / fname) == info["output_sha256"]
        }

    # Drop stale manifest entries not actually present
    completed_shards = {k: v for k, v in completed_shards.items() if k in already_uploaded}
    pending_shards = [s for s in assigned_shards if Path(s).name not in already_uploaded]

    print(
        f"[{chunk_tag}/{args.num_chunks:02d}] Assigned {len(assigned_shards)} shards "
        f"({Path(assigned_shards[0]).name}..{Path(assigned_shards[-1]).name}); "
        f"already done={len(assigned_shards) - len(pending_shards)}, pending={len(pending_shards)}",
        flush=True,
    )

    chunk_manifest = dict(
        status="running",
        chunk=args.chunk,
        num_chunks=args.num_chunks,
        started_at=now(),
        repo_id=args.repo_id,
        source=dict(
            dataset=SOURCE_DATASET,
            config=SOURCE_CONFIG,
            revision=args.source_revision,
            license=SOURCE_LICENSE,
            synthetic=False,
        ),
        baseline_filters=asdict(baseline_config),
        blocked_domains=len(bad_domains),
        policy=dict(name=policy["name"], gpt_cut=policy["gpt_cut"], chunk_filter="disabled"),
        parameters=dict(
            device=args.device,
            xlmr_batch_size=args.xlmr_batch_size,
            gpt_batch_size=args.gpt_batch_size,
            buffer_docs=args.buffer_docs,
            upload_every=args.upload_every,
            deterministic=args.deterministic,
            limit_shards=args.limit_shards,
            max_docs_per_shard=args.max_docs_per_shard,
        ),
        assigned_shards=assigned_shards,
        completed_shards=completed_shards,
    )

    if not pending_shards and len(completed_shards) == len(assigned_shards):
        print(f"[{chunk_tag}] All {len(assigned_shards)} assigned shards already uploaded.", flush=True)
        return

    if pending_shards:
        scorer = FastQualityScorer(
            args.assets_dir,
            gpt_cut=policy["gpt_cut"],
            device=args.device,
            xlmr_batch_size=args.xlmr_batch_size,
            gpt_batch_size=args.gpt_batch_size,
            cache_dir=args.model_cache_dir,
            local_files_only=args.local_files_only,
        )
        print(
            f"[{chunk_tag}] Models loaded on {args.device}: "
            f"XLM-R FFN ({scorer.xlmr_load_seconds:.2f}s, batch={args.xlmr_batch_size}) + "
            f"GPT95 ({scorer.gpt_load_seconds:.2f}s, batch={args.gpt_batch_size})",
            flush=True,
        )

        staged_files: list[Path] = []
        t_chunk_start = time.perf_counter()
        docs_done_run = 0

        def flush_uploads(final: bool = False):
            nonlocal staged_files
            save_json(local_manifest_path, chunk_manifest)
            if args.local_only or (not staged_files and not final):
                return
            ops = [
                CommitOperationAdd(path_in_repo=f"data/{p.name}", path_or_fileobj=str(p))
                for p in staged_files
            ]
            ops.append(CommitOperationAdd(path_in_repo=remote_manifest_rel, path_or_fileobj=str(local_manifest_path)))
            names = [p.name for p in staged_files]
            msg = (
                f"[{chunk_tag}] Upload {len(names)} shards ({names[0]}..{names[-1]})"
                if names else f"[{chunk_tag}] Finalize chunk manifest"
            )
            t_up = time.perf_counter()
            commit_batch_with_retry(args.repo_id, ops, msg, revision=args.hf_revision, token=token)
            print(f"[{chunk_tag}] Committed {len(names)} shards + manifest to {args.repo_id} in {time.perf_counter()-t_up:.1f}s", flush=True)
            for p in staged_files:
                p.unlink(missing_ok=True)
            staged_files = []

        # Background prefetch of next shard's 12 non-embedding columns while GPU filters current shard
        with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
            next_future = prefetch_pool.submit(fetch_remote_shard, args.source_revision, pending_shards[0], NON_EMBEDDING_COLUMNS)
            for idx, shard_path in enumerate(pending_shards, 1):
                fname = Path(shard_path).name
                t_dl_wait = time.perf_counter()
                table = next_future.result()
                dl_wait = time.perf_counter() - t_dl_wait

                if idx < len(pending_shards):
                    next_future = prefetch_pool.submit(
                        fetch_remote_shard, args.source_revision, pending_shards[idx], NON_EMBEDDING_COLUMNS
                    )

                t_flt = time.perf_counter()
                out_table, stats = filter_table(
                    table,
                    shard_path,
                    baseline_config,
                    bad_domains,
                    scorer,
                    buffer_docs=args.buffer_docs,
                    max_docs=args.max_docs_per_shard,
                )
                del table

                out_file = local_data_dir / fname
                tmp_file = out_file.with_suffix(".parquet.tmp")
                pq.write_table(out_table, tmp_file, compression="zstd")
                tmp_file.replace(out_file)
                flt_secs = time.perf_counter() - t_flt

                c = stats["counts"]
                docs_done_run += c["input_documents"]
                elapsed_run = max(time.perf_counter() - t_chunk_start, 1e-6)
                completed_shards[fname] = dict(
                    source_shard=shard_path,
                    file=fname,
                    output_sha256=sha256(out_file),
                    output_bytes=out_file.stat().st_size,
                    download_wait_seconds=round(dl_wait, 2),
                    filter_seconds=round(flt_secs, 2),
                    completed_at=now(),
                    **stats,
                )
                chunk_manifest["completed_shards"] = completed_shards
                staged_files.append(out_file)

                print(
                    f"[{chunk_tag} {idx:02d}/{len(pending_shards):02d} {fname}] "
                    f"retained {c['retained_documents']:,}/{c['input_documents']:,} "
                    f"({100*c['retained_documents']/max(c['input_documents'],1):.1f}%) | "
                    f"dl_wait={dl_wait:.1f}s flt={flt_secs:.1f}s ({c['input_documents']/max(flt_secs,1e-6):.1f} docs/s) | "
                    f"avg={docs_done_run/elapsed_run:.1f} docs/s | {out_file.stat().st_size/1e6:.1f}MB",
                    flush=True,
                )

                if len(staged_files) >= args.upload_every:
                    flush_uploads(final=False)

        # Compute totals over all completed shards of this chunk
        tot_counts = Counter()
        tot_rejected = Counter()
        tot_preds = Counter()
        tot_bytes = 0
        tot_flt = 0.0
        for s in assigned_shards:
            info = completed_shards[Path(s).name]
            tot_counts.update(info["counts"])
            tot_rejected.update(info["rejected"])
            tot_preds.update(info["classifier_predictions"])
            tot_bytes += info["output_bytes"]
            tot_flt += info["filter_seconds"]

        chunk_manifest.update(
            status="completed",
            finished_at=now(),
            totals=dict(
                counts=dict(tot_counts),
                rejected=dict(tot_rejected),
                classifier_predictions=dict(tot_preds),
                output_bytes=tot_bytes,
                retained_document_fraction=tot_counts["retained_documents"] / max(tot_counts["input_documents"], 1),
                retained_character_fraction=tot_counts["retained_characters"] / max(tot_counts["input_characters"], 1),
                filter_seconds=round(tot_flt, 2),
                input_docs_per_second=round(tot_counts["input_documents"] / max(tot_flt, 1e-9), 2),
            ),
        )
        flush_uploads(final=True)
        print(f"=== {chunk_tag.upper()} COMPLETED ===", flush=True)
        print(json.dumps(chunk_manifest["totals"], indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", help="Destination HF dataset repo, e.g. org/fineweb2-hq-ita-filtered")
    parser.add_argument("--hf-revision", default="main", help="Destination HF branch")
    parser.add_argument("--public", action="store_true", help="Create destination repo as public (default: private)")
    parser.add_argument("--local-only", action="store_true", help="Skip HF uploads (for local testing)")
    parser.add_argument("--source-revision", default=SOURCE_REVISION)
    parser.add_argument("--num-chunks", type=int, default=6, help="Number of disjoint parallel chunks across all 278 shards")
    parser.add_argument("--chunk", type=int, help="1-indexed chunk to run (1..num-chunks)")
    parser.add_argument("--show-plan", action="store_true", help="Print the shard split for all chunks and exit")
    parser.add_argument("--finalize", action="store_true", help="Aggregate all completed chunk manifests and write top-level manifest.json + README.md")
    parser.add_argument("--assets-dir", type=Path, default=ASSETS)
    parser.add_argument("--model-cache-dir", type=Path, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/fw2hq-colab-work"))
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--xlmr-batch-size", type=int, default=64)
    parser.add_argument("--gpt-batch-size", type=int, default=128)
    parser.add_argument("--buffer-docs", type=int, default=1024, help="Baseline-passing docs buffered for length-sorted GPU scoring")
    parser.add_argument("--upload-every", type=int, default=10, help="Commit completed shards to HF every N shards")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--deterministic", action="store_true", help="Enable strict PyTorch deterministic algorithms")
    parser.add_argument("--min-language-score", type=float, default=0.98)
    parser.add_argument("--max-non-alphanumeric-ratio", type=float, default=0.30)
    parser.add_argument("--min-chars", type=int, default=500)
    parser.add_argument("--max-chars", type=int, default=50_000)
    parser.add_argument("--limit-shards", type=int, help="Cap shards in chunk for smoke testing")
    parser.add_argument("--max-docs-per-shard", type=int, help="Cap docs per shard for smoke testing")
    args = parser.parse_args(argv)
    if args.num_chunks < 1 or args.xlmr_batch_size < 1 or args.gpt_batch_size < 1 or args.upload_every < 1:
        parser.error("num-chunks, batch sizes, and upload-every must be positive")
    run_chunk(args)


if __name__ == "__main__":
    main()
