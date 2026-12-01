"""Stream Italian FineWeb2 through baseline, shared HQ/FFN, GPT and chunk filters.

uv run --group embeddings --group gpt python -m pipelines.filter_fineweb2 \
    --output artifacts/fineweb2/hq-clean-v1 --device cuda

The default HQ minimum is 0.05. All source shards are eligible; no local 100k
pool is required. Use --max-input-docs for a smoke run or --target-docs to stop
after retaining a subset. Progress is flushed to stdout and progress.json.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import islice
import json
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import time

from datatrove.data import Document
from datatrove.pipeline.readers import ParquetReader
import pyarrow as pa
import pyarrow.parquet as pq

from pipelines.fineweb2 import (
    ROOT, BaselineFilter, FilterConfig, git_output, load_bad_domains,
    parquet_writer, positive_int, resolve_source, sha256, write_json,
)
from pipelines.filter_fw2_100k import FLYWHEEL, load_policy, verify_recorded_file
from pipelines.score_filters import HQPlusScoreFilter, GPTScoreFilter, ChunkScoreFilter


ASSETS = ROOT / "models/quality_filter"
REVISION = "af9c13333eb981300149d5ca60a8e9d659b276b9"
SCORE_FIELDS = [
    ("source_shard", pa.string()), ("source_row", pa.int64()),
    ("hq_plus_score", pa.float64()), ("hq_plus_logit", pa.float64()),
    ("hq_input_tokens", pa.int64()), ("hq_scored_tokens", pa.int64()), ("hq_truncated", pa.bool_()),
    ("classifier_score", pa.float64()), ("classifier_prediction", pa.string()),
    ("gpt_score", pa.float64()), ("chunk_distance", pa.float64()),
    ("chunk_count", pa.int64()), ("chunk_score_status", pa.string()), ("filter_reason", pa.string()),
]


class SourceReader(ParquetReader):
    """Read bounded batches and preserve the original ID, text and source row."""

    def read_file(self, filepath):
        with self.data_folder.open(filepath, "rb") as handle, pq.ParquetFile(handle) as source:
            row_index = 0
            for batch in source.iter_batches(batch_size=self.batch_size):
                for row in batch.to_pylist():
                    if not isinstance(row.get("id"), str) or not row["id"] or not isinstance(row.get("text"), str):
                        raise ValueError(f"Invalid source ID/text: {filepath} row {row_index}")
                    yield Document(id=row["id"], text=row["text"], metadata={
                        **{k: v for k, v in row.items() if k not in ("id", "text")},
                        "source_shard": filepath, "source_row": row_index,
                    })
                    row_index += 1


def output_schema(source_schema):
    fields = list(source_schema.remove_metadata()) + [pa.field(name, dtype) for name, dtype in SCORE_FIELDS]
    if len({f.name for f in fields}) != len(fields):
        raise ValueError("Source columns conflict with output score/provenance columns")
    return pa.schema(fields)


class Progress:
    """Time-based heartbeat, including during model loading and slow source reads."""

    def __init__(self, output, seconds):
        self.path = Path(output) / "progress.json"
        self.seconds = seconds
        self.started = time.monotonic()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.counts = Counter()
        self.rejected = Counter()
        self.phase = "initializing"
        self.status = "running"
        self.location = None

    def update(self, *, phase=None, rejected=None, location=None, **counts):
        with self.lock:
            if phase is not None:
                self.phase = phase
            if location is not None:
                self.location = location
            self.counts.update(counts)
            if rejected:
                self.rejected.update(rejected)

    def snapshot(self):
        with self.lock:
            elapsed = time.monotonic() - self.started
            return dict(status=self.status, phase=self.phase, updated_at=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=round(elapsed, 2), counts=dict(self.counts), rejected=dict(self.rejected),
                input_docs_per_second=round(self.counts["input_documents"] / max(elapsed, .001), 2),
                latest_source=self.location)

    def emit(self):
        state = self.snapshot()
        temporary = self.path.with_suffix(".json.tmp")
        write_json(temporary, state)
        temporary.replace(self.path)
        c = state["counts"]
        print(f"[{state['updated_at']}] {state['status']} phase={state['phase']} "
              f"read={c.get('input_documents', 0):,} baseline={c.get('after_baseline', 0):,} "
              f"hq={c.get('after_hq', 0):,} classifier={c.get('after_classifier', 0):,} "
              f"gpt={c.get('after_gpt', 0):,} chunk={c.get('after_chunk', 0):,} "
              f"retained={c.get('retained_documents', 0):,} chars={c.get('retained_characters', 0):,} "
              f"rejected={sum(state['rejected'].values()):,} reasons={json.dumps(state['rejected'], sort_keys=True)} "
              f"input_docs/s={state['input_docs_per_second']:.2f} elapsed={state['elapsed_seconds']:.0f}s",
              flush=True)

    def _heartbeat(self):
        while not self.stop.wait(self.seconds):
            self.emit()

    def __enter__(self):
        self.emit()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, error_type, error, traceback):
        self.stop.set()
        self.thread.join()
        self.status = "failed" if error_type else "completed"
        if error_type:
            self.phase = f"{self.phase}: {error_type.__name__}: {error}"
        self.emit()


def make_filters(args, policy, baseline_config, bad_domains):
    shared = dict(device=args.device, batch_size=args.batch_size,
                  inference_batch_size=args.inference_batch_size,
                  cache_dir=args.model_cache_dir, local_files_only=args.local_files_only)
    return [
        ("baseline", BaselineFilter(baseline_config, bad_domains)),
        ("hq_classifier", HQPlusScoreFilter(min_score=args.hq_min_score,
            classifier_checkpoint=args.classifier_checkpoint, **shared)),
        ("gpt", GPTScoreFilter(args.gpt_model_dir, max_score=policy["gpt_cut"],
            device=args.device, batch_size=args.batch_size, inference_batch_size=args.inference_batch_size)),
        ("chunk", ChunkScoreFilter(max_score=policy["chunk_cut"], **shared)),
    ]


def filter_documents(data, filters, writer, progress, *, batch_size, target_docs=None, rejected_writer=None):
    """Run bounded batches; rejected documents stop at their first failed gate."""
    data = iter(data)
    retained = 0
    try:
        while target_docs is None or retained < target_docs:
            progress.update(phase="reading_source")
            size = batch_size if target_docs is None else min(batch_size, target_docs - retained)
            batch = list(islice(data, size))
            if not batch:
                return "input_exhausted"
            progress.update(input_documents=len(batch), input_characters=sum(len(d.text) for d in batch),
                location=dict(shard=batch[-1].metadata["source_shard"], row=batch[-1].metadata["source_row"]))
            for name, stage in filters:
                if not batch:
                    break
                progress.update(phase=name)
                decisions = stage.filter_batch(batch)
                if len(decisions) != len(batch):
                    raise ValueError(f"{name} returned an incorrect number of decisions")
                kept, rejected, hq_passed = [], Counter(), 0
                for doc, decision in zip(batch, decisions):
                    keep, reason = decision if isinstance(decision, tuple) else (decision, None)
                    if name == "hq_classifier" and (keep or reason in ("classifier_score", "invalid_classifier_score")):
                        hq_passed += 1
                    if keep:
                        kept.append(doc)
                    else:
                        reason = reason or name
                        rejected[f"{name}/{reason}"] += 1
                        if rejected_writer is not None:
                            doc.metadata["filter_reason"] = reason
                            rejected_writer.write(doc)
                counts = {"after_classifier" if name == "hq_classifier" else f"after_{name}": len(kept)}
                if name == "hq_classifier":
                    counts["after_hq"] = hq_passed
                if name == "chunk":
                    counts["chunk_abstained"] = sum(d.metadata.get("chunk_score_status") == "fewer_than_two_chunks" for d in kept)
                progress.update(rejected=rejected, **counts)
                batch = kept
            progress.update(phase="writing")
            for doc in batch:
                writer.write(doc)
                retained += 1
                progress.update(retained_documents=1, retained_characters=len(doc.text))
        return "target_docs_reached"
    finally:
        if close := getattr(data, "close", None):
            close()


def validate_models(args):
    from pipelines.hq_plus import embedding_metadata

    policy = load_policy(args.policy_manifest)
    classifier_path = args.classifier_checkpoint.with_name("manifest.json")
    classifier = json.loads(classifier_path.read_text())
    if classifier.get("status") != "completed" or classifier.get("embedding_model") != embedding_metadata():
        raise ValueError("Classifier must be a completed run with the exact HQ-Plus XLM-R feature contract")
    verify_recorded_file(args.classifier_checkpoint, classifier)
    gpt_path = args.gpt_model_dir / "manifest.json"
    gpt = json.loads(gpt_path.read_text())
    if gpt.get("status") not in ("completed", "evaluated"):
        raise ValueError("GPT model run is not complete")
    pilot = json.loads(args.policy_manifest.read_text())["input_checksums"]
    for path in (gpt_path, args.gpt_model_dir / "classifier.json"):
        if sha256(path) != pilot[f"artifacts/seo-classifier/gpt-sentencepiece-v1/{path.name}"]:
            raise ValueError(f"GPT95 calibration input changed: {path}")
    stage = GPTScoreFilter(args.gpt_model_dir, max_score=policy["gpt_cut"])
    for entry in stage.configuration()["inputs"]:
        path = Path(entry["path"])
        if path.name != "classifier.json":
            verify_recorded_file(path, gpt)
    return policy, classifier_path, gpt_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="new run directory; must not exist")
    parser.add_argument("--revision", default=REVISION, help="HF revision; resolved to an immutable commit")
    parser.add_argument("--hq-min-score", type=float, default=.05)
    parser.add_argument("--classifier-checkpoint", type=Path, default=ASSETS / "classifier/model.pt")
    parser.add_argument("--gpt-model-dir", type=Path, default=ASSETS / "gpt")
    parser.add_argument("--policy-manifest", type=Path, default=ASSETS / "policy.json")
    parser.add_argument("--bad-domains-dir", type=Path, default=ASSETS / "bad_domains")
    parser.add_argument("--model-cache-dir", type=Path, default=ROOT / "artifacts/.cache/huggingface/hub")
    parser.add_argument("--local-files-only", action="store_true", help="require cached HF models; otherwise download pinned revisions as needed")
    parser.add_argument("--min-language-score", type=float, default=.98)
    parser.add_argument("--max-non-alphanumeric-ratio", type=float, default=.30)
    parser.add_argument("--min-chars", type=positive_int, default=500)
    parser.add_argument("--max-chars", type=positive_int, default=50_000)
    parser.add_argument("--max-input-docs", type=positive_int, help="optional source-document cap for smoke runs")
    parser.add_argument("--target-docs", type=positive_int, help="stop after retaining this many documents")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--inference-batch-size", type=positive_int, default=8)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--progress-seconds", type=float, default=15.)
    parser.add_argument("--save-rejected", action="store_true", help="also store rejected source text and available scores")
    args = parser.parse_args(argv)
    if not math.isfinite(args.hq_min_score) or not 0 <= args.hq_min_score <= 1:
        parser.error("hq-min-score must be finite and between 0 and 1")
    if not math.isfinite(args.progress_seconds) or args.progress_seconds <= 0:
        parser.error("progress-seconds must be finite and positive")
    if args.inference_batch_size > 8:
        parser.error("inference-batch-size must be <=8 to bound model memory")
    if args.output.exists():
        parser.error("output already exists; choose a new run directory")
    return args


def main(argv=None):
    args = parse_args(argv)
    baseline_config = FilterConfig(args.min_language_score, args.max_non_alphanumeric_ratio, args.min_chars, args.max_chars)
    baseline_config.validate()
    bad_domains, domain_files = load_bad_domains(args.bad_domains_dir)
    policy, classifier_path, gpt_path = validate_models(args)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.mkdir()
    files = [Path(__file__), ROOT / "pipelines/fineweb2.py", ROOT / "pipelines/filter_fw2_100k.py",
        ROOT / "pipelines/score_filters.py", ROOT / "pipelines/hq_plus.py", ROOT / "experiments/seo/train_classifier.py",
        ROOT / "experiments/seo/train_gpt.py", ROOT / "experiments/seo/train_gru.py", ROOT / "pyproject.toml", ROOT / "uv.lock"]
    for path in files:
        shutil.copyfile(path, inputs / path.name)
    for path, name in [(classifier_path, "classifier_manifest.json"), (gpt_path, "gpt_manifest.json"), (args.policy_manifest, "policy_manifest.json")]:
        shutil.copyfile(path, inputs / name)
    for path in domain_files:
        destination = inputs / "bad_domains" / path.name
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, destination)
    manifest = dict(status="running", started_at=datetime.now(timezone.utc).isoformat(), command=sys.argv,
        parameters={k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()},
        baseline_filters=asdict(baseline_config), policy=policy, hq_min_score=args.hq_min_score,
        seed=42, tasks=1, workers=1, blocked_domains=len(bad_domains), flywheel=FLYWHEEL,
        source_order="All Italian train shards, sorted; original row order; optional limits select a prefix",
        shared_encoder_scope="One XLM-R pass for HQ-Plus and FFN; Gemma chunk coherence remains separate",
        score_coverage="Sequential vetoes; downstream scores are null on earlier rejections",
        provenance=dict(dataset="HuggingFaceFW/fineweb-2", config="ita_Latn", split="train",
            license="ODC-By 1.0 / Common Crawl terms", synthetic=False,
            encoder_license="MIT", hq_head_license="Apache-2.0", chunk_encoder_license="Apache-2.0"),
        git_commit=git_output("rev-parse", "HEAD"),
        packages={name: version(name) for name in ["datatrove", "torch", "transformers", "sentencepiece", "pyarrow", "huggingface-hub"]})
    write_json(output / "manifest.json", manifest)
    try:
        with Progress(output, args.progress_seconds) as progress:
            progress.update(phase="resolving_source")
            source = resolve_source(args.revision)
            manifest["source"] = source
            (inputs / "files.txt").write_text("\n".join(source["files"]) + "\n", encoding="utf-8")
            reader = SourceReader(source["folder"], paths_file=str(inputs / "files.txt"),
                limit=args.max_input_docs or -1, batch_size=64)
            progress.update(phase="reading_source_schema")
            with reader.data_folder.open(source["files"][0], "rb") as handle:
                schema = output_schema(pq.read_schema(handle))
            filters = make_filters(args, policy, baseline_config, bad_domains)
            manifest["filters"] = [dict(stage="baseline", **asdict(baseline_config))] + [stage.configuration() for _, stage in filters[1:]]
            manifest["input_checksums"] = {str(p.relative_to(output)): sha256(p) for p in sorted(inputs.rglob("*")) if p.is_file()}
            write_json(output / "manifest.json", manifest)
            print(f"Source: {source['dataset']} {source['config']}/train @{source['revision']} "
                  f"({len(source['files'])} shards). HQ minimum={args.hq_min_score}; "
                  f"GPT maximum={policy['gpt_cut']}; chunk maximum={policy['chunk_cut']}.", flush=True)
            with ExitStack() as stack:
                writer = stack.enter_context(parquet_writer(output / "data", schema))
                rejected_writer = stack.enter_context(parquet_writer(output / "rejected", schema)) if args.save_rejected else None
                reason = filter_documents(reader.run(None), filters, writer, progress, batch_size=args.batch_size,
                    target_docs=args.target_docs, rejected_writer=rejected_writer)
            state = progress.snapshot()
            counts = state["counts"]
            if counts.get("input_documents", 0) != counts.get("retained_documents", 0) + sum(state["rejected"].values()):
                raise ValueError("Input/retained/rejected counts do not reconcile")
            if reason == "input_exhausted" and args.max_input_docs and counts.get("input_documents", 0) >= args.max_input_docs:
                reason = "input_limit_reached"
            summary = dict(stop_reason=reason, counts=counts, rejected=state["rejected"],
                target_docs=args.target_docs, target_reached=reason == "target_docs_reached")
            write_json(output / "summary.json", summary)
            progress.update(phase="checksumming_outputs")
            manifest["outputs"] = [{"path": str(p.relative_to(output)), "sha256": sha256(p), "bytes": p.stat().st_size}
                for folder in (output / "data", output / "rejected") for p in sorted(folder.glob("*.parquet"))]
            manifest.update(status="completed", result=summary)
            progress.update(phase=reason)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "manifest.json", manifest)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
