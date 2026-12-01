"""Filter the frozen local FineWeb2 100k pool with the Flywheel GPT95/chunk.10 policy.

Run as a module from the repository root: uv run python -m pipelines.filter_fw2_100k.
Only a new output directory is written; source data, labels and models are preserved.
"""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil

from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.writers import ParquetWriter
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pipelines.fineweb2 import positive_int, sha256, write_json
from pipelines.score_filters import ClassifierScoreFilter, HQPlusScoreFilter, GPTScoreFilter, ChunkScoreFilter


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
POLICY = "cascade_95_0.10"
GPT95 = -0.06563484210991356
FLYWHEEL = {
    "repository_id": "5c761ab0-2b89-4c24-aee0-1209d88aa0c1",
    "head": "sha256:bdcb18670e001eddd5447bab0c81e2844362c9c97a229893c79eaba522391083",
    "policy_node": "4e1d6083-0310-4464-957a-51d1e6eedafb",
    "short_document_policy_node": "da20c050-9bdf-47a5-afd8-79a845227365",
}


def load_policy(path):
    manifest = json.loads(Path(path).read_text())
    matches = [p for p in manifest["policies"] if p["name"] == POLICY]
    if (manifest["status"] != "completed" or len(matches) != 1 or
            matches[0]["gpt_cut"] != GPT95 or matches[0]["chunk_cut"] != .10 or
            manifest.get("missing_chunk_policy") != "abstain; use remaining FFN/GPT checks"):
        raise ValueError("Policy must match Flywheel GPT95 + chunk <=0.10 with short-score abstention")
    return matches[0]


def pool_adapter(self, row, path, index):
    return dict(id=row["original_id"], text=row["text"], metadata={
        **{k: v for k, v in row.items() if k != "text"},
        "pool_source_file": path, "pool_source_row": index,
    })


class PoolReader(ParquetReader):
    """Read the complete frozen pool, excluding the large unused vector column."""

    def read_file(self, filepath):
        with self.data_folder.open(filepath, "rb") as stream, pq.ParquetFile(stream) as reader:
            columns = [name for name in reader.schema_arrow.names if name != "embedding"]
            index = 0
            for batch in reader.iter_batches(batch_size=self.batch_size, columns=columns):
                for row in batch.to_pylist():
                    if not row["text"] or not row["text"].strip():
                        raise ValueError(f"Empty source document at row {index}")
                    yield self.get_document_from_dict(row, filepath, index)
                    index += 1


def output_schema(input_path, *, hq_plus=False):
    schema = pq.read_schema(input_path).remove_metadata()
    fields = [field for field in schema if field.name != "embedding"]
    fields += [pa.field(name, dtype) for name, dtype in [
        ("id", pa.string()), ("pool_source_file", pa.string()), ("pool_source_row", pa.int64()),
        ("classifier_score", pa.float64()), ("classifier_prediction", pa.string()),
        ("gpt_score", pa.float64()), ("chunk_distance", pa.float64()),
        ("chunk_count", pa.int64()), ("chunk_score_status", pa.string()), ("filter_reason", pa.string()),
    ]]
    if hq_plus:
        fields += [pa.field(name,dtype) for name,dtype in [
            ("hq_plus_score",pa.float64()),("hq_plus_logit",pa.float64()),
            ("hq_input_tokens",pa.int64()),("hq_scored_tokens",pa.int64()),("hq_truncated",pa.bool_())]]
    if len({field.name for field in fields}) != len(fields):
        raise ValueError("Input columns conflict with pipeline score/provenance columns")
    return pa.schema(fields)


def make_filters(args, policy, writer):
    shared = dict(device=args.device, batch_size=args.batch_size, inference_batch_size=args.inference_batch_size)
    hq_options = shared | dict(inference_batch_size=min(args.inference_batch_size,8))
    if args.hq_shared_classifier is not None:
        filters = [HQPlusScoreFilter(min_score=args.hq_min_score,
            classifier_checkpoint=args.hq_shared_classifier, local_files_only=True,
            exclusion_writer=writer("rejected/hq_plus"), **hq_options)]
    else:
        filters = [ClassifierScoreFilter(args.classifier_checkpoint, min_score=None, local_files_only=True,
            exclusion_writer=writer("rejected/classifier"), **shared)]
        if args.hq_min_score is not None:
            filters.append(HQPlusScoreFilter(min_score=args.hq_min_score, local_files_only=True,
                exclusion_writer=writer("rejected/hq_plus"), **hq_options))
    return filters + [
        GPTScoreFilter(args.gpt_model_dir, max_score=policy["gpt_cut"],
            exclusion_writer=writer("rejected/gpt"), **shared),
        ChunkScoreFilter(max_score=policy["chunk_cut"], local_files_only=True,
            exclusion_writer=writer("rejected/chunk"), **shared)]


def verify_recorded_file(path, manifest):
    checksum = sha256(path)
    if checksum != manifest["outputs"][path.name]:
        raise ValueError(f"Recorded checksum changed: {path}")
    return checksum


def partition_metrics(folder):
    files = sorted(folder.glob("*.parquet"))
    documents = characters = abstained = 0
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(columns=["text", "chunk_score_status"]):
            documents += len(batch)
            characters += pc.sum(pc.utf8_length(batch.column("text"))).as_py() or 0
            abstained += pc.sum(pc.equal(batch.column("chunk_score_status"), "fewer_than_two_chunks")).as_py() or 0
    return dict(documents=documents, characters=characters, chunk_abstained=abstained)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARTIFACTS / "seo-embeddings/gemma2-100k/embeddings.parquet")
    parser.add_argument("--classifier-checkpoint", type=Path, default=ARTIFACTS / "seo-classifier/ffn-gemma2-v2/model.pt")
    parser.add_argument("--hq-min-score", type=float, help="Additional HQ-Plus sigmoid-score minimum (0 to 1); disabled unless provided")
    parser.add_argument("--hq-shared-classifier", type=Path,
                        help="Compatible XLM-R three-class checkpoint; share its encoder with HQ-Plus instead of using Gemma FFN")
    parser.add_argument("--gpt-model-dir", type=Path, default=ARTIFACTS / "seo-classifier/gpt-sentencepiece-v1")
    parser.add_argument("--policy-manifest", type=Path, default=ARTIFACTS / "seo-filtering/score-cascade-pilot-v2/manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument("--limit", type=positive_int, help="small prefix smoke run; omitted processes all 100k")
    parser.add_argument("--expected-docs", type=positive_int, default=100_000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--inference-batch-size", type=positive_int, default=32)
    parser.add_argument("--threads", type=positive_int, default=4)
    args = parser.parse_args(argv)
    if args.hq_min_score is not None and (not math.isfinite(args.hq_min_score) or not 0 <= args.hq_min_score <= 1):
        parser.error("hq-min-score must be finite and between zero and one")
    if args.hq_shared_classifier is not None and args.hq_min_score is None:
        parser.error("hq-shared-classifier requires hq-min-score")
    output = args.output.resolve()
    if output.exists():
        parser.error(f"{output} already exists; choose a new run directory")
    policy = load_policy(args.policy_manifest)
    source_manifest_path = args.input.with_name("manifest.json")
    chosen_classifier = args.hq_shared_classifier or args.classifier_checkpoint
    classifier_manifest_path = chosen_classifier.with_name("manifest.json")
    source = json.loads(source_manifest_path.read_text())
    classifier = json.loads(classifier_manifest_path.read_text())
    gpt_manifest_path = args.gpt_model_dir / "manifest.json"
    gpt_manifest = json.loads(gpt_manifest_path.read_text())
    if (source["status"] != "completed" or classifier["status"] != "completed" or
            gpt_manifest["status"] not in ("completed", "evaluated")):
        raise ValueError("Source and model runs must be completed")
    if args.hq_shared_classifier is None:
        if source["model"] != json.loads((args.classifier_checkpoint.parent / "inputs/embedding_manifest.json").read_text())["model"]:
            raise ValueError("Pool and classifier encoder provenance differ")
    else:
        from pipelines.hq_plus import embedding_metadata
        if classifier["embedding_model"] != embedding_metadata():
            raise ValueError("Shared classifier must match the exact HQ-Plus feature contract")
    count = pq.read_metadata(args.input).num_rows
    if count != args.expected_docs:
        raise ValueError(f"Expected {args.expected_docs} frozen documents; found {count}")
    identities = pq.read_table(args.input, columns=["original_id", "sample_id"])
    for name in identities.column_names:
        values = identities[name].to_pylist()
        if any(not value for value in values) or len(set(values)) != count:
            raise ValueError(f"Source {name} values must be present and unique")
    source_hash = verify_recorded_file(args.input, source)
    verify_recorded_file(chosen_classifier, classifier)
    # Compare against the frozen pilot, so newer GPT weights cannot inherit GPT95.
    pilot_inputs = json.loads(args.policy_manifest.read_text())["input_checksums"]
    def verify_pilot(path):
        key = f"artifacts/seo-classifier/gpt-sentencepiece-v1/{path.name}"
        if sha256(path) != pilot_inputs[key]:
            raise ValueError(f"GPT95 calibration input changed: {path}")
    verify_pilot(args.gpt_model_dir / "classifier.json")
    verify_pilot(gpt_manifest_path)

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    schema = output_schema(args.input, hq_plus=args.hq_min_score is not None)
    def writer(folder):
        return ParquetWriter(str(output / folder), compression="zstd", expand_metadata=True, schema=schema)
    filters = make_filters(args,policy,writer)
    configurations = [stage.configuration() for stage in filters]
    gpt_configuration = next(stage.configuration() for stage in filters if isinstance(stage,GPTScoreFilter))
    for entry in gpt_configuration["inputs"]:
        path = Path(entry["path"])
        # Verify tokenizer and selected .pt files against the GPT run manifest.
        if path.name != "classifier.json":
            verify_recorded_file(path, gpt_manifest)
    output.mkdir(parents=True)
    inputs = output / "inputs"
    inputs.mkdir()
    snapshots = [Path(__file__), ROOT / "pipelines/score_filters.py", ROOT / "pipelines/hq_plus.py", ROOT / "pipelines/fineweb2.py",
                 ROOT / "experiments/seo/train_classifier.py", ROOT / "experiments/seo/embed_cluster.py",
                 ROOT / "experiments/seo/train_gpt.py", ROOT / "experiments/seo/train_gru.py",
                 ROOT / "pyproject.toml", ROOT / "uv.lock"]
    for path in snapshots:
        shutil.copyfile(path, inputs / path.name)
    for path, name in [(source_manifest_path, "source_manifest.json"),
                       (classifier_manifest_path, "classifier_manifest.json"),
                       (gpt_manifest_path, "gpt_manifest.json"), (args.policy_manifest, "policy_manifest.json")]:
        shutil.copyfile(path, inputs / name)
    manifest = dict(status="running", started_at=datetime.now(timezone.utc).isoformat(),
        source=dict(path=str(args.input.resolve()), sha256=source_hash, documents=count),
        policy=policy, flywheel=FLYWHEEL, filters=configurations, limit=args.limit,
        seed=42, threads=args.threads, tasks=1, workers=1,
        hq_plus_min_score=args.hq_min_score, shared_document_encoder=args.hq_shared_classifier is not None,
        shared_encoder_scope="HQ-Plus and optional three-class head only; Gemma chunk coherence remains separate",
        scope="prefix smoke run" if args.limit else "full frozen 100k pool",
        provenance=dict(dataset="HuggingFaceFW/fineweb-2", config="ita_Latn",
            revision="af9c13333eb981300149d5ca60a8e9d659b276b9", license="ODC-By1.0/Common Crawl terms",
            encoder_license="Apache-2.0", synthetic=False),
        input_checksums={p.name: sha256(p) for p in inputs.iterdir()},
        packages={name: version(name) for name in ["datatrove", "torch", "transformers", "sentencepiece", "pyarrow"]},
        score_coverage="Sequential vetoes: rejected rows are not scored by downstream stages")
    write_json(output / "manifest.json", manifest)
    try:
        LocalPipelineExecutor(pipeline=[
            PoolReader(str(args.input.parent), glob_pattern=args.input.name, adapter=pool_adapter, limit=args.limit or -1),
            *filters, writer("retained"),
        ], tasks=1, workers=1, logging_dir=str(output / "logs")).run()
        partition_names = ["retained", "rejected/classifier", "rejected/gpt", "rejected/chunk"]
        if args.hq_min_score is not None:
            partition_names.append("rejected/hq_plus")
        partitions = {name: partition_metrics(output / name) for name in partition_names}
        expected = min(count, args.limit) if args.limit else count
        if sum(p["documents"] for p in partitions.values()) != expected:
            raise ValueError("Retained/rejected counts do not partition the input")
        summary = dict(input_documents=expected, partitions=partitions)
        write_json(output / "summary.json", summary)
        manifest.update(status="completed", result=summary,
            output_checksums={str(p.relative_to(output)): sha256(p) for p in output.rglob("*.parquet")})
        print(json.dumps(summary, indent=2))
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
