"""Build a filtered, character-budgeted baseline from Italian FineWeb2."""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import random
import shutil
import subprocess
from urllib.parse import urlsplit

from datatrove.data import Document
from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.base import PipelineStep
from datatrove.pipeline.filters.base_filter import BaseFilter
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.writers import ParquetWriter
from huggingface_hub import HfApi, RepoFile
import pyarrow.parquet as pq
import pyarrow as pa


ROOT = Path(__file__).resolve().parents[1]
DATASET = "HuggingFaceFW/fineweb-2"
CONFIG = "ita_Latn"


@dataclass(frozen=True)
class FilterConfig:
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


def hostname(value: str) -> str:
    """Normalize a URL or bare hostname without DNS or a public suffix lookup."""
    try:
        host = urlsplit(value if "://" in value else f"//{value}").hostname
        return host.rstrip(".").encode("idna").decode("ascii").lower() if host else ""
    except (ValueError, UnicodeError):
        return ""


def load_bad_domains(folder: Path) -> tuple[set[str], list[Path]]:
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
    return domains, files


class BaselineFilter(BaseFilter):
    name = "FineWeb2 baseline"

    def __init__(self, config: FilterConfig, bad_domains: set[str]):
        super().__init__()
        config.validate()
        self.config = config
        self.bad_domains = bad_domains

    def filter(self, doc: Document) -> bool | tuple[bool, str]:
        score = doc.metadata.get("language_score")
        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            return False, "invalid_language_score"
        if score < self.config.min_language_score:
            return False, "language_score"
        length = len(doc.text)
        if length < self.config.min_chars:
            return False, "too_short"
        if length > self.config.max_chars:
            return False, "too_long"
        host = hostname(doc.metadata.get("url") or "")
        if not host:
            return False, "invalid_url"
        # Check label boundaries, including subdomains, without matching lookalikes.
        labels = host.split(".")
        if any(".".join(labels[i:]) in self.bad_domains for i in range(len(labels))):
            return False, "bad_domain"
        ratio = sum(not char.isalnum() for char in doc.text) / length
        if ratio > self.config.max_non_alphanumeric_ratio:
            return False, "non_alphanumeric"
        return True


class CharacterTarget(PipelineStep):
    name = "Accepted character target"
    type = "LIMIT"

    def __init__(self, target_chars: int, summary_path: Path):
        super().__init__()
        if target_chars <= 0:
            raise ValueError("target_chars must be positive")
        self.target_chars = target_chars
        self.summary_path = summary_path

    def run(self, data, rank=0, world_size=1):
        if world_size != 1:
            raise ValueError("a global character target requires exactly one task")
        characters = documents = 0
        # Explicitly close the upstream generators when stopping partway through a file.
        docs = iter(data)
        try:
            for doc in docs:
                characters += len(doc.text)
                documents += 1
                self.stat_update("characters", value=len(doc.text))
                yield doc
                if characters >= self.target_chars:
                    break
        finally:
            if close := getattr(docs, "close", None):
                close()
        write_json(self.summary_path, {
            "documents": documents,
            "characters": characters,
            "target_chars": self.target_chars,
            "target_reached": characters >= self.target_chars,
        })


class InterleavedParquetReader(ParquetReader):
    """Interleave file batches after seeded row-group shuffling; retain source rows."""

    def __init__(self, *args, sampling_seed: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.sampling_seed = sampling_seed

    def read_file(self, filepath):
        with self.data_folder.open(filepath, "rb") as handle, pq.ParquetFile(handle) as reader:
            offsets = [0]
            for group in range(reader.num_row_groups):
                offsets.append(offsets[-1] + reader.metadata.row_group(group).num_rows)
            order = list(range(reader.num_row_groups))
            random.Random(f"{self.sampling_seed}:{filepath}").shuffle(order)
            for group in order:
                row = offsets[group]
                for batch in reader.iter_batches(batch_size=self.batch_size, row_groups=[group]):
                    for record in batch.to_pylist():
                        doc = self.get_document_from_dict(record, filepath, row)
                        if doc is not None:
                            doc.metadata.update(source_shard=filepath, source_row=row)
                            yield doc
                        row += 1

    def read_files_shard(self, shard):
        readers = [iter(self.read_file(path)) for path in shard]
        active = list(readers)
        emitted = skipped = 0
        self.stat_update("input_files", value=len(shard))
        try:
            while active:
                remaining = []
                for reader in active:
                    for _ in range(self.batch_size):
                        if self.limit != -1 and emitted >= self.limit:
                            return
                        try:
                            doc = next(reader)
                        except StopIteration:
                            break
                        if skipped < self.skip:
                            skipped += 1
                            continue
                        emitted += 1
                        yield doc
                    else:
                        remaining.append(reader)
                active = remaining
        finally:
            for reader in readers:
                reader.close()


def select_source_files(source, seed=None, count=None, excluded_prefixes=()):
    available = source["files"]
    eligible = [path for path in available if not any(path.startswith(prefix) for prefix in excluded_prefixes)]
    if not eligible:
        raise ValueError("source selection excludes every file")
    if count is not None and (seed is None or count > len(eligible)):
        raise ValueError("sample-shards requires a sampling seed and enough eligible files")
    selected = random.Random(seed).sample(eligible, count) if count is not None else eligible
    return source | {"files": selected, "file_selection": {
        "available_files": len(available), "eligible_files": len(eligible),
        "excluded_prefixes": list(excluded_prefixes), "sample_shards": count,
        "seed": seed,
    }}


def resolve_source(revision: str) -> dict:
    api = HfApi()
    sha = api.dataset_info(DATASET, revision=revision).sha
    prefix = f"data/{CONFIG}/train"
    files = sorted(
        entry.path.removeprefix(f"{prefix}/")
        for entry in api.list_repo_tree(
            DATASET, repo_type="dataset", revision=sha,
            path_in_repo=prefix, recursive=True,
        )
        if isinstance(entry, RepoFile) and entry.path.endswith(".parquet")
    )
    if not files:
        raise ValueError(f"no Parquet files found at {DATASET}@{sha}/{prefix}")
    return {
        "dataset": DATASET, "config": CONFIG, "split": "train",
        "requested_revision": revision, "revision": sha,
        "folder": f"hf://datasets/{DATASET}@{sha}/{prefix}", "files": files,
    }


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def parquet_writer(output: Path, schema):
    return ParquetWriter(
        str(output), compression="zstd", expand_metadata=True, schema=schema,
        max_file_size=256 * 1024 * 1024,
    )


def git_output(*args) -> str | None:
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-chars", type=positive_int, default=1_000_000_000)
    parser.add_argument("--output", type=Path, required=True, help="new run directory; must not exist")
    parser.add_argument("--revision", default="main", help="HF revision; resolved to an immutable commit")
    parser.add_argument("--bad-domains-dir", type=Path, default=ROOT / "artifacts/bad_domains")
    parser.add_argument("--min-language-score", type=float, default=0.98)
    parser.add_argument("--max-non-alphanumeric-ratio", type=float, default=0.30)
    parser.add_argument("--min-chars", type=positive_int, default=500)
    parser.add_argument("--max-chars", type=positive_int, default=50_000)
    parser.add_argument("--max-input-docs", type=positive_int, help="optional input cap for smoke runs")
    parser.add_argument("--sampling-seed", type=int, help="interleave source batches and shuffle row groups with this seed")
    parser.add_argument("--sample-shards", type=positive_int, help="sample this many eligible source files without replacement")
    parser.add_argument("--exclude-shard-prefix", action="append", default=[], help="exclude source file names starting with this prefix; repeatable")
    args = parser.parse_args(argv)
    config = FilterConfig(
        args.min_language_score, args.max_non_alphanumeric_ratio,
        args.min_chars, args.max_chars,
    )
    try:
        config.validate()
        bad_domains, domain_files = load_bad_domains(args.bad_domains_dir)
    except ValueError as error:
        parser.error(str(error))
    output = args.output.resolve()
    if output.exists():
        parser.error(f"{output} already exists; choose a new run directory")
    try:
        source = select_source_files(resolve_source(args.revision), args.sampling_seed,
                                     args.sample_shards, args.exclude_shard_prefix)
    except ValueError as error:
        parser.error(str(error))
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.mkdir()
    (inputs / "files.txt").write_text("\n".join(source["files"]) + "\n", encoding="utf-8")
    (inputs / "bad_domains.txt").write_text("\n".join(sorted(bad_domains)) + "\n", encoding="utf-8")
    (inputs / "bad_domains").mkdir()
    for path in domain_files:
        shutil.copyfile(path, inputs / "bad_domains" / path.name)
    for path in (Path(__file__), ROOT / "pyproject.toml", ROOT / "uv.lock"):
        shutil.copyfile(path, inputs / path.name)
    manifest = {
        "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
        "source": source, "filters": asdict(config), "target_chars": args.target_chars,
        "max_input_docs": args.max_input_docs, "tasks": 1, "workers": 1,
        "sampling": ("seeded file selection; interleaved 1000-document batches; shuffled row groups, original row order within groups"
                     if args.sampling_seed is not None else "sorted shard order, original row order, no shuffle"),
        "sampling_seed": args.sampling_seed,
        "character_unit": "Unicode code points in unchanged text",
        "non_alphanumeric": "not str.isalnum(); includes whitespace and punctuation",
        "blocked_domains": len(bad_domains),
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_status": git_output("status", "--porcelain"),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("datatrove", "datasets", "huggingface-hub", "pyarrow")},
        "input_checksums": {
            str(path.relative_to(output)): sha256(path)
            for path in sorted(inputs.rglob("*")) if path.is_file()
        },
    }
    write_json(output / "manifest.json", manifest)
    try:
        reader_type = ParquetReader if args.sampling_seed is None else InterleavedParquetReader
        reader_options = {} if args.sampling_seed is None else {"sampling_seed": args.sampling_seed}
        reader = reader_type(source["folder"], paths_file=str(inputs / "files.txt"),
                             limit=args.max_input_docs or -1, **reader_options)
        # Retain the source schema, including nullable fields and metadata columns.
        with reader.data_folder.open(source["files"][0], "rb") as handle:
            schema = pq.read_schema(handle).remove_metadata()
        if args.sampling_seed is not None:
            schema = schema.append(pa.field("source_shard", pa.string())).append(pa.field("source_row", pa.int64()))
        LocalPipelineExecutor(
            pipeline=[
                reader,
                BaselineFilter(config, bad_domains),
                CharacterTarget(args.target_chars, output / "summary.json"),
                parquet_writer(output / "data", schema),
            ],
            tasks=1, workers=1, logging_dir=str(output / "logs"),
        ).run()
        summary = json.loads((output / "summary.json").read_text())
        manifest["status"] = "completed" if summary["target_reached"] else "input_exhausted"
        manifest["result"] = summary
        manifest["outputs"] = [
            {"path": str(path.relative_to(output)), "sha256": sha256(path), "bytes": path.stat().st_size}
            for path in sorted((output / "data").glob("*.parquet"))
        ]
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "manifest.json", manifest)
    print(json.dumps(summary, indent=2))
    if not summary["target_reached"]:
        print("WARNING: input ended before the character target was reached.")


if __name__ == "__main__":
    main()
