"""Download non-embedding columns of FineWeb2-HQ aligned to an existing local text-only snapshot."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
NON_EMBEDDING_COLUMNS = [
    "text",
    "id",
    "date",
    "dump",
    "file_path",
    "language",
    "language_score",
    "language_script",
    "minhash_cluster_size",
    "top_langs",
    "url",
    "quality_score",
]


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def align_shard_table(remote_table: pa.Table, local_texts: list[str], *, last_row_truncated: bool) -> tuple[pa.Table, dict]:
    """Reorder remote_table to match local_texts row-for-row; handle final truncated row if flagged."""
    remote_texts = remote_table["text"].to_pylist()
    index = defaultdict(deque)
    for i, text in enumerate(remote_texts):
        index[text].append(i)

    duplicate_text_matches = 0
    perm = []
    exact_count = len(local_texts) - (1 if last_row_truncated else 0)
    for row_idx in range(exact_count):
        t = local_texts[row_idx]
        queue = index.get(t)
        if not queue:
            raise ValueError(f"Unmatched local text at row {row_idx}")
        if len(queue) > 1:
            duplicate_text_matches += 1
        perm.append(queue.popleft())

    truncated_original_chars = None
    if last_row_truncated:
        trimmed = local_texts[-1]
        used = set(perm)
        candidates = [
            i for i, text in enumerate(remote_texts)
            if i not in used and text is not None and text.startswith(trimmed)
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected 1 prefix match for truncated final row, found {len(candidates)}")
        match_idx = candidates[0]
        truncated_original_chars = len(remote_texts[match_idx])
        perm.append(match_idx)

    aligned = remote_table.take(pa.array(perm, type=pa.int64()))
    if last_row_truncated:
        text_idx = aligned.schema.get_field_index("text")
        aligned = aligned.set_column(text_idx, "text", pa.array(local_texts, type=pa.string()))

    if aligned["text"].to_pylist() != local_texts:
        raise ValueError("Aligned text verification failed")

    return aligned, dict(
        remote_rows=len(remote_table),
        duplicate_text_matches=duplicate_text_matches,
        truncated_original_chars=truncated_original_chars,
    )


def fetch_remote_shard(revision: str, source_shard: str, columns: list[str], *, max_retries: int = 5) -> pa.Table:
    url = f"hf://datasets/epfml/FineWeb2-HQ@{revision}/{source_shard}"
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            with fsspec.open(url, "rb", cache_type="none") as handle:
                pf = pq.ParquetFile(handle, pre_buffer=True)
                available = set(pf.schema_arrow.names)
                missing = [c for c in columns if c not in available]
                if missing:
                    raise ValueError(f"Missing columns {missing} in {source_shard}")
                return pf.read(columns=columns)
        except Exception as exc:
            last_error = exc
            if attempt == max_retries:
                break
            wait = min(60, 2 ** attempt)
            print(f"[retry {attempt}/{max_retries}] {source_shard}: {type(exc).__name__}: {exc} (sleep {wait}s)", flush=True)
            time.sleep(wait)
    raise last_error


def process_shard(entry: dict, *, reference_dir: Path, output_dir: Path, revision: str, columns: list[str]) -> dict:
    filename = entry["file"]
    source_shard = entry["source_shard"]
    expected_rows = entry["rows"]
    expected_chars = entry["characters"]
    last_row_truncated = bool(entry.get("last_row_truncated", False))

    ref_path = reference_dir / filename
    out_path = output_dir / filename
    local_texts = pq.read_table(ref_path, columns=["text"])["text"].to_pylist()
    if len(local_texts) != expected_rows:
        raise ValueError(f"Reference row mismatch in {ref_path}: {len(local_texts)} != {expected_rows}")

    if out_path.exists():
        existing = pq.read_table(out_path)
        if (
            len(existing) == expected_rows
            and existing.column_names == columns
            and existing["text"].to_pylist() == local_texts
        ):
            chars = sum(len(t) for t in local_texts)
            if chars != expected_chars:
                raise ValueError(f"Character mismatch in existing {out_path}")
            return dict(
                source_shard=source_shard,
                file=filename,
                rows=expected_rows,
                characters=chars,
                parquet_bytes=out_path.stat().st_size,
                sha256=sha256(out_path),
                last_row_truncated=last_row_truncated,
                resumed=True,
                seconds=0.0,
            )
        out_path.unlink()

    t0 = time.perf_counter()
    remote_table = fetch_remote_shard(revision, source_shard, columns)
    aligned, stats = align_shard_table(remote_table, local_texts, last_row_truncated=last_row_truncated)
    chars = sum(len(t) for t in local_texts)
    if chars != expected_chars:
        raise ValueError(f"Character mismatch in {filename}: {chars} != {expected_chars}")

    tmp = out_path.with_suffix(".parquet.tmp")
    pq.write_table(aligned, tmp, compression="zstd")
    tmp.replace(out_path)
    elapsed = time.perf_counter() - t0
    return dict(
        source_shard=source_shard,
        file=filename,
        rows=expected_rows,
        characters=chars,
        parquet_bytes=out_path.stat().st_size,
        sha256=sha256(out_path),
        last_row_truncated=last_row_truncated,
        resumed=False,
        seconds=round(elapsed, 2),
        **stats,
    )


def save_json(path: Path, value: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(args):
    ref_dir = args.reference.resolve()
    out_dir = args.output.resolve()
    ref_manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
    if ref_manifest.get("status") != "complete":
        raise ValueError("Reference manifest is not complete")

    revision = ref_manifest["revision"]
    entries = ref_manifest["outputs"]
    if args.limit_shards is not None:
        entries = entries[:args.limit_shards]

    out_dir.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc).isoformat()
    t_start = time.perf_counter()

    results_by_file = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                process_shard,
                entry,
                reference_dir=ref_dir,
                output_dir=out_dir,
                revision=revision,
                columns=NON_EMBEDDING_COLUMNS,
            ): entry["file"]
            for entry in entries
        }
        done = 0
        for future in as_completed(futures):
            info = future.result()
            results_by_file[info["file"]] = info
            done += 1
            status = "resumed" if info["resumed"] else f"{info['seconds']:.1f}s"
            print(
                f"[{done:02d}/{len(entries):02d}] {info['file']} <- {info['source_shard']} "
                f"rows={info['rows']:,} bytes={info['parquet_bytes']/1e6:.1f}MB ({status})",
                flush=True,
            )

    ordered = [results_by_file[e["file"]] for e in entries]
    total_rows = sum(r["rows"] for r in ordered)
    total_chars = sum(r["characters"] for r in ordered)
    total_bytes = sum(r["parquet_bytes"] for r in ordered)
    wall_seconds = round(time.perf_counter() - t_start, 2)

    manifest = dict(
        source=ref_manifest["source"],
        license=ref_manifest["license"],
        revision=revision,
        config=ref_manifest["config"],
        split=ref_manifest["split"],
        target_characters=ref_manifest["target_characters"],
        character_unit=ref_manifest["character_unit"],
        seed=ref_manifest["seed"],
        selection=ref_manifest["selection"],
        alignment=f"Row-for-row exact text alignment against {ref_dir.name} (preserving order and final-row truncation)",
        reference_manifest_sha256=sha256(ref_dir / "manifest.json"),
        columns=NON_EMBEDDING_COLUMNS,
        excluded_columns=["embeddings"],
        compression="zstd",
        synthetic=False,
        started_utc=started_utc,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        wall_seconds=wall_seconds,
        characters=total_chars,
        rows=total_rows,
        parquet_bytes=total_bytes,
        outputs=ordered,
        status="complete" if args.limit_shards is None else "partial_smoke",
    )
    save_json(out_dir / "manifest.json", manifest)
    print(
        f"Completed {len(ordered)} shards: {total_rows:,} rows, {total_chars:,} chars, "
        f"{total_bytes/1e9:.2f} GB in {wall_seconds:.1f}s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "artifacts/fineweb2-hq/ita_Latn-text-10b")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/fineweb2-hq/ita_Latn-10b")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-shards", type=int, help="Optional shard cap for a small smoke test")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be >= 1")
    run(args)


if __name__ == "__main__":
    main()
