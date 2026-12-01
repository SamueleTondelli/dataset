"""Uniformly sample local Italian SYNTH rows; compose query and answer only."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from pipelines.score_hq_plus import ROOT, checksum, now, write_json


def query_answer(row):
    query = row["query"] if row["query"] is not None else ""
    answer = row["synthetic_answer"] if row["synthetic_answer"] is not None else ""
    if not isinstance(query, str) or not isinstance(answer, str) or not (query + answer).strip():
        raise ValueError("Expected string query/answer and nonempty combined text")
    return query + "\n\n" + answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts/synth_it")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    files = sorted(args.source.glob("*.parquet"))
    imported = json.loads((args.source / "manifest.json").read_text())
    sizes = [pq.ParquetFile(path).metadata.num_rows for path in files]
    total = sum(sizes)
    assert files and total == imported["rows"]
    if not 0 < args.sample_size <= total:
        parser.error("Sample size must be positive and no larger than the corpus")
    indices = random.Random(args.seed).sample(range(total), args.sample_size)
    selected = set(indices)
    records, sources = {}, []
    offset = 0
    # Never read synthetic_reasoning or query_seed_text into the scoring sample.
    columns = ["synth_id", "language", "exercise", "model", "query", "synthetic_answer",
               "seed_license", "query_seed_url", "additional_seed_url", "constraints", "script"]
    for path, size in zip(files, sizes):
        local = sorted(i-offset for i in selected if offset <= i < offset+size)
        reader = pq.ParquetFile(path)
        group_start = 0
        for group in range(reader.num_row_groups):
            group_end = group_start + reader.metadata.row_group(group).num_rows
            wanted = [i for i in local if group_start <= i < group_end]
            if wanted:
                rows = reader.read_row_group(group, columns=columns).take(
                    pa.array([i-group_start for i in wanted], type=pa.int64())).to_pylist()
                for local_row, row in zip(wanted, rows):
                    assert row["language"] == "it"
                    row.update(sample_id=f"synth_it:{path.name}:{local_row}",
                        raw_source_file=str(path.resolve()), raw_source_row=local_row,
                        raw_global_row=offset+local_row, text=query_answer(row), synthetic=True)
                    assert "synthetic_reasoning" not in row
                    records[offset+local_row] = row
            group_start = group_end
        sources.append(dict(path=str(path.resolve()), rows=size, sampled=len(local),
                            bytes=path.stat().st_size, sha256=checksum(path)))
        offset += size
        print(f"Sampled {len(local)} rows from {path.name} ({len(records)}/{args.sample_size})",flush=True)
    assert set(records) == selected and len(records) == args.sample_size
    rows = [records[i] for i in indices]
    assert len({r["sample_id"] for r in rows}) == len(rows)
    assert all(r["text"] == query_answer(r) for r in rows)
    args.output.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rows), args.output / "sample.parquet", compression="zstd")
    (args.output / "inputs").mkdir()
    shutil.copy2(__file__, args.output / "inputs" / Path(__file__).name)
    shutil.copy2(args.source / "manifest.json", args.output / "inputs/import_manifest.json")
    provenance = dict(dataset=imported["dataset"], language="it", split=imported["split"],
        imported_revision=imported.get("revision"), resolved_upstream_commit=None,
        revision_note="Import manifest specifies main without a resolved commit; exact local shard SHA-256 hashes identify the scored snapshot.",
        license="CC-BY-4.0 (dataset card); seed licenses retained per row",
        license_source="https://huggingface.co/datasets/PleIAs/SYNTH", synthetic=True,
        generation_models=dict(Counter(r["model"] for r in rows)),
        exercise_counts=dict(Counter(r["exercise"] for r in rows)),
        generation_settings="Provided upstream model, exercise, constraints and script fields retained per row. Additional decoding settings unavailable.",
        text_composition='query + "\\n\\n" + synthetic_answer; synthetic_reasoning excluded',
        missing_field_policy="Null fields treated as empty strings, no row replacement; original fields retained",
        empty_queries=sum(not (r["query"] or "").strip() for r in rows),
        empty_answers=sum(not (r["synthetic_answer"] or "").strip() for r in rows),
        seed_licenses=dict(Counter(r["seed_license"] for r in rows)))
    write_json(args.output / "manifest.json", dict(status="completed", created_at=now(), command=sys.argv,
        source_documents=total, sampled_documents=len(rows), seed=args.seed,
        sampling="Python random.Random.sample over all global row positions across sorted source shards; uniform without replacement",
        input_columns=columns, reasoning_column_read=False, sources=sources,
        source_manifest_sha256=checksum(args.source / "manifest.json"), provenance=provenance,
        output_sha256=checksum(args.output / "sample.parquet"), code_sha256=checksum(Path(__file__)),
        validation="Exact sampled global row set/order, unique source-location IDs, Italian language, nonempty combined text, exact concatenation, no reasoning column"))
    print(json.dumps(dict(documents=len(rows),source_documents=total,provenance=provenance),indent=2),flush=True)


if __name__ == "__main__":
    main()
