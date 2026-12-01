"""Draw a fixed review sample by HQ-Plus score band and previous filter decision."""

import argparse
from collections import Counter
from pathlib import Path
import random
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from pipelines.score_hq_plus import ROOT, ENCODER, ENCODER_REVISION, checksum, now, write_json


BANDS = [(0, .01), (.01, .1), (.1, .5), (.5, .9), (.9, 1.000001)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--per-group", type=int, default=2)
    args = parser.parse_args()
    if args.per_group < 1:
        parser.error("per-group must be positive")
    base = ROOT / "artifacts/seo-filtering"
    sources = {label: base / f"hq-plus-{label}-5k-v1/scores.parquet" for label in ["retained", "rejected"]}
    tables = {label: pq.read_table(path) for label, path in sources.items()}
    rng = random.Random(args.seed)
    records, groups = [], []
    for band, (low, high) in enumerate(BANDS):
        for population, table in tables.items():
            scores = table["hq_plus_score"].to_numpy()
            eligible = ((scores >= low) & (scores < high)).nonzero()[0].tolist()
            for example, index in enumerate(rng.sample(eligible, args.per_group), start=1):
                record = table.slice(index, 1).to_pylist()[0]
                record.update(review_band=band, review_population=population,
                              review_example=example, review_score_row=index)
                records.append(record)
            groups.append(dict(band=band, lower=low, upper=min(high, 1), population=population,
                               eligible=len(eligible), sampled=args.per_group))
    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER, revision=ENCODER_REVISION,
        cache_dir=str(ROOT / "artifacts/.cache/huggingface/hub"), local_files_only=True)
    for record in records:
        encoded = tokenizer(record["text"], return_offsets_mapping=True, verbose=False)
        assert len(encoded["input_ids"]) == record["hq_input_tokens"]
        end = encoded["offset_mapping"][510][1] if record["hq_truncated"] else len(record["text"])
        record["hq_scored_text"] = record["text"][:end]
        record["hq_unscored_text"] = record["text"][end:]
        assert record["hq_scored_text"] + record["hq_unscored_text"] == record["text"]
    assert len({r["sample_id"] for r in records}) == len(records)
    counts = Counter((r["review_band"], r["review_population"]) for r in records)
    assert len(counts) == 10 and all(n == args.per_group for n in counts.values())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(records), output / "documents.parquet", compression="zstd")
    (output / "inputs").mkdir()
    shutil.copy2(__file__, output / "inputs" / Path(__file__).name)
    write_json(output / "manifest.json", dict(
        status="completed", created_at=now(), seed=args.seed, per_group=args.per_group,
        sampling="Uniform without replacement within each score band and retained/rejected group; bands then retained/rejected iteration order",
        score_bands=groups, source_files=[dict(population=k, path=str(p), sha256=checksum(p)) for k,p in sources.items()],
        documents=len(records), document_ids=[r["sample_id"] for r in records],
        synthetic=False, source_manifest_files=[str(p.parent / "manifest.json") for p in sources.values()],
        documents_sha256=checksum(output / "documents.parquet"), code_sha256=checksum(Path(__file__)),
        scored_text="Original-text prefix ending at offset of XLM-R token 510, or full text for untruncated pages. Scorer uses BOS + first 510 content tokens + EOS when truncated.",
        validation="20 unique IDs, 2 examples per band/population, source token counts verified, scored and unscored text reconstruct full original text"))
    for r in records:
        print(f'{r["review_band"]} {r["review_population"]} {r["review_example"]} score={r["hq_plus_score"]:.8g} reason={r["filter_reason"]} url={r["url"]}\n{r["hq_scored_text"][:500]}\n')


if __name__ == "__main__":
    main()
