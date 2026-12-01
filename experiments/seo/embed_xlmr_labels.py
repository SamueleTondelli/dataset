"""Freeze the Gemma-v2 labeled cohort and encode it with the HQ-Plus feature path."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from pipelines.hq_plus import XLMREncoder, embedding_metadata, load_hq_head
from pipelines.score_hq_plus import ROOT, checksum, now, write_json
from experiments.seo.train_classifier import CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "artifacts/seo-classifier/ffn-gemma2-v2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads((args.baseline / "manifest.json").read_text())
    labels_path = args.baseline / "inputs/labels.parquet"
    assert checksum(labels_path) == baseline["inputs"]["labels_sha256"]
    labels = pq.read_table(labels_path).replace_schema_metadata(None)
    labels = labels.filter(pc.is_in(labels["label"], value_set=pa.array(list(CLASSES))))
    assert len(labels) == baseline["data"]["available_labels"] == 13176
    assert sum(r["split"] == "train" for r in labels.to_pylist()) == baseline["data"]["labeled"] == 12810
    source = Path(baseline["inputs"]["embeddings_path"])
    assert checksum(source) == baseline["inputs"]["embeddings_sha256"]
    wanted = pa.array(labels["sample_id"].to_pylist())
    rows = {}
    for batch in pq.ParquetFile(source).iter_batches(batch_size=256, columns=["sample_id", "original_id", "text"]):
        for row in batch.filter(pc.is_in(batch["sample_id"], value_set=wanted)).to_pylist():
            rows[row["sample_id"]] = row
    assert set(rows) == set(wanted.to_pylist())
    records = [rows[key] for key in labels["sample_id"].to_pylist()]
    assert [r["original_id"] for r in records] == labels["doc_id"].to_pylist()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "inputs").mkdir()
    for path in [Path(__file__), ROOT / "pipelines/hq_plus.py", ROOT / "uv.lock"]:
        shutil.copy2(path, args.output / "inputs" / path.name)
    shutil.copy2(args.baseline / "manifest.json", args.output / "inputs/baseline_manifest.json")
    pq.write_table(labels, args.output / "labels.parquet", compression="zstd")
    manifest = dict(status="running", started_at=now(), documents=len(records), model=embedding_metadata(),
        source=dict(path=str(source), sha256=baseline["inputs"]["embeddings_sha256"]),
        labels_sha256=checksum(labels_path), selected_labels_sha256=checksum(args.output / "labels.parquet"),
        provenance=baseline["provenance"], batch_size=8,
        comparison_policy=dict(max_macro_f1_loss=.02, max_word_salad_recall_loss=.05,
            max_legible_bad_recall_loss=.05, selection="Validation only; test evaluated once after selection; baseline partitions fixed",
            warning="Operational material-loss margins, not a claim of statistically established equivalence"))
    write_json(args.output / "manifest.json", manifest)
    torch.set_num_threads(4)
    encoder = XLMREncoder("cuda", ROOT / "artifacts/.cache/huggingface/hub", local_files_only=True)
    head, _ = load_hq_head("cuda", ROOT / "artifacts/.cache/huggingface/hub", local_files_only=True)
    schema = pa.schema([("original_id",pa.string()),("sample_id",pa.string()),
        ("embedding",pa.list_(pa.float32(),768)),("hq_plus_logit",pa.float32()),
        ("hq_plus_score",pa.float32()),("hq_input_tokens",pa.int64())])
    truncated = 0
    with pq.ParquetWriter(args.output / "embeddings.parquet", schema, compression="zstd") as writer:
        for start in range(0, len(records), 8):
            group = records[start:start+8]
            vectors, lengths = encoder.embed([r["text"] for r in group])
            logits = head(vectors).detach().cpu()
            array = vectors.cpu().numpy()
            assert np.isfinite(array).all() and torch.isfinite(logits).all()
            table = pa.table(dict(original_id=[r["original_id"] for r in group], sample_id=[r["sample_id"] for r in group],
                embedding=pa.FixedSizeListArray.from_arrays(pa.array(array.ravel()),768),
                hq_plus_logit=logits.numpy(),hq_plus_score=logits.sigmoid().numpy(),hq_input_tokens=lengths))
            writer.write_table(table)
            truncated += int((lengths>512).sum())
            if start == 0 or start % 512 == 0:
                print(f"Embedded {start+len(group)}/{len(records)}",flush=True)
    assert pq.ParquetFile(args.output / "embeddings.parquet").metadata.num_rows == len(records)
    manifest.update(status="completed", finished_at=now(), truncated_documents=truncated,
        class_counts=dict(Counter(labels["label"].to_pylist())),
        outputs={"embeddings.parquet":checksum(args.output / "embeddings.parquet")})
    write_json(args.output / "manifest.json",manifest)
    print(json.dumps(dict(status="completed",documents=len(records),truncated=truncated)),flush=True)


if __name__ == "__main__":
    main()
