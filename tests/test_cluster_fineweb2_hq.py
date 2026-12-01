import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.seo.cluster_fineweb2_hq import (
    align_text_vectors,
    sample_fineweb2_hq,
    summarize_text_clusters,
)


class FineWeb2HQClusterChecks(unittest.TestCase):
    def test_sample_provenance_determinism_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory)
            pq.write_table(
                pa.table(dict(text=["prima <EOS> frase", "secondo testo", "terzo testo"])),
                src / "part-000.parquet",
            )
            pq.write_table(
                pa.table(dict(text=["quarto testo", "quinto troncato"])),
                src / "part-001.parquet",
            )
            manifest = dict(
                source="https://huggingface.co/datasets/epfml/FineWeb2-HQ",
                license="odc-by",
                revision="rev1",
                config="ita_Latn",
                split="train",
                rows=5,
                characters=65,
                status="complete",
                outputs=[
                    dict(source_shard="ita_Latn/000.parquet", file="part-000.parquet", rows=3, last_row_truncated=False),
                    dict(source_shard="ita_Latn/001.parquet", file="part-001.parquet", rows=2, last_row_truncated=True),
                ],
            )
            (src / "manifest.json").write_text(json.dumps(manifest))

            t1, _, shards = sample_fineweb2_hq(src, 5, seed=42)
            t2, _, _ = sample_fineweb2_hq(src, 5, seed=42)
            self.assertEqual(len(shards), 2)
            self.assertEqual(t1.to_pylist(), t2.to_pylist())
            self.assertEqual(
                t1["sample_id"].to_pylist(),
                [
                    "fineweb2-hq:part-000.parquet:0",
                    "fineweb2-hq:part-000.parquet:1",
                    "fineweb2-hq:part-000.parquet:2",
                    "fineweb2-hq:part-001.parquet:0",
                    "fineweb2-hq:part-001.parquet:1",
                ],
            )
            self.assertEqual(t1["embedding_text"][0].as_py(), "prima \n frase")
            self.assertEqual(t1["last_row_truncated"].to_pylist(), [False, False, False, False, True])

            sub, _, _ = sample_fineweb2_hq(src, 3, seed=7)
            self.assertEqual(len(sub), 3)
            self.assertEqual(len(set(sub["sample_id"].to_pylist())), 3)

            manifest["outputs"][0]["rows"] = 2
            (src / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Row count mismatch"):
                sample_fineweb2_hq(src, 2, seed=42)

    def test_align_text_vectors_and_summarize(self):
        table = pa.table(dict(
            sample_id=["a", "b"],
            text=["uno testo lungo", "due testo lungo"],
            chunks=pa.array([1, 2], type=pa.int32()),
            tokens=pa.array([10, 20], type=pa.int32()),
            embedding=pa.FixedSizeListArray.from_arrays(pa.array([1.0, 0.0, 0.0, 1.0], type=pa.float32()), 2),
        ))
        rows = [
            dict(sample_id="b", part_file="p0", source_shard="s0", source_row=1, char_length=15, text="due testo lungo"),
            dict(sample_id="a", part_file="p0", source_shard="s0", source_row=0, char_length=15, text="uno testo lungo"),
        ]
        vecs, chunks, tokens = align_text_vectors(rows, table)
        np.testing.assert_array_equal(vecs, [[0.0, 1.0], [1.0, 0.0]])
        np.testing.assert_array_equal(chunks, [2, 1])
        np.testing.assert_array_equal(tokens, [20, 10])

        with self.assertRaisesRegex(ValueError, "differs"):
            align_text_vectors([rows[0] | {"text": "altered"}, rows[1]], table)

        summaries, examples = summarize_text_clusters(
            rows,
            vecs,
            chunks,
            tokens,
            np.array([-1, -1]),
            np.array([0.0, 0.0]),
            [],
        )
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0]["cluster"], -1)
        self.assertEqual(len(examples), 2)


if __name__ == "__main__":
    unittest.main()
