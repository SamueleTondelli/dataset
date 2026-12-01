import json
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.seo.cluster_pipeline import load_documents


class PipelineSourceChecks(unittest.TestCase):
    def test_source_identity_text_and_count_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "data").mkdir()
            manifest = dict(status="completed", result=dict(counts=dict(retained_documents=2)))
            (run / "manifest.json").write_text(json.dumps(manifest))
            rows = [dict(id="b", text="  prima <EOS> dopo  ", source_shard="a.parquet", source_row=9),
                    dict(id="a", text="secondo", source_shard="a.parquet", source_row=11)]
            pq.write_table(pa.Table.from_pylist(rows), run / "data/000.parquet")
            table, _, _ = load_documents(run)
            self.assertEqual(table["sample_id"].to_pylist(), ["fineweb2:a.parquet:9", "fineweb2:a.parquet:11"])
            self.assertEqual(table["text"].to_pylist(), [r["text"] for r in rows])
            self.assertEqual(table["embedding_text"][0].as_py(), "prima \n dopo")
            self.assertEqual(load_documents(run, limit=1)[0].num_rows, 1)
            rows[1]["source_row"] = 9
            pq.write_table(pa.Table.from_pylist(rows), run / "data/000.parquet")
            with self.assertRaisesRegex(ValueError, "Duplicate source"):
                load_documents(run)
            pq.write_table(pa.Table.from_pylist(rows[:1]), run / "data/000.parquet")
            with self.assertRaisesRegex(ValueError, "row count"):
                load_documents(run)


if __name__ == "__main__":
    unittest.main()
