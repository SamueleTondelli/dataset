"""Check holdout isolation and matching without network access."""

from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from replicate_clusters import compare_reference, prepare


class ReplicationTests(unittest.TestCase):
    def test_holdouts_exclude_ids_and_normalized_text_and_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, new = root / "old", root / "new"
            for p in (old, new):
                (p / "data").mkdir(parents=True)
            old_rows = [{"id": "old-id", "text": "old content", "url": "https://old.test/a"},
                        {"id": "other-old", "text": "Repeated Text", "url": "https://old.test/b"}]
            pq.write_table(pa.Table.from_pylist(old_rows), old / "data/a.parquet")
            new_rows = []
            for shard in ("001_a.parquet", "002_b.parquet"):
                for i in range(10):
                    new_rows.append({"id": f"{shard}:{i}", "text": f"Unique {shard} text {i}",
                                     "url": f"https://{shard[0:3]}.test/{i}", "source_shard": shard, "source_row": i})
            new_rows[0]["id"] = "old-id"
            new_rows[1]["text"] = " repeated   TEXT "
            new_rows[2]["text"] = new_rows[3]["text"]
            pq.write_table(pa.Table.from_pylist(new_rows), new / "data/a.parquet")
            manifest = {"status": "completed", "source": {"revision": "fixed", "files": ["001_a.parquet", "002_b.parquet"]},
                        "filters": {"min_chars": 1}, "result": {"target_reached": True, "characters": sum(len(r["text"]) for r in new_rows)},
                        "input_checksums": {"inputs/bad_domains.txt": "same"}}
            for p in (old, new): (p / "manifest.json").write_text(json.dumps(manifest))
            outputs = []
            for name in ("one", "two"):
                prepare(Namespace(old_baseline=old, new_baseline=new, per_subset=4, output=root / name))
                outputs.append(pq.read_table(root / name / "sample_inputs.parquet").to_pylist())
            self.assertEqual(outputs[0], outputs[1])
            rows = outputs[0]
            self.assertEqual(len(rows), 8)
            self.assertEqual(len({r["original_id"] for r in rows}), 8)
            self.assertNotIn("old-id", [r["original_id"] for r in rows])
            self.assertTrue(all(" ".join(r["text"].split()).casefold() != "repeated text" for r in rows))
            a = {r["upstream_shard"] for r in rows if r["subset"] == "A"}
            b = {r["upstream_shard"] for r in rows if r["subset"] == "B"}
            self.assertFalse(a & b)

    def test_centroid_matching_ignores_cluster_number_permutations(self):
        x = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        matches = compare_reference(x, np.array([0, 0, 1, 1]), x, np.array([9, 9, 4, 4]), {0: "a", 1: "b"})
        best = {r["reference_cluster"]: r for r in matches if r["rank"] == 1}
        self.assertEqual(best[0]["candidate_cluster"], 9)
        self.assertEqual(best[1]["candidate_cluster"], 4)
        self.assertTrue(all(r["mutual_best"] and r["cosine_similarity"] == 1 for r in best.values()))
        self.assertEqual(compare_reference(x, np.array([0, 0, 1, 1]), x, np.full(4, -1), {}), [])


if __name__ == "__main__":
    unittest.main()
