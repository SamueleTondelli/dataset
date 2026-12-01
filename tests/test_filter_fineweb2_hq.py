import json
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from pipelines.fineweb2 import BaselineFilter, FilterConfig, sha256
from pipelines.filter_fineweb2_hq import (
    ensure_split_plan,
    filter_shard,
    split_shards_balanced,
)


class _FakeClassifier:
    def filter_batch(self, batch):
        out = []
        for doc in batch:
            if "SALAD" in doc.text:
                doc.metadata.update(classifier_score=0.05, classifier_prediction="word_salad")
                out.append((False, "classifier_score"))
            else:
                doc.metadata.update(classifier_score=0.98, classifier_prediction="good_text")
                out.append(True)
        return out


class _FakeGPT:
    def filter_batch(self, batch):
        out = []
        for doc in batch:
            if "BADGPT" in doc.text:
                doc.metadata["gpt_score"] = 0.25
                out.append((False, "gpt_score"))
            else:
                doc.metadata["gpt_score"] = -0.50
                out.append(True)
        return out


class FilterFineWeb2HQTests(unittest.TestCase):
    def test_balanced_3way_split_and_plan_verification(self):
        outputs = [
            dict(file=f"part-{i:03d}.parquet", source_shard=f"s{i}", rows=100, characters=c)
            for i, c in enumerate([10, 10, 10, 15, 15, 30])
        ]
        groups = split_shards_balanced(outputs, 3)
        self.assertEqual([sum(e["characters"] for e in g) for g in groups], [30, 30, 30])
        self.assertEqual([e["file"] for g in groups for e in g], [e["file"] for e in outputs])

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            out = Path(tmp) / "out"
            src.mkdir(); out.mkdir()
            manifest = dict(revision="rev1", license="odc-by", outputs=outputs, status="complete")
            (src / "manifest.json").write_text(json.dumps(manifest))
            cfg = FilterConfig()
            pol = dict(name="cascade_95_0.10", gpt_cut=-0.065)
            p1 = ensure_split_plan(out, src, manifest, 3, cfg, pol, 10)
            p2 = ensure_split_plan(out, src, manifest, 3, cfg, pol, 10)
            self.assertEqual(p1, p2)
            with self.assertRaisesRegex(ValueError, "differs"):
                ensure_split_plan(out, src, manifest, 3, FilterConfig(min_chars=600), pol, 10)

    def test_filter_shard_pipeline_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            in_path = tmp / "part-000.parquet"
            out_path = tmp / "out.parquet"
            good_body = "Testo italiano coerente e ben scritto. " * 20
            rows = [
                dict(text="corto", id="id0", url="https://ok.it/0", language_score=0.99, quality_score=0.5),
                dict(text=good_body, id="id1", url="https://spam.example/1", language_score=0.99, quality_score=0.5),
                dict(text=good_body, id="id2", url="https://ok.it/2", language_score=0.90, quality_score=0.5),
                dict(text="SALAD " + good_body, id="id3", url="https://ok.it/3", language_score=0.99, quality_score=0.5),
                dict(text="BADGPT " + good_body, id="id4", url="https://ok.it/4", language_score=0.99, quality_score=0.5),
                dict(text=good_body, id="id5", url="https://ok.it/5", language_score=0.99, quality_score=0.5),
            ]
            pq.write_table(pa.Table.from_pylist(rows), in_path)
            entry = dict(file="part-000.parquet", source_shard="ita_Latn/000.parquet", rows=len(rows), sha256=sha256(in_path))

            info = filter_shard(
                in_path,
                entry,
                out_path,
                BaselineFilter(FilterConfig(), {"spam.example"}),
                _FakeClassifier(),
                _FakeGPT(),
                device="cpu",
                batch_size=2,
            )
            self.assertEqual(info["counts"]["input_documents"], 6)
            self.assertEqual(info["counts"]["after_baseline"], 3)
            self.assertEqual(info["counts"]["after_classifier"], 2)
            self.assertEqual(info["counts"]["retained_documents"], 1)
            self.assertEqual(info["rejected"], {
                "baseline/too_short": 1,
                "baseline/bad_domain": 1,
                "baseline/language_score": 1,
                "classifier/word_salad": 1,
                "gpt/gpt_score": 1,
            })
            out_tbl = pq.read_table(out_path)
            self.assertEqual(len(out_tbl), 1)
            self.assertEqual(out_tbl["id"].to_pylist(), ["id5"])
            self.assertEqual(out_tbl["source_row"].to_pylist(), [5])
            self.assertAlmostEqual(out_tbl["gpt_score"][0].as_py(), -0.50)


if __name__ == "__main__":
    unittest.main()
