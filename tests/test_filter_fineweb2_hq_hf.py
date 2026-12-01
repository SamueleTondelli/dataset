import unittest

import pyarrow as pa
from datatrove.data import Document

from pipelines.fineweb2 import BaselineFilter, FilterConfig
from pipelines.filter_fineweb2_hq_hf import (
    BaselineConfig,
    baseline_check,
    chunk_slice,
    filter_table,
)


class _DummyScorer:
    gpt_cut = -0.06563484210991356

    def score_classifier(self, texts):
        scores, preds = [], []
        for t in texts:
            if "SALAD" in t:
                scores.append(0.05)
                preds.append("word_salad")
            else:
                scores.append(0.98)
                preds.append("good_text")
        return scores, preds, 0.01

    def score_gpt(self, texts):
        return [0.2 if "BADGPT" in t else -0.5 for t in texts], 0.01


class FilterFineWeb2HQHFTests(unittest.TestCase):
    def test_chunk_slice_disjoint_complete_partition(self):
        items = [f"ita_Latn/000_{i:05d}.parquet" for i in range(278)]
        for n in (1, 4, 6):
            slices = [chunk_slice(items, n, k) for k in range(1, n + 1)]
            combined = [x for sl in slices for x in sl]
            self.assertEqual(combined, items)
            self.assertEqual(len(set(combined)), 278)
            self.assertTrue(all(len(sl) > 0 for sl in slices))

    def test_baseline_check_matches_datatrove_baseline_filter(self):
        bad = {"spam.example"}
        bf = BaselineFilter(FilterConfig(), bad)
        cfg = BaselineConfig()
        good = "Testo italiano coerente e ben scritto. " * 20
        cases = [
            (good, "https://ok.it/a", 0.99),
            ("corto", "https://ok.it/a", 0.99),
            ("a" * 50_001, "https://ok.it/a", 0.99),
            (good, "https://ok.it/a", 0.95),
            (good, "https://ok.it/a", None),
            (good, "https://sub.spam.example/x", 0.99),
            (good, "not-a-url", 0.99),
            ("!!!???   " * 80, "https://ok.it/a", 0.99),
        ]
        for text, url, lscore in cases:
            dt_res = bf.filter(Document(id="x", text=text, metadata=dict(url=url, language_score=lscore)))
            expected = None if dt_res is True else dt_res[1]
            got = baseline_check(text, url, lscore, cfg, bad)
            self.assertEqual(got, expected, (url, lscore, len(text)))

    def test_filter_table_schema_and_counts(self):
        good = "Testo italiano coerente e ben scritto. " * 20
        tbl = pa.table(dict(
            text=["corto", good, "SALAD " + good, "BADGPT " + good, good],
            id=["0", "1", "2", "3", "4"],
            url=["https://ok.it/0", "https://spam.example/1", "https://ok.it/2", "https://ok.it/3", "https://ok.it/4"],
            language_score=[0.99, 0.99, 0.99, 0.99, 0.99],
            quality_score=[0.5, 0.5, 0.5, 0.5, 0.5],
        ))
        out, stats = filter_table(
            tbl, "ita_Latn/000_00000.parquet", BaselineConfig(), {"spam.example"}, _DummyScorer(), buffer_docs=2
        )
        self.assertEqual(len(out), 1)
        self.assertEqual(out["id"].to_pylist(), ["4"])
        self.assertEqual(out["source_shard"].to_pylist(), ["ita_Latn/000_00000.parquet"])
        self.assertEqual(out["source_row"].to_pylist(), [4])
        self.assertEqual(stats["counts"]["retained_documents"], 1)
        self.assertEqual(stats["rejected"], {
            "baseline/too_short": 1,
            "baseline/bad_domain": 1,
            "classifier/word_salad": 1,
            "gpt/gpt_score": 1,
        })


if __name__ == "__main__":
    unittest.main()
