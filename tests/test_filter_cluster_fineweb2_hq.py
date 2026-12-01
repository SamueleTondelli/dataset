import unittest

from experiments.seo.filter_cluster_fineweb2_hq import (
    original_cluster_retention_table,
    run_post_hq_cascade,
)


class _DummyStage:
    def __init__(self, fn):
        self.fn = fn

    def filter_batch(self, batch):
        return [self.fn(doc) for doc in batch]


class FilterClusterFineWeb2HQTests(unittest.TestCase):
    def test_sequential_cascade_short_circuits_and_reconciles(self):
        rows = [
            dict(sample_id="d0", part_file="p0", source_shard="s0", source_row=0, char_length=10, original_cluster_seed42=1, text="word salad"),
            dict(sample_id="d1", part_file="p0", source_shard="s0", source_row=1, char_length=11, original_cluster_seed42=1, text="legible bad"),
            dict(sample_id="d2", part_file="p0", source_shard="s0", source_row=2, char_length=8, original_cluster_seed42=2, text="bad gpt!"),
            dict(sample_id="d3", part_file="p0", source_shard="s0", source_row=3, char_length=9, original_cluster_seed42=2, text="bad chunk"),
            dict(sample_id="d4", part_file="p0", source_shard="s0", source_row=4, char_length=9, original_cluster_seed42=2, text="good keep"),
        ]

        def cls_fn(doc):
            if doc.id == "d0":
                doc.metadata.update(classifier_score=0.05, classifier_prediction="word_salad")
                return (False, "classifier_score")
            if doc.id == "d1":
                doc.metadata.update(classifier_score=0.10, classifier_prediction="legible_bad")
                return (False, "classifier_score")
            doc.metadata.update(classifier_score=0.95, classifier_prediction="good_text")
            return True

        def gpt_fn(doc):
            if doc.id == "d2":
                doc.metadata["gpt_score"] = 0.2
                return (False, "gpt_score")
            doc.metadata["gpt_score"] = -0.5
            return True

        def chunk_fn(doc):
            if doc.id == "d3":
                doc.metadata.update(chunk_distance=0.15, chunk_count=4, chunk_score_status="scored")
                return (False, "chunk_distance")
            doc.metadata.update(chunk_distance=0.05, chunk_count=3, chunk_score_status="scored")
            return True

        stages = [("classifier", _DummyStage(cls_fn)), ("gpt", _DummyStage(gpt_fn)), ("chunk", _DummyStage(chunk_fn))]
        decisions, stats, reasons, preds, secs = run_post_hq_cascade(rows, stages, device="cpu", batch_size=2)

        self.assertGreaterEqual(secs, 0.0)
        self.assertEqual([d["retained"] for d in decisions], [False, False, False, False, True])
        self.assertIsNone(decisions[0]["gpt_score"])
        self.assertIsNone(decisions[2]["chunk_distance"])
        self.assertEqual(stats["classifier"]["documents_in"], 5)
        self.assertEqual(stats["gpt"]["documents_in"], 3)
        self.assertEqual(stats["chunk"]["documents_in"], 2)
        self.assertEqual(reasons, {
            "classifier/word_salad": 1,
            "classifier/legible_bad": 1,
            "gpt/gpt_score": 1,
            "chunk/chunk_distance": 1,
        })
        self.assertEqual(preds, {"word_salad": 1, "legible_bad": 1, "good_text": 3})

        ret = original_cluster_retention_table(
            decisions,
            {"d4": 7},
            [dict(cluster=1, keywords=["a"]), dict(cluster=2, keywords=["b"])],
        )
        by_c = {r["original_cluster"]: r for r in ret}
        self.assertEqual(by_c[1]["retained_documents"], 0)
        self.assertEqual(by_c[1]["dropped_classifier_word_salad"], 1)
        self.assertEqual(by_c[1]["dropped_classifier_legible_bad"], 1)
        self.assertEqual(by_c[2]["retained_documents"], 1)
        self.assertEqual(by_c[2]["dropped_gpt"], 1)
        self.assertEqual(by_c[2]["dropped_chunk"], 1)
        self.assertEqual(by_c[2]["top_new_clusters"], [dict(cluster=7, documents=1)])


if __name__ == "__main__":
    unittest.main()
