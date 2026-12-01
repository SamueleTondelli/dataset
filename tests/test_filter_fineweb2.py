import contextlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest

from datatrove.data import Document
import pyarrow as pa
import pyarrow.parquet as pq

from pipelines.filter_fineweb2 import (
    Progress, SourceReader, filter_documents, make_filters, output_schema, parse_args,
)
from pipelines.fineweb2 import BaselineFilter, FilterConfig, parquet_writer


class FakeScore:
    def __init__(self, stage):
        self.stage = stage

    def filter_batch(self, docs):
        if self.stage == "gpt":
            time.sleep(.06)  # The heartbeat must work even while inference blocks.
        results = []
        for doc in docs:
            if self.stage == "hq_classifier":
                doc.metadata.update(hq_plus_score=.9, classifier_prediction="good_text", classifier_score=.9)
                reason = {"1": "hq_plus_score", "2": "classifier_score"}.get(doc.id)
            elif self.stage == "gpt":
                doc.metadata["gpt_score"] = -.1
                reason = "gpt_score" if doc.id == "3" else None
            else:
                doc.metadata.update(chunk_distance=.05, chunk_score_status="scored", chunk_count=3)
                reason = "chunk_distance" if doc.id == "4" else None
            results.append((False, reason) if reason else True)
        return results


class StreamingPipelineChecks(unittest.TestCase):
    def test_local_parquet_cascade_preserves_source_and_reports_live_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            rows = [dict(id=str(i), text="Questo è un documento italiano leggibile. " * 20,
                         url=f"https://example.org/{i}", language_score=.99, dump="source-dump") for i in range(7)]
            rows[5]["language_score"] = .5
            for index, group in enumerate((rows[:3], rows[3:])):
                pq.write_table(pa.Table.from_pylist(group), raw / f"{index}.parquet")
            schema = output_schema(pq.read_schema(raw / "0.parquet"))
            reader = SourceReader(str(raw), batch_size=2, glob_pattern="*.parquet")
            filters = [("baseline", BaselineFilter(FilterConfig(), set())),
                       ("hq_classifier", FakeScore("hq_classifier")),
                       ("gpt", FakeScore("gpt")), ("chunk", FakeScore("chunk"))]
            console = io.StringIO()
            with contextlib.redirect_stdout(console), Progress(root, .01) as progress:
                with parquet_writer(root / "data", schema) as writer, parquet_writer(root / "rejected", schema) as excluded:
                    reason = filter_documents(reader.run(None), filters, writer, progress,
                                              batch_size=7, rejected_writer=excluded)
            state = json.loads((root / "progress.json").read_text())
            self.assertEqual(reason, "input_exhausted")
            self.assertEqual(state["status"], "completed")
            self.assertEqual(state["counts"]["input_documents"], 7)
            self.assertEqual(state["counts"]["retained_documents"], 2)
            self.assertEqual(state["counts"]["after_hq"], 5)
            self.assertEqual(state["counts"]["after_classifier"], 4)
            self.assertEqual(sum(state["rejected"].values()), 5)
            self.assertIn("phase=gpt", console.getvalue())
            retained = pq.read_table(root / "data").to_pylist()
            rejected = pq.read_table(root / "rejected").to_pylist()
            self.assertEqual({r["id"] for r in retained}, {"0", "6"})
            for row in retained + rejected:
                self.assertEqual(row["text"], rows[int(row["id"])]["text"])
                self.assertEqual(row["dump"], "source-dump")
                self.assertEqual(Path(row["source_shard"]).name, "0.parquet" if int(row["id"]) < 3 else "1.parquet")
                self.assertEqual(row["source_row"], int(row["id"]) if int(row["id"]) < 3 else int(row["id"]) - 3)
            by_id = {r["id"]: r for r in rejected}
            self.assertIsNone(by_id["1"]["gpt_score"])
            self.assertIsNone(by_id["3"]["chunk_distance"])
            self.assertEqual(by_id["2"]["filter_reason"], "classifier_score")

    def test_target_closes_source_without_overshoot_and_failure_is_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            closed, written = [], []
            def source():
                try:
                    for i in range(20):
                        yield Document(id=str(i), text="testo", metadata=dict(source_shard="raw.parquet", source_row=i))
                finally:
                    closed.append(True)
            class Writer:
                write = staticmethod(written.append)
            with contextlib.redirect_stdout(io.StringIO()), Progress(tmp, 1) as progress:
                reason = filter_documents(source(), [], Writer(), progress, batch_size=8, target_docs=3)
            self.assertEqual(reason, "target_docs_reached")
            self.assertEqual(len(written), 3)
            self.assertEqual(progress.counts["input_documents"], 3)
            self.assertEqual(closed, [True])
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "model failed"):
                with Progress(tmp, 1):
                    raise RuntimeError("model failed")
            self.assertEqual(json.loads((Path(tmp) / "progress.json").read_text())["status"], "failed")

    def test_cli_defaults_to_full_split_with_user_cutoff_and_shared_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = parse_args(["--output", str(Path(tmp) / "new")])
            self.assertIsNone(args.max_input_docs)
            self.assertIsNone(args.target_docs)
            self.assertEqual(args.hq_min_score, .05)
            filters = dict(make_filters(args, dict(gpt_cut=-.1, chunk_cut=.1), FilterConfig(), set()))
            self.assertEqual(filters["hq_classifier"].classifier_checkpoint, args.classifier_checkpoint)
            self.assertEqual(filters["chunk"].encoder.model, "google/embeddinggemma-2")
            self.assertFalse(filters["hq_classifier"].local_files_only)
            self.assertFalse(filters["chunk"].local_files_only)
            args.local_files_only = True
            filters = dict(make_filters(args, dict(gpt_cut=-.1, chunk_cut=.1), FilterConfig(), set()))
            self.assertTrue(filters["hq_classifier"].local_files_only)
            self.assertTrue(filters["chunk"].local_files_only)
            for flag, value in [("--hq-min-score", "nan"), ("--progress-seconds", "0"), ("--inference-batch-size", "64")]:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_args(["--output", str(Path(tmp) / "new"), flag, value])


if __name__ == "__main__":
    unittest.main()
