import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from datatrove.data import Document
import pyarrow as pa
import pyarrow.parquet as pq

from pipelines import fineweb2 as baseline


def document(text="città", score=0.98, url="https://good.example/page"):
    return Document(text=text, id="test", metadata={"language_score": score, "url": url})


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.filter = baseline.BaselineFilter(
            baseline.FilterConfig(min_chars=5, max_chars=20, max_non_alphanumeric_ratio=0.2),
            {"blocked.example", "xn--caf-dma.example"},
        )

    def test_thresholds_unicode_and_domains(self):
        cases = [
            (document(), True),
            (document("a" * 20), True),
            (document("ciao!"), True),
            (document("ciao "), True),
            (document("ciao!!"), (False, "non_alphanumeric")),
            (document("ciao"), (False, "too_short")),
            (document("a" * 21), (False, "too_long")),
            (document(score=0.979), (False, "language_score")),
            (document(url="https://blocked.example/"), (False, "bad_domain")),
            (document(url="https://Sub.BLOCKED.example.:443/"), (False, "bad_domain")),
            (document(url="https://café.example/"), (False, "bad_domain")),
            (document(url="https://notblocked.example/"), True),
            (document(url="https://blocked.example.evil/"), True),
            (document(url=""), (False, "invalid_url")),
        ]
        for doc, expected in cases:
            with self.subTest(doc=doc):
                self.assertEqual(self.filter.filter(doc), expected)

    def test_invalid_scores_are_rejected(self):
        for score in (None, float("nan"), float("inf"), "0.99", True, -0.1, 1.1):
            with self.subTest(score=score):
                self.assertEqual(self.filter.filter(document(score=score)), (False, "invalid_language_score"))

    def test_config_validation(self):
        for config in (
            baseline.FilterConfig(min_chars=0),
            baseline.FilterConfig(min_chars=100, max_chars=99),
            baseline.FilterConfig(min_language_score=float("nan")),
            baseline.FilterConfig(max_non_alphanumeric_ratio=1.1),
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                config.validate()

    def test_blocklist_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                baseline.load_bad_domains(folder)
            (folder / "excluded.txt").write_text("# comment\nBLOCKED.example.\n\ncafé.example\n")
            (folder / "quarantine.txt").write_text("https://blocked.example/ # duplicate\n")
            domains, files = baseline.load_bad_domains(folder)
            self.assertEqual(domains, {"blocked.example", "xn--caf-dma.example"})
            self.assertEqual(len(files), 2)


class TargetTests(unittest.TestCase):
    def test_whole_documents_stop_without_reading_ahead_and_close_input(self):
        consumed = []
        closed = []

        def source():
            try:
                for i in range(4):
                    consumed.append(i)
                    yield document()
            finally:
                closed.append(True)

        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "summary.json"
            self.assertEqual(len(list(baseline.CharacterTarget(7, summary)(source()))), 2)
            self.assertEqual(consumed, [0, 1])
            self.assertEqual(closed, [True])
            self.assertEqual(json.loads(summary.read_text()), {
                "documents": 2, "characters": 10, "target_chars": 7, "target_reached": True,
            })

    def test_empty_input_reports_unmet_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "summary.json"
            self.assertEqual(list(baseline.CharacterTarget(7, summary)(iter(()))), [])
            self.assertFalse(json.loads(summary.read_text())["target_reached"])


class PipelineTests(unittest.TestCase):
    def test_interleaving_seeded_row_groups_and_exact_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a", "b"):
                pq.write_table(pa.table({"id": [f"{name}{i}" for i in range(12)],
                                         "text": [f"text {i}" for i in range(12)]}),
                               root / f"{name}.parquet", row_group_size=3)
            def read():
                reader = baseline.InterleavedParquetReader(str(root), sampling_seed=42, batch_size=2)
                return list(reader.read_files_shard(["a.parquet", "b.parquet"]))
            a, b = read(), read()
            self.assertEqual([d.id for d in a], [d.id for d in b])
            self.assertEqual(len({d.id for d in a}), 24)
            self.assertEqual([d.metadata['source_shard'] for d in a[:4]],
                             ['a.parquet', 'a.parquet', 'b.parquet', 'b.parquet'])
            for doc in a:
                original = pq.read_table(root / doc.metadata['source_shard']).slice(doc.metadata['source_row'], 1).to_pylist()[0]
                self.assertEqual(doc.id, original['id'])
                self.assertEqual(doc.text, original['text'])
            limited = baseline.InterleavedParquetReader(str(root), sampling_seed=42, batch_size=2, limit=5)
            self.assertEqual(len(list(limited.read_files_shard(['a.parquet', 'b.parquet']))), 5)

    def test_source_selection_excludes_old_partition_without_mutating_inputs(self):
        source = {'files': ['000_a.parquet'] + [f'001_{i}.parquet' for i in range(20)]}
        a = baseline.select_source_files(source, 42, 8, ['000_'])
        self.assertEqual(a, baseline.select_source_files(source, 42, 8, ['000_']))
        self.assertEqual(len(set(a['files'])), 8)
        self.assertFalse(any(p.startswith('000_') for p in a['files']))
        self.assertEqual(len(source['files']), 21)
        with self.assertRaises(ValueError): baseline.select_source_files(source, None, 8)
        with self.assertRaises(ValueError): baseline.select_source_files(source, 42, 22)

    def test_real_executor_parquet_writer_manifest_and_repeatability(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            domains = root / "domains"
            domains.mkdir()
            (domains / "excluded.txt").write_text("blocked.example\n")
            rows = [
                document("a" * 499),
                document("a" * 500, score=0.97),
                document("a" * 500, url="https://sub.blocked.example/"),
                document("!" * 500),
                document("a" * 50_001),
                document("città " * 100),
                document("è" * 500),
                document("z" * 500),
            ]
            pq.write_table(pa.Table.from_pylist([
                {"id": str(i), "text": doc.text, **doc.metadata, "dump": "test-dump",
                 "optional_value": 42 if i == 6 else None}
                for i, doc in enumerate(rows)
            ]), root / "source.parquet")
            source = {
                "dataset": baseline.DATASET, "config": baseline.CONFIG, "split": "train",
                "revision": "test-revision", "folder": str(root), "files": ["source.parquet"],
            }
            outputs = []
            for name, target, expected_status in (
                ("run-a", 1000, "completed"),
                ("run-b", 1000, "completed"),
                ("run-interleaved", 1000, "completed"),
                ("run-short", 2000, "input_exhausted"),
            ):
                output = root / name
                with patch.object(baseline, "resolve_source", return_value=source):
                    baseline.main([
                        "--target-chars", str(target), "--output", str(output),
                        "--bad-domains-dir", str(domains),
                        *(["--sampling-seed", "42"] if name == "run-interleaved" else []),
                    ])
                manifest = json.loads((output / "manifest.json").read_text())
                self.assertEqual(manifest["status"], expected_status)
                records = []
                for path in sorted((output / "data").glob("*.parquet")):
                    records.extend(pq.read_table(path).to_pylist())
                    self.assertEqual(pq.read_metadata(path).row_group(0).column(0).compression, "ZSTD")
                self.assertEqual(manifest["result"]["characters"], sum(len(row["text"]) for row in records))
                self.assertEqual([row["id"] for row in records], ["5", "6"] if target == 1000 else ["5", "6", "7"])
                self.assertTrue(all(row["dump"] == "test-dump" for row in records))
                self.assertIsNone(records[0]["optional_value"])
                self.assertEqual(records[1]["optional_value"], 42)
                if name == "run-interleaved":
                    self.assertEqual(records[0]["source_shard"], "source.parquet")
                    self.assertEqual([r["source_row"] for r in records], [5, 6])
                roundtrip = list(baseline.ParquetReader(str(output / "data"))())
                self.assertEqual([doc.id for doc in roundtrip], [row["id"] for row in records])
                self.assertEqual(roundtrip[1].metadata["optional_value"], 42)
                self.assertTrue(all(Path(item["path"]).suffix == ".parquet" for item in manifest["outputs"]))
                for relative, digest in manifest["input_checksums"].items():
                    self.assertEqual(baseline.sha256(output / relative), digest)
                for item in manifest["outputs"]:
                    self.assertEqual(baseline.sha256(output / item["path"]), item["sha256"])
                self.assertTrue((output / "logs/stats.json").is_file())
                outputs.append(records)
            self.assertEqual(outputs[0], outputs[1])
            with patch.object(baseline, "resolve_source") as resolve, self.assertRaises(SystemExit):
                baseline.main(["--output", str(root / "run-a"), "--bad-domains-dir", str(domains)])
            resolve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
