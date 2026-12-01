from collections import Counter
import json
import math
from pathlib import Path
import tempfile
import unittest

from datatrove.data import Document
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from experiments.seo.train_classifier import load_model
from pipelines.filter_fineweb2 import ASSETS, ROOT, parse_args, validate_models
from pipelines.fineweb2 import load_bad_domains, sha256
from pipelines.hq_plus import embedding_metadata
from pipelines.score_filters import GPTScoreFilter


class PortableAssetChecks(unittest.TestCase):
    def test_bundle_checksums_and_text_only_corpora(self):
        bundle = json.loads((ASSETS / "bundle.json").read_text())
        for relative, expected in bundle["files"].items():
            path = ROOT / relative
            self.assertTrue(path.resolve().is_relative_to(ROOT))
            self.assertFalse(path.is_symlink())
            self.assertEqual(path.stat().st_size, expected["bytes"])
            self.assertEqual(sha256(path), expected["sha256"])
        data = ROOT / "datasets/quality_filter"
        manifest = json.loads((data / "manifest.json").read_text())
        self.assertEqual(len(list(data.rglob("*.parquet"))), 3)
        for relative, checksum in manifest["outputs"].items():
            path = data / relative
            self.assertEqual(sha256(path), checksum)
            schema = pq.read_schema(path)
            self.assertIn("text", schema.names)
            self.assertIn("label", schema.names)
            self.assertFalse(any("embedding" in field.name or field.name in ("ids", "tokens") for field in schema))
            self.assertFalse(any(pa.types.is_fixed_size_list(field.type) for field in schema))
        labels = pq.read_table(data / "classifier/documents.parquet", columns=["doc_id", "sample_id", "classifier_split", "text"])
        self.assertEqual(len(labels), 13176)
        self.assertEqual(len(set(labels["doc_id"].to_pylist())), len(labels))
        self.assertEqual(dict(Counter(labels["classifier_split"].to_pylist())), manifest["classifier"]["partitions"])
        self.assertTrue(all(isinstance(text, str) and text.strip() for text in labels["text"].to_pylist()))
        training = pq.read_table(data / "gpt/training_documents.parquet", columns=["split_group", "classifier_split"])
        evaluation = pq.read_table(data / "gpt/evaluation_documents.parquet", columns=["split_group", "classifier_split"])
        self.assertEqual(len(training), 4552)
        self.assertEqual(len(evaluation), 4960)
        self.assertEqual(set(training["classifier_split"].to_pylist()), {"train"})
        self.assertTrue(set(training["split_group"].to_pylist()).isdisjoint(evaluation["split_group"].to_pylist()))

    def test_defaults_load_selected_weights_and_tokenizer_from_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = parse_args(["--output", str(Path(tmp) / "new")])
            for path in [args.classifier_checkpoint, args.gpt_model_dir, args.policy_manifest, args.bad_domains_dir]:
                self.assertTrue(path.is_relative_to(ASSETS))
            policy, _, _ = validate_models(args)
            domains, _ = load_bad_domains(args.bad_domains_dir)
            self.assertTrue(domains)
            model, saved = load_model(args.classifier_checkpoint, "cpu", embedding_metadata())
            self.assertEqual(saved["embedding_model"], embedding_metadata())
            self.assertTrue(torch.isfinite(model(torch.zeros(1, 768))).all())
            scorer = GPTScoreFilter(args.gpt_model_dir, max_score=policy["gpt_cut"], device="cpu")
            doc = Document(id="portable", text="Questo è un testo italiano per verificare il caricamento dei modelli.")
            scorer.filter_batch([doc])
            self.assertTrue(math.isfinite(doc.metadata["gpt_score"]))


if __name__ == "__main__":
    unittest.main()
