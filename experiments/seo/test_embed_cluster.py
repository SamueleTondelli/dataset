from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.seo import embed_cluster as experiment


class SamplingTests(unittest.TestCase):
    def test_sampling_repeats_and_retains_exact_source_locations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for file_index in range(2):
                pq.write_table(pa.Table.from_pylist([
                    {"id": f"{file_index}-{i}", "text": f"Text {file_index}-{i}<EOS><BOS>tail", "url": "https://example.org"}
                    for i in range(6)
                ]), root / f"{file_index}.parquet", row_group_size=2)
            rows, files = experiment.sample_source(root, 8, "baseline", np.random.default_rng(42))
            repeated, _ = experiment.sample_source(root, 8, "baseline", np.random.default_rng(42))
            self.assertEqual(rows, repeated)
            self.assertEqual(len({row["sample_id"] for row in rows}), 8)
            self.assertEqual(len({row["source_file"] for row in rows}), 2)
            self.assertEqual(sum(file["rows"] for file in files), 12)
            for row in rows:
                original = pq.read_table(row["source_file"]).slice(row["source_row"], 1).to_pylist()[0]
                self.assertEqual(row["text"], original["text"])
                self.assertEqual(row["original_id"], original["id"])
                self.assertNotIn("<EOS>", row["embedding_text"])
                self.assertTrue(row["embedding_text"].endswith("tail"))
            with self.assertRaises(ValueError):
                experiment.sample_source(root, 13, "baseline", np.random.default_rng(42))


class TinyTokenizer:
    model_max_length = 8

    def encode(self, text, **kwargs):
        return [int(word) for word in text.split()]

    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))

    def __call__(self, texts, **kwargs):
        import torch
        rows = [self.encode(text) for text in texts]
        width = max(map(len, rows))
        return {
            "input_ids": torch.tensor([row + [0] * (width - len(row)) for row in rows]),
            "attention_mask": torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows]),
        }


class TinyModel:
    config = SimpleNamespace(hidden_size=2)

    def __call__(self, input_ids, attention_mask):
        import torch
        hidden = torch.stack(((input_ids == 1).float(), (input_ids == 2).float()), dim=-1)
        return SimpleNamespace(last_hidden_state=hidden)


class EmbeddingTests(unittest.TestCase):
    def test_separate_tokenizer_keeps_reference_chunks_and_projected_dimension(self):
        class EncoderTokenizer(TinyTokenizer):
            def encode(self, text, **kwargs):
                return [v for v in super().encode(text, **kwargs) for _ in range(2)]
        model = TinyModel()
        model.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=17, embedding_dim=2))
        vectors, chunks, tokens = experiment.embed_documents(
            ["1 1 1 2"], model, EncoderTokenizer(), device="cpu", batch_size=2,
            chunk_tokens=3, prefix="", chunk_tokenizer=TinyTokenizer(),
        )
        np.testing.assert_allclose(vectors, [[3 / np.sqrt(10), 1 / np.sqrt(10)]], atol=1e-6)
        np.testing.assert_array_equal(chunks, [2])
        np.testing.assert_array_equal(tokens, [4])

    def test_checkpoint_reuse_rejects_changed_inputs_and_corruption(self):
        table = pa.table({"sample_id": ["a", "b"], "embedding_text": ["1 1 2", "2"]})
        options = dict(device="cpu", batch_size=2, chunk_tokens=3, prefix="")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            a = experiment.embed_checkpointed(table, TinyModel(), TinyTokenizer(), folder, {"input": "fixed"}, **options)
            with patch.object(experiment, "embed_documents", side_effect=AssertionError("inference repeated")):
                b = experiment.embed_checkpointed(table, TinyModel(), TinyTokenizer(), folder, {"input": "fixed"}, **options)
            for left, right in zip(a, b):
                np.testing.assert_array_equal(left, right)
            with self.assertRaisesRegex(ValueError, "settings differ"):
                experiment.embed_checkpointed(table, TinyModel(), TinyTokenizer(), folder, {"input": "changed"}, **options)
            part = folder / "000000000.parquet"
            block = pq.read_table(part).set_column(0, "sample_id", pa.array(["changed", "b"]))
            pq.write_table(block, part)
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                experiment.embed_checkpointed(table, TinyModel(), TinyTokenizer(), folder, {"input": "fixed"}, **options)

    def test_document_tail_is_included_and_last_chunk_is_token_weighted(self):
        for batch_size in (1, 2):
            vectors, chunks, tokens = experiment.embed_documents(
                ["1 1 1 2", "2"], TinyModel(), TinyTokenizer(), device="cpu",
                batch_size=batch_size, chunk_tokens=3, prefix="",
            )
            np.testing.assert_allclose(vectors, [[3 / np.sqrt(10), 1 / np.sqrt(10)], [0, 1]], atol=1e-6)
            np.testing.assert_array_equal(chunks, [2, 1])
            np.testing.assert_array_equal(tokens, [4, 1])

    def test_context_overflow_fails_instead_of_truncating(self):
        tokenizer = TinyTokenizer()
        tokenizer.model_max_length = 2
        with self.assertRaisesRegex(ValueError, "context"):
            experiment.embed_documents(["1 1 2"], TinyModel(), tokenizer, device="cpu",
                                       batch_size=1, chunk_tokens=3, prefix="")

    def test_empty_text_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no tokens"):
            experiment.embed_documents([""], TinyModel(), TinyTokenizer(), device="cpu",
                                       batch_size=1, chunk_tokens=3, prefix="")


if __name__ == "__main__":
    unittest.main()
