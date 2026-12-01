import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from pipelines.score_hq_plus import ENCODER, ENCODER_REVISION, ROOT, run, tokenize_batch


class TokenizationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.tokenizer = AutoTokenizer.from_pretrained(
                ENCODER, revision=ENCODER_REVISION,
                cache_dir=str(ROOT / "artifacts/.cache/huggingface/hub"), local_files_only=True)
        except OSError as error:
            raise unittest.SkipTest(f"Pinned tokenizer not cached: {error}")

    def test_prefix_and_full_counts_match_original_scoring(self):
        ids = self.tokenizer("credito italiano ", add_special_tokens=False)["input_ids"]
        texts = ["Un testo breve con accenti: perché è così."]
        texts += [self.tokenizer.decode((ids * 600)[:size]) for size in [509, 510, 511, 1800]]
        rows, lengths = tokenize_batch(self.tokenizer, texts)
        original = self.tokenizer(texts, truncation=False, padding=False, verbose=False)["input_ids"]
        expected = [x if len(x) <= 512 else x[:511] + [self.tokenizer.eos_token_id] for x in original]
        self.assertEqual(rows, expected)
        self.assertEqual(lengths.tolist(), list(map(len, original)))
        self.assertTrue(all(len(x) <= 512 for x in rows))

    def test_run_tokenizes_only_small_batches_and_preserves_rows(self):
        class Encoder(torch.nn.Module):
            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1).expand(-1, -1, 768))

        class Classifier(torch.nn.Module):
            def load_state_dict(self, state):
                pass

            def forward(self, values):
                return values.mean(-1) / 1000

        class CountingTokenizer:
            def __init__(self, tokenizer):
                self.tokenizer = tokenizer
                self.sizes = []

            def __getattr__(self, name):
                return getattr(self.tokenizer, name)

            def __call__(self, texts, **kwargs):
                self.sizes.append(len(texts))
                return self.tokenizer(texts, **kwargs)

        tokenizer = CountingTokenizer(self.tokenizer)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / "source.parquet"
            texts = [f"Documento {i}. " + "Un prestito e una spiegazione coerente. " * (150 if i % 3 else 2)
                     for i in range(19)]
            pq.write_table(pa.table(dict(sample_id=list(map(str, range(19))), text=texts)), source)
            output = folder / "output"
            output.mkdir()
            weights = folder / "weights.pt"
            torch.save({}, weights)
            args = SimpleNamespace(output=output, source=[source], sample_size=19, seed=42,
                                   batch_size=4, device="cpu", label="test")
            with patch("pipelines.score_hq_plus.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                 patch("pipelines.score_hq_plus.AutoModel.from_pretrained", return_value=Encoder()), \
                 patch("pipelines.score_hq_plus.BinaryClassifier", Classifier), \
                 patch("pipelines.score_hq_plus.hf_hub_download", return_value=str(weights)), \
                 patch("pipelines.score_hq_plus.distribution", return_value={}), \
                 contextlib.redirect_stdout(io.StringIO()):
                run(args, {"classifier": {}})
            self.assertEqual(tokenizer.sizes, [2, 4, 4, 4, 4, 3])
            table = pq.read_table(output / "scores.parquet")
            order = random.Random(42).sample(range(19), 19)
            self.assertEqual(table["sample_id"].to_pylist(), [str(i) for i in order])
            self.assertEqual(table["text"].to_pylist(), [texts[i] for i in order])
            lengths = [len(self.tokenizer(texts[i], verbose=False)["input_ids"]) for i in order]
            self.assertEqual(table["hq_input_tokens"].to_pylist(), lengths)
            self.assertEqual(table["hq_scored_tokens"].to_pylist(), [min(n, 512) for n in lengths])
            metadata = json.loads((output / "manifest.json").read_text())
            self.assertEqual(metadata["truncated_documents"], sum(n > 512 for n in lengths))
            self.assertEqual(metadata["status"], "completed")


if __name__ == "__main__":
    unittest.main()
