import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from datatrove.data import Document
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from pipelines.hq_plus import embedding_metadata, mean_pool
from pipelines.score_filters import HQPlusScoreFilter
from pipelines.filter_fw2_100k import make_filters, output_schema


class Encoder:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        values = {"good": [2., 2.], "bad class": [2., -2.], "low HQ": [-2., 2.]}
        return torch.tensor([values[text] for text in texts]), np.array([600] * len(texts))


class HQHead:
    def __call__(self, vectors):
        return vectors[:, 0]


class ClassHead:
    def __call__(self, vectors):
        value = vectors[:, 1]
        return torch.stack([-value, torch.zeros_like(value), value], -1)


class HQFilterChecks(unittest.TestCase):
    def test_both_heads_share_one_encode_per_batch_and_reject_independently(self):
        encoder = Encoder()
        stage = HQPlusScoreFilter(min_score=.5, classifier_checkpoint="unused", inference_batch_size=2)
        stage._scorer = encoder, HQHead(), ClassHead()
        docs = [Document(text=text, id=str(i)) for i,text in enumerate(["good", "bad class", "low HQ"])]
        result = stage.filter_batch(docs)
        self.assertEqual(encoder.calls, [["good", "bad class"], ["low HQ"]])
        self.assertEqual(result, [True, (False, "classifier_score"), (False, "hq_plus_score")])
        self.assertEqual([doc.text for doc in docs], ["good", "bad class", "low HQ"])
        self.assertAlmostEqual(docs[0].metadata["hq_plus_score"], float(torch.sigmoid(torch.tensor(2.))))
        self.assertEqual(docs[0].metadata["hq_plus_logit"], 2.)
        self.assertTrue(docs[0].metadata["hq_truncated"])
        self.assertEqual(docs[0].metadata["hq_scored_tokens"], 512)
        self.assertEqual(docs[1].metadata["classifier_prediction"], "word_salad")
        self.assertFalse(any("embedding" in key for doc in docs for key in doc.metadata))

    def test_standalone_hq_and_nonfinite_rejection(self):
        stage = HQPlusScoreFilter(min_score=.5)
        stage._scorer = Encoder(), HQHead(), None
        self.assertEqual(stage.filter_batch([Document(text="good",id="1")]), [True])
        stage._scorer = Encoder(), lambda vectors: torch.tensor([float("nan")]), None
        self.assertEqual(stage.filter_batch([Document(text="good",id="1")]), [(False,"invalid_hq_plus_score")])
        self.assertEqual(stage.filter_batch([]), [])

    def test_feature_mismatch_fails_before_encoder_load(self):
        meta = embedding_metadata() | {"max_length": 1024}
        with patch("experiments.seo.train_classifier.load_model",return_value=(None,{"embedding_model":meta,"input_dim":768})), \
             patch("pipelines.hq_plus.XLMREncoder") as encoder:
            stage = HQPlusScoreFilter(min_score=.5,classifier_checkpoint="unused")
            with self.assertRaisesRegex(ValueError,"max_length"):
                stage.filter_batch([Document(text="good",id="1")])
            encoder.assert_not_called()

    def test_mean_pool_ignores_padding_without_normalizing(self):
        hidden = torch.tensor([[[1.,2.],[3.,4.],[1000.,1000.]]])
        mask = torch.tensor([[1,1,0]])
        torch.testing.assert_close(mean_pool(hidden,mask),torch.tensor([[2.,3.]]))

    def test_invalid_thresholds(self):
        for threshold in [-.1,1.1,float("nan"),True]:
            with self.assertRaises(ValueError):
                HQPlusScoreFilter(min_score=threshold)

    def test_pipeline_selects_one_joint_stage_only_when_requested(self):
        args=SimpleNamespace(device='cpu',batch_size=8,inference_batch_size=32,
            classifier_checkpoint=Path('gemma.pt'),hq_shared_classifier=None,hq_min_score=None,gpt_model_dir=Path('gpt'))
        policy=dict(gpt_cut=-.1,chunk_cut=.1)
        self.assertEqual([type(x).__name__ for x in make_filters(args,policy,lambda path:None)],
                         ['ClassifierScoreFilter','GPTScoreFilter','ChunkScoreFilter'])
        args.hq_min_score=.7
        self.assertEqual([type(x).__name__ for x in make_filters(args,policy,lambda path:None)],
                         ['ClassifierScoreFilter','HQPlusScoreFilter','GPTScoreFilter','ChunkScoreFilter'])
        args.hq_shared_classifier=Path('xlmr.pt')
        stages=make_filters(args,policy,lambda path:None)
        self.assertEqual([type(x).__name__ for x in stages],['HQPlusScoreFilter','GPTScoreFilter','ChunkScoreFilter'])
        self.assertEqual(stages[0].inference_batch_size,8)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'source.parquet'
            pq.write_table(pa.table(dict(sample_id=['1'],text=['hello'])),path)
            self.assertNotIn('hq_plus_score',output_schema(path).names)
            schema=output_schema(path,hq_plus=True)
            self.assertEqual(schema.field('hq_truncated').type,pa.bool_())
            self.assertEqual(schema.field('hq_plus_logit').type,pa.float64())


if __name__ == "__main__":
    unittest.main()
