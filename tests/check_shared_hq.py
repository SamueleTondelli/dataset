"""Explicit GPU smoke check of two heads on eight frozen feature-generation rows."""

import argparse
import json
from pathlib import Path

from datatrove.data import Document
import numpy as np
import pyarrow.parquet as pq
import torch

from pipelines.score_filters import HQPlusScoreFilter
from pipelines.score_hq_plus import ROOT, write_json, now


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,default=ROOT/'artifacts/seo-classifier/ffn-xlmr-hq-v1')
    parser.add_argument('--embeddings',type=Path,default=ROOT/'artifacts/seo-embeddings/xlmr-hq-labels-v1')
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    features=next(pq.ParquetFile(args.embeddings/'embeddings.parquet').iter_batches(batch_size=8))
    ids=features['sample_id'].to_pylist()
    source=json.loads((args.embeddings/'manifest.json').read_text())['source']['path']
    rows={}
    for batch in pq.ParquetFile(source).iter_batches(batch_size=256,columns=['sample_id','text']):
        for row in batch.to_pylist():
            if row['sample_id'] in ids: rows[row['sample_id']]=row
        if len(rows)==len(ids): break
    assert set(rows)==set(ids)
    values=features['embedding'].to_numpy(zero_copy_only=False)
    expected=np.stack(values)
    stage=HQPlusScoreFilter(min_score=0.,classifier_checkpoint=args.candidate/'model.pt',
                           device='cuda',batch_size=8,inference_batch_size=8,local_files_only=True)
    stage._load()
    encoder=stage._scorer[0]
    encode=encoder.embed
    checks=[]
    def checked(texts):
        vectors,lengths=encode(texts)
        actual=vectors.cpu().numpy()
        np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=.002)
        checks.append(float(np.max(np.abs(actual-expected))))
        return vectors,lengths
    encoder.embed=checked
    docs=[Document(id=key,text=rows[key]['text']) for key in ids]
    decisions=stage.filter_batch(docs)
    assert len(checks)==1
    actual_hq=np.array([doc.metadata['hq_plus_score'] for doc in docs])
    np.testing.assert_allclose(actual_hq,features['hq_plus_score'].to_numpy(),atol=.002,rtol=0)
    predictions={r['sample_id']:r for r in pq.read_table(args.candidate/'predictions.parquet',
        columns=['sample_id','p_good_text','prediction']).to_pylist()}
    actual_class=np.array([doc.metadata['classifier_score'] for doc in docs])
    expected_class=np.array([predictions[key]['p_good_text'] for key in ids])
    np.testing.assert_allclose(actual_class,expected_class,atol=.002,rtol=0)
    assert [doc.metadata['classifier_prediction'] for doc in docs]==[predictions[key]['prediction'] for key in ids]
    assert all(doc.text==rows[doc.id]['text'] for doc in docs)
    report=dict(status='passed',checked_at=now(),documents=len(ids),encoder_calls=len(checks),
        max_embedding_absolute_error=max(checks),max_hq_score_error=float(np.max(np.abs(actual_hq-features['hq_plus_score'].to_numpy()))),
        max_class_probability_error=float(np.max(np.abs(actual_class-expected_class))),
        classifier_predictions_match=True,source_text_preserved=True,decisions=decisions,
        scope='Direct filter inference only; no LocalPipelineExecutor or cleaner-subset dataset run',
        configuration=stage.configuration())
    write_json(args.candidate/'shared_inference_check.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
