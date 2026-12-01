"""Compare the frozen Gemma and XLM-R heads on identical annotated partitions."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.seo.train_classifier import CLASSES, metrics
from pipelines.score_hq_plus import ROOT, checksum, write_json, now


def scores_from_confusions(cm):
    cm = np.asarray(cm,dtype=float)
    diagonal = np.diagonal(cm,axis1=-2,axis2=-1)
    support = cm.sum(-1)
    predicted = cm.sum(-2)
    recall = np.divide(diagonal,support,out=np.zeros_like(diagonal),where=support>0)
    f1 = np.divide(2*diagonal,support+predicted,out=np.zeros_like(diagonal),where=(support+predicted)>0)
    return np.column_stack([f1.mean(-1),recall[...,0],recall[...,1]])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,default=ROOT / "artifacts/seo-classifier/ffn-gemma2-v2")
    parser.add_argument("--candidate",type=Path,default=ROOT / "artifacts/seo-classifier/ffn-xlmr-hq-v1")
    args=parser.parse_args()
    base=json.loads((args.baseline / "manifest.json").read_text())
    candidate=json.loads((args.candidate / "manifest.json").read_text())
    assert base['status']==candidate['status']=='completed'
    for key in ['labeled','counts','splits','available_labels','reserved_labeled']:
        assert base['data'][key]==candidate['data'][key],f'Different training data: {key}'
    reference={r['sample_id']:r for r in pq.read_table(args.baseline / 'predictions.parquet').to_pylist()}
    new=pq.read_table(args.candidate / 'predictions.parquet').to_pylist()
    assert len(new)==13176 and len({r['sample_id'] for r in new})==len(new)
    for row in new:
        old=reference[row['sample_id']]
        for key in ['doc_id','label','split_group','split','source','classifier_split']:
            assert old[key]==row[key],f'Paired row differs: {row["sample_id"]} {key}'
    test=[r for r in new if r['classifier_split']=='test']
    y=np.array([CLASSES.index(r['label']) for r in test])
    old_p=np.array([[reference[r['sample_id']]['p_'+c] for c in CLASSES] for r in test],dtype=np.float32)
    new_p=np.array([[r['p_'+c] for c in CLASSES] for r in test],dtype=np.float32)
    old_result,new_result=metrics(y,old_p),metrics(y,new_p)
    assert abs(old_result['macro_f1']-base['evaluation']['runs'][0]['test']['macro_f1'])<1e-12
    assert abs(new_result['macro_f1']-candidate['evaluation']['runs'][0]['test']['macro_f1'])<1e-12
    policy=json.loads(Path(candidate['parameters']['embeddings']).with_name('manifest.json').read_text())['comparison_policy']
    losses=dict(macro_f1=old_result['macro_f1']-new_result['macro_f1'],
        word_salad_recall=old_result['classes']['word_salad']['recall']-new_result['classes']['word_salad']['recall'],
        legible_bad_recall=old_result['classes']['legible_bad']['recall']-new_result['classes']['legible_bad']['recall'])
    margins=dict(macro_f1=policy['max_macro_f1_loss'],word_salad_recall=policy['max_word_salad_recall_loss'],legible_bad_recall=policy['max_legible_bad_recall_loss'])
    failed=[k for k in losses if losses[k]>margins[k]]
    groups=sorted({r['split_group'] for r in test}); lookup={g:i for i,g in enumerate(groups)}
    cms=[]
    for p in [old_p,new_p]:
        cm=np.zeros((len(groups),3,3),dtype=np.int64)
        np.add.at(cm,([lookup[r['split_group']] for r in test],y,p.argmax(-1)),1)
        cms.append(cm)
    rng=np.random.default_rng(20261110)
    weights=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2000)
    boot=[scores_from_confusions((weights@cm.reshape(len(groups),9)).reshape(-1,3,3)) for cm in cms]
    delta=boot[1]-boot[0]
    intervals={key:np.quantile(delta[:,i],[.025,.975]).tolist() for i,key in enumerate(losses)}
    paired=[]
    for row,old_prob,new_prob in zip(test,old_p,new_p):
        paired.append(dict(sample_id=row['sample_id'],split_group=row['split_group'],label=row['label'],source=row['source'],
            gemma_prediction=CLASSES[int(old_prob.argmax())],xlmr_prediction=CLASSES[int(new_prob.argmax())],
            gemma_p_good=float(old_prob[2]),xlmr_p_good=float(new_prob[2])))
    pq.write_table(pa.Table.from_pylist(paired),args.candidate / 'paired_test.parquet')
    reserved=[r for r in new if r['classifier_split']=='reserved_evaluation']
    def reserved_metrics(old):
        p=np.array([[(reference[r['sample_id']] if old else r)['p_'+c] for c in CLASSES] for r in reserved],dtype=np.float32)
        return metrics(np.array([CLASSES.index(r['label']) for r in reserved]),p)
    report=dict(created_at=now(),command=sys.argv,comparison='Identical frozen labels and exact domain partitions; prefix XLM-R replaces full-document Gemma features',
        baseline=old_result,candidate=new_result,predeclared_margins=margins,point_losses=losses,failed_margins=failed,
        recommendation='keep_gemma' if failed else 'share_xlmr',
        paired_domain_bootstrap=dict(seed=20261110,replicates=2000,domains=len(groups),new_minus_old_95pct=intervals,
            scope='Conditional on this annotated benchmark; domain resampling does not establish campaign independence or gold-label validity'),
        baseline_training_seed_mean=base['evaluation']['test_macro_f1_mean'],candidate_training_seed_mean=candidate['evaluation']['test_macro_f1_mean'],
        candidate_training_seed_std=candidate['evaluation']['test_macro_f1_std'],
        reserved_labeled_domains=dict(documents=len(reserved),baseline=reserved_metrics(True),candidate=reserved_metrics(False),scope='Diagnostic only, not used for model/configuration selection'),
        test_by_source=dict(baseline=base['evaluation']['runs'][0]['test_by_source'],candidate=candidate['evaluation']['runs'][0]['test_by_source']),
        input_checksums={str(p.resolve()):checksum(p) for p in [args.baseline / 'predictions.parquet',args.candidate / 'predictions.parquet',Path(__file__)]},
        validation='Exact training/validation/test IDs, classes, domains, sources, splits/counts and reserved status match; metrics recomputed from saved paired predictions; no cleaner-subset pipeline launched')
    write_json(args.candidate / 'comparison.json',report)
    print(json.dumps({k:report[k] for k in ['baseline','candidate','point_losses','failed_margins','recommendation','paired_domain_bootstrap','baseline_training_seed_mean','candidate_training_seed_mean']},indent=2))


if __name__=='__main__':
    main()
