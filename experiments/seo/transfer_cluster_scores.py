"""Fresh-domain test of an exploratory robust-margin transfer rule."""

import argparse
from collections import defaultdict,Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from audit_cluster_scores import (CLUSTERS,DECISIONS,VECTORS,PREDICTIONS,LABELS,
                                 excerpt,save,apply_rule,confusion)
from embed_cluster import file_hash


def prepare(root):
    output=root/'fresh_transfer';output.mkdir(exist_ok=False)
    initial=pq.read_table(root/'scores.parquet').to_pylist()
    old_rule=json.loads((root/'frozen_rule.json').read_text())['selected']
    if old_rule['feature']!='good_word_margin':raise ValueError('This follow-up transfers the selected margin rule only')
    scales={}
    for cluster in [139,148]:
        x=np.array([r['good_word_margin'] for r in initial if r['cluster']==cluster and r['phase']=='discovery'])
        median=float(np.median(x));scale=float(1.4826*np.median(abs(x-median)))
        if scale<=0:raise ValueError('Degenerate robust scale')
        scales[cluster]={'median':median,'mad_scale':scale,'discovery_documents':len(x)}
    loan_cut=-old_rule['risk_cutoff']
    z_cut=(loan_cut-scales[139]['median'])/scales[139]['mad_scale']
    transferred_cut=scales[148]['median']+z_cut*scales[148]['mad_scale']
    pred=pq.read_table(PREDICTIONS).to_pylist();lookup={r['sample_id']:r for r in pred}
    fit_groups={r['split_group'] for r in pred if r['classifier_split'] in ['train','validation']}
    used_groups={r['split_group'] for r in initial};used={r['sample_id'] for r in initial}
    seen_ids={key for event in json.loads(pq.read_table(LABELS).schema.metadata[b'review_state'])['decisions'] for key in event.get('reviewed_ids',[])}
    seen_samples={r['sample_id'] for r in pred if r['doc_id'] in seen_ids}
    for path in [Path('artifacts/seo-embeddings/joint-100k-labels/review_documents.parquet'),
                 Path('artifacts/seo-embeddings/gemma2-10k-labels/review_documents.parquet'),
                 Path('artifacts/seo-filtering/ffn-gemma2-v1-report/changed_decision_samples.parquet')]:
        seen_samples.update(pq.read_table(path,columns=['sample_id'])['sample_id'].to_pylist())
    groups=defaultdict(list)
    for r in pq.read_table(CLUSTERS/'assignments.parquet').to_pylist():
        key=r['sample_id'];group=lookup[key]['split_group']
        if r['cluster']==148 and key not in used|seen_samples and group not in used_groups|fit_groups:
            groups[group].append(key)
    rng=np.random.default_rng(2026110201)
    chosen_domains=rng.choice(sorted(groups),min(40,len(groups)),replace=False)
    chosen=[str(rng.choice(groups[d])) for d in chosen_domains]
    decisions={r['sample_id']:r for r in pq.read_table(DECISIONS).to_pylist()}
    source=pq.read_table(VECTORS,columns=['sample_id','original_id','url','text','subset'])
    positions={key:i for i,key in enumerate(source['sample_id'].to_pylist())}
    texts=source.take(pa.array([positions[key] for key in chosen])).to_pylist()
    documents=[];scores=[]
    for i,row in enumerate(texts):
        key=row['sample_id'];d=decisions[key];p=lookup[key]
        margin=d['logit_good_text']-d['logit_word_salad']
        documents.append(row|{'review_id':i,'cluster':148,'display_excerpt':excerpt(row['text'])})
        scores.append({'review_id':i,'sample_id':key,'split_group':p['split_group'],'classifier_split':p['classifier_split'],
                       'p_good':d['p_good_text'],'good_word_margin':margin,
                       'absolute_flag':margin<loan_cut,'normalized_flag':margin<transferred_cut,
                       'selection_probability':len(chosen_domains)/len(groups)/len(groups[p['split_group']])})
    pq.write_table(pa.Table.from_pylist(documents),output/'review_documents.parquet',compression='zstd')
    pq.write_table(pa.Table.from_pylist(scores),output/'scores.parquet',compression='zstd')
    protocol={'status':'awaiting_blind_review','created_at':datetime.now(timezone.utc).isoformat(),
              'design':'Exploratory follow-up conceived after initial audit results; its frozen normalization rule is evaluated on fresh, unreviewed target-cluster documents, not the initial confirmation labels.',
              'normalization':'z=(good_word_margin-discovery_median)/(1.4826*discovery_MAD); no writing labels enter per-cluster centering/scaling.',
              'loan_rule':old_rule,'scales':scales,'z_cutoff':z_cut,'absolute_loan_cutoff':loan_cut,
              'transferred_raw_margin_cutoff':transferred_cut,
              'sampling':{'seed':2026110201,'eligible_documents':sum(map(len,groups.values())),
                          'eligible_domains':len(groups),'sampled_domains':len(chosen_domains),
                          'method':'Uniform domains, then one uniform document per domain. Exclude all initial-audit domains, model-fitting/validation domains, and previously inspected individual IDs.'},
              'input_checksums':{str(p):file_hash(p) for p in [root/'scores.parquet',root/'frozen_rule.json',PREDICTIONS,DECISIONS,CLUSTERS/'assignments.parquet',LABELS]},
              'output_checksums':{p.name:file_hash(p) for p in output.iterdir() if p.is_file()}}
    save(output/'protocol.json',protocol);shutil.copyfile(__file__,output/Path(__file__).name)
    print(json.dumps({k:protocol[k] for k in ['z_cutoff','absolute_loan_cutoff','transferred_raw_margin_cutoff','sampling']},indent=2))


def evaluate(root):
    output=root/'fresh_transfer';protocol=json.loads((output/'protocol.json').read_text())
    if protocol['status']!='awaiting_blind_review':raise ValueError('Evaluate the frozen fresh test once')
    for name,digest in protocol['input_checksums'].items():
        if file_hash(name)!=digest:raise ValueError('Transfer input changed')
    for name,digest in protocol['output_checksums'].items():
        if file_hash(output/name)!=digest:raise ValueError('Transfer scores/documents changed')
    annotations=pq.read_table(output/'writing_audit.parquet').to_pylist()
    lookup={r['review_id']:r for r in annotations}
    scores=pq.read_table(output/'scores.parquet').to_pylist()
    assert len(scores)==len(lookup)==len(annotations)
    docs={r['review_id']:r for r in pq.read_table(output/'review_documents.parquet').to_pylist()}
    rows=[r|lookup[r['review_id']]|{'url':docs[r['review_id']]['url'],'doc_id':docs[r['review_id']]['original_id']} for r in scores]
    binary=[r for r in rows if r['writing'] in ['coherent','word_salad']]
    result={'absolute':confusion(binary,[r['absolute_flag'] for r in binary]),
            'robust_normalized':confusion(binary,[r['normalized_flag'] for r in binary]),
            'counts':dict(Counter(r['writing'] for r in rows)),
            'audit_sha256':file_hash(output/'writing_audit.parquet')}
    pq.write_table(pa.Table.from_pylist(rows),output/'audited_scores.parquet',compression='zstd')
    save(output/'evaluation.json',result)
    protocol.update(status='completed',finished_at=datetime.now(timezone.utc).isoformat(),evaluation=result,
                    outputs={p.name:file_hash(p) for p in output.iterdir() if p.is_file() and p.name!='protocol.json'})
    save(output/'protocol.json',protocol)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','evaluate']);parser.add_argument('--root',type=Path,required=True);args=parser.parse_args()
    if args.action=='prepare':prepare(args.root)
    else:evaluate(args.root)
