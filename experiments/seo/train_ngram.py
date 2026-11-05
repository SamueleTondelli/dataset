"""Paired SentencePiece/KenLM models for good text versus word salad."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata

import kenlm
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'artifacts/seo-labeling/joint-100k'
REFERENCE=ROOT/'artifacts/seo-classifier/ffn-gemma2-v1'
AUDIT=ROOT/'artifacts/seo-filtering/gemma2-cluster-distributions-v1'
DECISIONS=ROOT/'artifacts/seo-filtering/ffn-gemma2-v1-100k/decisions.parquet'
DEFAULT=ROOT/'artifacts/seo-classifier/ngram-sentencepiece-v1'
CORPORA=('good_gold','salad_gold','good_augmented','salad_augmented')
PAIRS={'gold_balanced':('good_gold','salad_gold'),
       'gold_large_good':('good_augmented','salad_gold'),
       'augmented_balanced':('good_augmented','salad_augmented')}


def file_hash(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def write(path,rows):pq.write_table(pa.Table.from_pylist(rows),path,compression='zstd')


def normalize(text):return ' '.join(unicodedata.normalize('NFKC',text).lower().split())


def split_domain(domain,reference,seed=42):
    fold=int.from_bytes(hashlib.sha256(f'{seed}:{domain}'.encode()).digest()[:8],'big')%5
    return reference.get(domain,'test' if fold==0 else 'validation' if fold==1 else 'train')


def sketch(text,k=64):
    words=re.findall(r'\w+',text)
    shingles={' '.join(words[i:i+5]) for i in range(max(1,len(words)-4))}
    return sorted({int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),'big') for s in shingles})[:k]


def sketch_jaccard(a,b,k=64):
    sample=set(sorted(set(a)|set(b))[:k])
    return len(sample&set(a)&set(b))/len(sample) if sample else 1.


def exclude_copies(training,heldout,k=64,threshold=.8):
    """Conservative held-out normalized-text and bottom-k 5-word-shingle check."""
    exact={};inverted=defaultdict(list); sketches=[]
    for i,r in enumerate(heldout):
        exact.setdefault(r['text_sha256'],i)
        s=sketch(r['normalized_text'],k);sketches.append(s)
        for h in s:inverted[h].append(i)
    clean=[];removed=[]
    for r in training:
        match=exact.get(r['text_sha256']);similarity=1.;reason='normalized_exact'
        if match is None:
            s=sketch(r['normalized_text'],k);counts=Counter(i for h in s for i in inverted.get(h,[]))
            # J>=.8 needs many shared sketch entries; 16 is a loose candidate gate.
            candidates=[i for i,n in counts.items() if n>=min(16,len(s))]
            similarity=0.;reason='bottom64_shingle_jaccard'
            for i in candidates:
                score=sketch_jaccard(s,sketches[i],k)
                if score>=threshold and score>similarity:similarity=score;match=i
        if match is not None:
            removed.append({'sample_id':r['sample_id'],'label':r['label'],'label_origin':r['label_origin'],
                'heldout_sample_id':heldout[match]['sample_id'],'reason':reason,'similarity':similarity})
        else:clean.append(r)
    return clean,removed


def balanced_order(rows,seed):
    groups=defaultdict(list)
    for r in rows:groups[r['split_group']].append(r)
    rng=random.Random(seed);keys=sorted(groups);rng.shuffle(keys)
    for key in keys:
        groups[key].sort(key=lambda r:r['sample_id']);rng.shuffle(groups[key])
    ordered=[]
    for i in range(max(map(len,groups.values()),default=0)):
        for key in keys:
            if i<len(groups[key]):ordered.append(groups[key][i])
    return ordered


def byte_budget(rows,target):
    selected=[];total=0
    for r in rows:
        if total>=target:break
        selected.append(r);total+=len(r['normalized_text'].encode())
    return selected


def prepare(output):
    if (output/'manifest.json').exists():
        previous=json.loads((output/'manifest.json').read_text())
        if previous['status']!='preparing':raise ValueError('Existing prepared run; use a new output directory')
        for v in previous['inputs'].values():assert file_hash(v['path'])==v['sha256']
    output.mkdir(parents=True,exist_ok=True);(output/'inputs').mkdir(exist_ok=True)
    paths={'labels':BASE/'labels.parquet','documents':BASE/'documents.parquet',
           'reference':REFERENCE/'labeled_embeddings.parquet','classifier_manifest':REFERENCE/'manifest.json',
           'audit':AUDIT/'audited_scores.parquet','decisions':DECISIONS}
    manifest={'status':'preparing','created_at':datetime.now(timezone.utc).isoformat(),'seed':42,
        'inputs':{k:{'path':str(v),'sha256':file_hash(v)} for k,v in paths.items()},
        'protocol':{'target':'Binary word_salad versus good_text; legible_bad excluded from fitting/selection.',
            'splits':'Preserve existing registrable-domain classifier partitions. Reserve all 288 archived writing-audit domains from both fitting and validation/model selection.',
            'copies':'Before tokenizer/LM fitting, exclude exact normalized copies or bottom-64 five-word-shingle Jaccard >=.8 against validation/test/audit text. This is approximate near-copy control, not proof of unseen generator families.',
            'tokenizer':'Shared SentencePiece BPE, vocab4096, byte fallback, trained only on equal-byte gold training classes; NFKC lowercase whitespace normalization; 1 thread, no shuffle.',
            'lm':'KenLM modified Kneser-Ney, orders3,5, no pruning; each complete normalized document is one line. One single-token sentence per ordinary SP vocabulary ID is an explicit identical vocabulary prior in each LM, preventing class-dependent unknown tokens.',
            'good_sampling':'Seed42, domain-round-robin document order. Nested good-text byte budgets matched to gold or gold-plus-predicted word-salad corpora; whole-document final overshoot retained.',
            'pseudo':'Only previously unannotated predictions of word_salad on train-assigned, non-reserved, non-audit domains. Canonical annotations (including mixed/skip) take precedence. Never pseudo-label evaluation data.',
            'sweep':'Orders3,5 x gold_balanced / gold_large_good / augmented_balanced. Select highest validation average precision, tie ROC AUC, then simpler order and configuration order. No writing-audit or test labels used in selection.',
            'decision':'Select macro-F1 score threshold on validation only; also freeze a <=1% coherent false-positive operating point for comparison. No corpus filtering or canonical-label update.',
            'metric':'Mean negative log probability in bits per SP token including one EOS; paired score H_good-H_salad (higher is more salad-like). Unigram add-.1 reference and contextual-gain contrasts are diagnostic baselines.'},
        'provenance':{'dataset':'HuggingFaceFW/fineweb-2','config':'ita_Latn','revision':'af9c13333eb981300149d5ca60a8e9d659b276b9','license':'ODC-By 1.0/Common Crawl terms','synthetic_documents':False,'kenlm':'0.3.0, LGPL-2.1-or-later core; bundled components retain their licenses','sentencepiece':'0.2.1, Apache-2.0'},
        'packages':{p:version(p) for p in ['sentencepiece','kenlm','pyarrow','numpy','scikit-learn']}}
    save(output/'manifest.json',manifest)
    labels={r['doc_id']:r for r in pq.read_table(paths['labels']).to_pylist()}
    reference=pq.read_table(paths['reference'],columns=['doc_id','sample_id','split_group','classifier_split','label']).to_pylist()
    domain_splits={}
    for r in reference:
        assert domain_splits.setdefault(r['split_group'],r['classifier_split'])==r['classifier_split']
        assert labels[r['doc_id']]['label']==r['label']
    audit=pq.read_table(paths['audit']).to_pylist();audit_domains={r['domain'] for r in audit};audit_ids={r['sample_id'] for r in audit}
    assert len(audit_domains)==288
    pred={r['doc_id']:r['prediction'] for r in pq.read_table(paths['decisions'],columns=['doc_id','prediction']).to_pylist()}
    ref={r['doc_id']:r for r in reference}
    data=[]
    for r in pq.read_table(paths['documents'],columns=['doc_id','sample_id','text','url'],filters=[('in_pool','=',True)]).to_pylist():
        if r['doc_id'] not in labels:continue  # Review app also archives auxiliary pages outside the 100k pool.
        lab=labels[r['doc_id']];assert lab['sample_id']==r['sample_id']
        text=normalize(r['text']);rr=ref.get(r['doc_id'])
        split=rr['classifier_split'] if rr else split_domain(lab['split_group'],domain_splits)
        data.append(r|{'normalized_text':text,'text_sha256':hashlib.sha256(text.encode()).hexdigest(),
            'split_group':lab['split_group'],'label':lab['label'],'canonical_source':lab['source'],
            'reserved':lab['split']=='evaluation','classifier_split':split,'reference_member':rr is not None,
            'audit_domain':lab['split_group'] in audit_domains,'audit_member':r['sample_id'] in audit_ids,
            'teacher_prediction':pred[r['doc_id']],
            'pseudo_eligible':lab['label'] is None and lab['decision'] is None and lab['source'] is None})
    holdout=[r for r in data if r['audit_member'] or (r['reference_member'] and r['classifier_split'] in ('validation','test') and r['label'] in ('good_text','word_salad'))]
    training=[]
    for r in data:
        if r['classifier_split']!='train' or r['reserved'] or r['audit_domain']:continue
        if r['reference_member'] and r['label'] in ('good_text','word_salad'):training.append(r|{'label_origin':'canonical'})
        elif r['pseudo_eligible'] and r['teacher_prediction']=='word_salad':training.append(r|{'label':'word_salad','label_origin':'classifier_prediction'})
    training,removed=exclude_copies(training,holdout)
    write(output/'excluded_training_copies.parquet',removed)
    good=balanced_order([r for r in training if r['label']=='good_text'],42)
    bad=balanced_order([r for r in training if r['label']=='word_salad' and r['label_origin']=='canonical'],42)
    pseudo=balanced_order([r for r in training if r['label_origin']=='classifier_prediction'],42)
    bad_aug=bad+pseudo
    gold_bytes=sum(len(r['normalized_text'].encode()) for r in bad)
    aug_bytes=sum(len(r['normalized_text'].encode()) for r in bad_aug)
    corpora={'salad_gold':bad,'salad_augmented':bad_aug,'good_gold':byte_budget(good,gold_bytes),'good_augmented':byte_budget(good,aug_bytes)}
    assert bad and good
    memberships=defaultdict(list)
    for name,rows in corpora.items():
        for r in rows:memberships[r['sample_id']].append(name)
    training=[r|{'corpora':memberships[r['sample_id']]} for r in training if r['sample_id'] in memberships]
    write(output/'training_documents.parquet',training)
    # Permanent dataset intermediates stay Parquet; plaintext required by KenLM is temporary.
    evalrows=[r for r in data if r['reference_member'] and r['label'] in ('good_text','word_salad') and r['classifier_split'] in ('validation','test')]
    write(output/'evaluation_documents.parquet',evalrows)
    manifest.update(status='prepared',audit_domains=len(audit_domains),excluded_copies=len(removed),
        corpora={name:{'documents':len(rows),'domains':len({r['split_group'] for r in rows}),'normalized_utf8_bytes':sum(len(r['normalized_text'].encode()) for r in rows)} for name,rows in corpora.items()},
        evaluation_counts=dict(Counter(r['classifier_split']+':'+r['label'] for r in evalrows)),
        audit_domain_excluded_validation=sum(r['audit_domain'] for r in evalrows if r['classifier_split']=='validation'))
    for name in ['labels','classifier_manifest']:
        destination='labels.parquet' if name=='labels' else 'reference_classifier_manifest.json'
        shutil.copyfile(paths[name],output/'inputs'/destination)
    for source in [Path(__file__),Path(__file__).with_name('test_train_ngram.py'),ROOT/'pyproject.toml',ROOT/'uv.lock']:
        if source.exists():shutil.copyfile(source,output/'inputs'/source.name)
    save(output/'manifest.json',manifest);print(json.dumps({'corpora':manifest['corpora'],'excluded_copies':len(removed)},indent=2),flush=True)


def train_tokenizer(output):
    rows=pq.read_table(output/'training_documents.parquet').to_pylist()
    selected=[r for r in rows if 'good_gold' in r['corpora'] or 'salad_gold' in r['corpora']]
    selected.sort(key=lambda r:r['sample_id'])
    spm.SentencePieceTrainer.train(sentence_iterator=iter(r['normalized_text'] for r in selected),
        model_prefix=str(output/'sentencepiece'),vocab_size=4096,model_type='bpe',
        character_coverage=.9995,byte_fallback=True,num_threads=1,shuffle_input_sentence=False,
        input_sentence_size=0,max_sentence_length=200000,normalization_rule_name='identity',
        minloglevel=1)


def train(output,lmplz,build_binary):
    manifest=json.loads((output/'manifest.json').read_text())
    for v in manifest['inputs'].values():assert file_hash(v['path'])==v['sha256']
    if not (output/'sentencepiece.model').exists():train_tokenizer(output)
    sp=spm.SentencePieceProcessor(model_file=str(output/'sentencepiece.model'))
    rows=pq.read_table(output/'training_documents.parquet').to_pylist()
    models=output/'models';models.mkdir(exist_ok=True)
    timings=[];unigram=[]
    for name in CORPORA:
        corpus=[r for r in rows if name in r['corpora']]
        tokenized=[sp.encode(r['normalized_text']) for r in corpus]
        counts=np.full(sp.vocab_size(),.1);counts[1]=0.
        for ids in tokenized:
            counts+=np.bincount(ids,minlength=sp.vocab_size());counts[2]+=1
        # The same vocabulary prior as the n-gram corpora; SP IDs are ordinary numeric tokens.
        ordinary=[i for i in range(sp.vocab_size()) if i not in (1,2)]
        counts[ordinary]+=1;counts[2]+=len(ordinary)
        probabilities=counts/counts.sum()
        unigram.extend({'corpus':name,'token_id':i,'probability':float(v)} for i,v in enumerate(probabilities))
        for order in (3,5):
            binary=models/f'{name}-{order}.bin'
            if binary.exists():continue
            started=time.monotonic()
            with tempfile.TemporaryDirectory(prefix='kenlm-',dir=output) as directory:
                temp=Path(directory);text=temp/'corpus.txt';arpa=temp/'model.arpa'
                with text.open('w') as f:
                    for ids in tokenized:f.write(' '.join(map(str,ids))+'\n')
                    for i in ordinary:f.write(str(i)+'\n')
                cmd=[str(lmplz),'-o',str(order),'-S','512M','-T',str(temp),
                     '--text',str(text),'--arpa',str(arpa),'--vocab_estimate','5000','--discount_fallback']
                with (models/f'{name}-{order}.log').open('w') as log:
                    subprocess.run(cmd,stdout=log,stderr=log,check=True)
                    subprocess.run([str(build_binary),'probing',str(arpa),str(binary)],stdout=log,stderr=log,check=True)
            timings.append({'corpus':name,'order':order,'seconds':time.monotonic()-started,'model_bytes':binary.stat().st_size})
            print('Trained',name,order,round(timings[-1]['seconds'],1),'s',flush=True)
    write(output/'unigrams.parquet',unigram);write(output/'training_times.parquet',timings)
    manifest.update(status='trained',tokenizer_sha256=file_hash(output/'sentencepiece.model'),
        tools={'lmplz':{'path':str(lmplz),'sha256':file_hash(lmplz)},'build_binary':{'path':str(build_binary),'sha256':file_hash(build_binary)}})
    save(output/'manifest.json',manifest)


def unigram_losses(output):
    groups=defaultdict(list)
    for r in pq.read_table(output/'unigrams.parquet').to_pylist():groups[r['corpus']].append(r)
    return {name:-np.log2(np.maximum([r['probability'] for r in sorted(rows,key=lambda r:r['token_id'])],1e-300)) for name,rows in groups.items()}


def score_ids(ids,models,unigrams):
    if not ids:raise ValueError('Empty token sequence')
    text=' '.join(map(str,ids));denominator=len(ids)+1
    out={'tokens':len(ids)}
    for name,model in models.items():out[name]=-float(model.score(text,bos=True,eos=True))*np.log2(10)/denominator
    for name,loss in unigrams.items():out[name+'_1']=float((loss[ids].sum()+loss[2])/denominator)
    assert all(np.isfinite(v) for v in out.values())
    return out


def score_evaluation(output):
    models={f'{name}_{order}':kenlm.Model(str(output/'models'/f'{name}-{order}.bin')) for name in CORPORA for order in (3,5)}
    uni=unigram_losses(output);sp=spm.SentencePieceProcessor(model_file=str(output/'sentencepiece.model'))
    rows=pq.read_table(output/'evaluation_documents.parquet').to_pylist()
    scores=[]
    for r in rows:
        scores.append({k:r[k] for k in ['doc_id','sample_id','label','split_group','classifier_split','audit_domain']}|score_ids(sp.encode(r['normalized_text']),models,uni))
    write(output/'evaluation_scores.parquet',scores)
    select(output)


def binary_metrics(y,score,cut):
    pred=score>cut;pos=y==1;neg=~pos;tp=int((pred&pos).sum());fp=int((pred&neg).sum())
    return {'documents':len(y),'word_salad':int(pos.sum()),'good_text':int(neg.sum()),
        'roc_auc':float(roc_auc_score(y,score)),'average_precision':float(average_precision_score(y,score)),
        'macro_f1':float(f1_score(y,pred,average='macro')),'word_precision':tp/max(tp+fp,1),
        'word_recall':tp/max(int(pos.sum()),1),'good_false_positive_rate':fp/max(int(neg.sum()),1),
        'word_caught':tp,'good_flagged':fp}


def choose_threshold(y,score,constrained=False):
    values=np.unique(score);cuts=np.r_[np.nextafter(values[0],-np.inf),(values[:-1]+values[1:])/2,values[-1]]
    order=np.argsort(score,kind='stable');s=score[order];yy=y[order]
    totalpos=y.sum();totalneg=len(y)-totalpos
    # Count labels <= each threshold, leaving strictly greater values flagged.
    stops=np.searchsorted(s,cuts,side='right')
    cum=np.r_[0,np.cumsum(yy)];tp=totalpos-cum[stops];fp=totalneg-(stops-cum[stops]);fn=totalpos-tp;tn=totalneg-fp
    f1pos=2*tp/np.maximum(2*tp+fp+fn,1);f1neg=2*tn/np.maximum(2*tn+fp+fn,1);macro=(f1pos+f1neg)/2
    if constrained:
        allowed=fp/max(totalneg,1)<=.01
        # Maximize true positives then minimize false positives.
        ix=max(np.flatnonzero(allowed),key=lambda i:(int(tp[i]),-int(fp[i]),float(cuts[i])))
    else:ix=max(range(len(cuts)),key=lambda i:(float(macro[i]),-int(fp[i]),float(cuts[i])))
    return float(cuts[ix])


def paired_score(rows,pair,order):
    good,bad=PAIRS[pair]
    return np.array([r[f'{good}_{order}']-r[f'{bad}_{order}'] for r in rows])


def select(output):
    rows=pq.read_table(output/'evaluation_scores.parquet').to_pylist()
    validation=[r for r in rows if r['classifier_split']=='validation' and not r['audit_domain']]
    y=np.array([r['label']=='word_salad' for r in validation],dtype=int);sweep=[]
    for pair in PAIRS:
        for order in (3,5):
            score=paired_score(validation,pair,order);cut=choose_threshold(y,score)
            high=choose_threshold(y,score,True)
            sweep.append({'pair':pair,'order':order,'threshold':cut,'high_precision_threshold':high,
                          **{'validation_'+k:v for k,v in binary_metrics(y,score,cut).items()}})
    winner=max(sweep,key=lambda r:(r['validation_average_precision'],r['validation_roc_auc'],-r['order'],-list(PAIRS).index(r['pair'])))
    write(output/'sweep.parquet',sweep)
    evaluations=[]
    for s in sweep:
        for split,group in [('validation',validation),('test',[r for r in rows if r['classifier_split']=='test' and not r['audit_domain']]),
                            ('test_all_reference',[r for r in rows if r['classifier_split']=='test'])]:
            yy=np.array([r['label']=='word_salad' for r in group],dtype=int);score=paired_score(group,s['pair'],s['order'])
            for operating,cut in [('macro_f1',s['threshold']),('validation_1pct_good_fpr',s['high_precision_threshold'])]:
                evaluations.append({'pair':s['pair'],'order':s['order'],'split':split,'operating_point':operating,'threshold':cut,**binary_metrics(yy,score,cut)})
    write(output/'evaluation.parquet',evaluations)
    save(output/'classifier.json',{'selected':winner,'score':'H_good - H_salad in bits per SP token including EOS; higher is more salad-like',
        'prediction':'word_salad iff score > selected threshold, else not_word_salad; binary classifier does not model legible_bad',
        'calibration':'Thresholds fit on validation only; scores are not calibrated probabilities. No corpus filter applied.'})
    manifest=json.loads((output/'manifest.json').read_text());manifest.update(status='selected',selected=winner);save(output/'manifest.json',manifest)
    print('Selected',json.dumps(winner),flush=True)


def score_pool(output):
    selected=json.loads((output/'classifier.json').read_text())['selected'];order=selected['order']
    # Score all four models at the validation-selected order to compare paired corpora within clusters.
    models={f'{name}_{order}':kenlm.Model(str(output/'models'/f'{name}-{order}.bin')) for name in CORPORA}
    uni=unigram_losses(output);sp=spm.SentencePieceProcessor(model_file=str(output/'sentencepiece.model'))
    labels={r['doc_id']:r for r in pq.read_table(BASE/'labels.parquet',columns=['doc_id','label','split_group']).to_pylist()}
    temporary=output/'pool_scores.partial.parquet';writer=None;n=0
    try:
        for batch in pq.ParquetFile(BASE/'documents.parquet').iter_batches(batch_size=1000,columns=['doc_id','sample_id','text']):
            rows=[]
            for r in batch.to_pylist():
                if r['doc_id'] not in labels:continue
                s=score_ids(sp.encode(normalize(r['text'])),models,uni);lab=labels[r['doc_id']]
                row={'doc_id':r['doc_id'],'sample_id':r['sample_id'],'split_group':lab['split_group'],'canonical_label':lab['label']}|s
                for pair in PAIRS:row['score_'+pair]=paired_score([row],pair,order)[0]
                row['score']=row['score_'+selected['pair']];row['prediction']='word_salad' if row['score']>selected['threshold'] else 'not_word_salad'
                rows.append(row)
            if not rows:continue
            t=pa.Table.from_pylist(rows)
            if writer is None:writer=pq.ParquetWriter(temporary,t.schema,compression='zstd')
            writer.write_table(t.cast(writer.schema));previous=n;n+=len(rows)
            if n//10000>previous//10000:print('Scored',n,flush=True)
    finally:
        if writer:writer.close()
    assert n==len(labels),f'Scored {n}, expected {len(labels)}'
    temporary.rename(output/'pool_scores.parquet')
    manifest=json.loads((output/'manifest.json').read_text());manifest.update(status='scored',pool_documents=n);save(output/'manifest.json',manifest)


def predict_file(output,input_path,prediction_path):
    """Score new Parquet text with the frozen shared tokenizer and selected pair."""
    if prediction_path.exists():raise ValueError('Prediction destination already exists')
    selected=json.loads((output/'classifier.json').read_text())['selected']
    order=selected['order'];good,bad=PAIRS[selected['pair']]
    models={f'{name}_{order}':kenlm.Model(str(output/'models'/f'{name}-{order}.bin')) for name in [good,bad]}
    sp=spm.SentencePieceProcessor(model_file=str(output/'sentencepiece.model'))
    uni={name:value for name,value in unigram_losses(output).items() if name in [good,bad]}
    source=pq.ParquetFile(input_path)
    if not {'sample_id','text'}<=set(source.schema_arrow.names):raise ValueError('Input needs sample_id and text')
    columns=['sample_id','text']+[name for name in ['doc_id','original_id'] if name in source.schema_arrow.names]
    prediction_path.parent.mkdir(parents=True,exist_ok=True);writer=None
    try:
        for batch in source.iter_batches(batch_size=1000,columns=columns):
            rows=[]
            for r in batch.to_pylist():
                losses=score_ids(sp.encode(normalize(r['text'])),models,uni)
                score=losses[f'{good}_{order}']-losses[f'{bad}_{order}']
                rows.append({k:v for k,v in r.items() if k!='text'}|{'tokens':losses['tokens'],
                    'loss_good':losses[f'{good}_{order}'],'loss_word_salad':losses[f'{bad}_{order}'],
                    'score':score,'prediction':'word_salad' if score>selected['threshold'] else 'not_word_salad'})
            if not rows:continue
            table=pa.Table.from_pylist(rows)
            if writer is None:writer=pq.ParquetWriter(prediction_path,table.schema,compression='zstd')
            writer.write_table(table.cast(writer.schema))
    finally:
        if writer:writer.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','train','evaluate','score','predict'])
    p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--lmplz',type=Path,default=ROOT/'artifacts/tools/kenlm-0.3.0/build/bin/lmplz')
    p.add_argument('--build-binary',type=Path,default=ROOT/'artifacts/tools/kenlm-0.3.0/build/bin/build_binary')
    p.add_argument('--input',type=Path);p.add_argument('--predictions',type=Path)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.output)
    elif a.action=='train':train(a.output,a.lmplz,a.build_binary)
    elif a.action=='evaluate':score_evaluation(a.output)
    elif a.action=='score':score_pool(a.output)
    else:
        if a.input is None or a.predictions is None:p.error('predict needs --input and --predictions')
        predict_file(a.output,a.input,a.predictions)
