"""Supervised fastText on raw text, with frozen embedding-classifier splits."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
import shutil
import tempfile
import time
import unicodedata

import fasttext
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import classification_report, confusion_matrix, log_loss

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ('word_salad', 'legible_bad', 'good_text')
REFERENCE = ROOT/'artifacts/seo-classifier/ffn-gemma2-v1'
SAMPLES = ROOT/'artifacts/seo-embeddings/replication-samples/sample_inputs.parquet'
PREPROCESSING = 'NFKC, lowercase, Unicode words and separate punctuation; whitespace collapsed; label/control tokens neutralized; complete text, no truncation; no URL/metadata features'


def file_hash(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def normalize(text):
    text = unicodedata.normalize('NFKC', text).lower()
    text = text.replace('__label__', ' label ').replace('</s>', ' eos ')
    text = ''.join(' ' if unicodedata.category(c).startswith('C') else c for c in text)
    return ' '.join(re.findall(r'\w+|[^\w\s]', text, flags=re.UNICODE))


def join_reference(reference, samples, labels):
    """Require the exact reference IDs, labels and domain partitions."""
    source = {r['original_id']: r for r in samples}
    annotations = {r['doc_id']: r for r in labels}
    if len(source) != len(samples) or len(annotations) != len(labels):
        raise ValueError('Duplicate source or annotation IDs')
    if len({r['doc_id'] for r in reference}) != len(reference):
        raise ValueError('Duplicate reference IDs')
    groups = {}; rows = []
    eligible = {r['doc_id'] for r in labels if r['label'] in CLASSES and r['split']=='train'}
    if eligible != {r['doc_id'] for r in reference}:
        raise ValueError('Reference population differs from eligible snapshot labels')
    for r in reference:
        s = source[r['doc_id']]; annotation = annotations[r['doc_id']]
        if s['sample_id'] != r['sample_id']:
            raise ValueError('Sample ID and document ID disagree')
        if any(annotation[k] != r[k] for k in ('sample_id','label','split_group','split')):
            raise ValueError('Reference labels differ from label snapshot')
        split = r['classifier_split']
        if split not in ('train','validation','test') or r['split'] != 'train':
            raise ValueError('Reserved/invalid split in training reference')
        if not r['split_group'] or groups.setdefault(r['split_group'], split) != split:
            raise ValueError('Missing domain or domain leakage')
        text = normalize(s['text'])
        if not text: raise ValueError('Empty normalized text')
        rows.append(r | {'text': s['text'], 'normalized_text': text})
    for split in ('train','validation','test'):
        if {r['label'] for r in rows if r['classifier_split']==split} != set(CLASSES):
            raise ValueError(f'{split} lacks a class')
    return rows


def logits_and_probabilities(model, texts):
    # Supervised get_sentence_vector averages the same dictionary/ngram features
    # as predict. Multiplying by the learned softmax matrix preserves raw margins
    # and avoids predict's epsilon-shifted probabilities and NumPy-2 scalar bug.
    order = [model.get_labels().index('__label__'+name) for name in CLASSES]
    matrix = model.get_output_matrix()[order].astype(np.float64)
    if not texts: return np.empty((0,3)), np.empty((0,3))
    hidden = np.stack([model.get_sentence_vector(t) for t in texts]).astype(np.float64)
    logits = hidden @ matrix.T
    if not np.isfinite(logits).all(): raise ValueError('Non-finite logits')
    p = np.exp(logits-logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return logits, p


def metrics(rows, p):
    if not rows: return None
    y = np.array([CLASSES.index(r['label']) for r in rows]); pred = p.argmax(axis=1)
    report = classification_report(y, pred, labels=list(range(3)), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    return {'documents':len(rows), 'accuracy':float(np.mean(y==pred)),
            'macro_f1':report['macro avg']['f1-score'],
            'log_loss':float(log_loss(y, p, labels=list(range(3)))),
            'classes':{name:report[name] for name in CLASSES},
            'confusion_matrix':confusion_matrix(y, pred, labels=list(range(3))).tolist()}


def configurations():
    # Same capacity/optimization across feature ablations. No pretrained vectors.
    return [dict(wordNgrams=n, minn=lo, maxn=hi, lr=lr)
            for n,lo,hi in [(1,0,0),(2,0,0),(3,0,0),(2,3,5)] for lr in (.3,1.)]


def fit(rows, config, args, seed):
    order = list(rows); random.Random(seed).shuffle(order)
    # fastText requires a line-oriented file. It is temporary; durable datasets
    # (raw and normalized text, labels, splits, predictions) remain Parquet.
    with tempfile.TemporaryDirectory(prefix='fasttext-', dir=args.output) as temp:
        path = Path(temp)/'train.txt'
        path.write_text(''.join(f"__label__{r['label']} {r['normalized_text']}\n" for r in order))
        return fasttext.train_supervised(input=str(path), **config, epoch=args.epochs,
            dim=args.dim, bucket=args.bucket, minCount=2, loss='softmax',
            # 0.9.3 initializes matrices in fixed tenths; >=11 threads covers
            # the entire allocation including its remainder. Lower counts can
            # leave uninitialized memory. Use the upstream default of 12.
            thread=12, seed=seed, verbose=0)


def prediction_rows(rows, model):
    logits,p = logits_and_probabilities(model, [r['normalized_text'] for r in rows])
    return [{k:v for k,v in r.items() if k not in ('normalized_text','text')} |
            {'prediction':CLASSES[int(p[i].argmax())]} |
            {'p_'+name:float(p[i,j]) for j,name in enumerate(CLASSES)} |
            {'logit_'+name:float(logits[i,j]) for j,name in enumerate(CLASSES)}
            for i,r in enumerate(rows)]


def train(args):
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = args.output/'inputs'; inputs.mkdir()
    paths = {'samples':args.samples, 'reference':args.reference/'labeled_embeddings.parquet',
             'labels':args.reference/'inputs/labels.parquet',
             'reference_manifest':args.reference/'manifest.json'}
    for name,path in paths.items():
        if name not in ('samples','reference'): shutil.copyfile(path, inputs/path.name)
    for path in [Path(__file__), Path(__file__).with_name('test_train_fasttext.py'),
                 ROOT/'pyproject.toml', ROOT/'uv.lock']:
        if path.exists(): shutil.copyfile(path, inputs/path.name)
    manifest = {'status':'running','started_at':datetime.now(timezone.utc).isoformat(),
        'parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'classes':list(CLASSES),'preprocessing':PREPROCESSING,
        'inputs':{k:{'path':str(p.resolve()),'sha256':file_hash(p)} for k,p in paths.items()},
        'packages':{name:version(name) for name in ('fasttext','numpy','scikit-learn','pyarrow')},
        'provenance':{'dataset':'HuggingFaceFW/fineweb-2','config':'ita_Latn','split':'train',
            'revision':'af9c13333eb981300149d5ca60a8e9d659b276b9',
            'license':'ODC-By 1.0; Common Crawl terms', 'synthetic':False,
            'fasttext_license':'MIT', 'pretrained_vectors':False},
        'protocol':{'selection':'Validation macro F1, ties broken by lower log loss; no audit or test selection',
            'splits':'Exact Gemma reference documents, labels and registrable-domain partitions; original evaluation domains excluded',
            'seed':args.seed, 'thread':12, 'class_weight':'none',
            'reproducibility':'Fixed seeds and row order; multithreaded Hogwild updates are nondeterministic; repeat seeds quantify training variation.',
            'limitations':['Mostly domain/cluster propagated labels; domain split does not isolate campaigns/templates.',
                'Joint clustering preceded labeling. Archived audits are retrospective, subjective, and Gemma-retention-conditioned.',
                'Word ngrams encode local order, not full sentence syntax. Probabilities are uncalibrated.']}}
    save_json(args.output/'manifest.json', manifest)
    try:
        ref_manifest = json.loads(paths['reference_manifest'].read_text())
        if file_hash(paths['labels']) != ref_manifest['inputs']['labels_sha256']:
            raise ValueError('Reference label snapshot checksum mismatch')
        if file_hash(paths['reference']) != ref_manifest['outputs']['labeled_embeddings.parquet']:
            raise ValueError('Reference dataset checksum mismatch')
        source_manifest = ref_manifest['provenance']['source_manifest']
        if file_hash(args.samples) != source_manifest['selected_samples']['sha256']:
            raise ValueError('Raw sample checksum mismatch')
        ref = pq.read_table(paths['reference']); ref = ref.drop(['embedding']).to_pylist()
        samples = pq.read_table(args.samples, columns=['original_id','sample_id','text']).to_pylist()
        rows = join_reference(ref, samples, pq.read_table(paths['labels']).to_pylist())
        if args.train_limit:
            # Stratified pilot only; holdout documents/partitions are unchanged.
            rng = random.Random(args.seed); kept = []
            for name in CLASSES:
                candidates = [r for r in rows if r['classifier_split']=='train' and r['label']==name]
                rng.shuffle(candidates); kept.extend(r['doc_id'] for r in candidates[:args.train_limit])
            kept = set(kept)
            rows = [r for r in rows if r['classifier_split']!='train' or r['doc_id'] in kept]
        split_rows = {s:[r for r in rows if r['classifier_split']==s] for s in ('train','validation','test')}
        hashes = {s:{hashlib.sha256(r['normalized_text'].encode()).hexdigest() for r in rr}
                  for s,rr in split_rows.items()}
        manifest['data'] = {s:{'documents':len(rr),'domains':len({r['split_group'] for r in rr}),
            'classes':dict(Counter(r['label'] for r in rr)),
            'tokens':sum(len(r['normalized_text'].split()) for r in rr)} for s,rr in split_rows.items()}
        manifest['normalized_text_overlap'] = {f'{a}/{b}':len(hashes[a]&hashes[b])
            for a,b in [('train','validation'),('train','test'),('validation','test')]}
        if any(manifest['normalized_text_overlap'].values()):
            raise ValueError('Exact normalized text crosses partitions')
        pq.write_table(pa.Table.from_pylist(rows), args.output/'labeled_texts.parquet', compression='zstd')
        print(json.dumps({'data':manifest['data']}), flush=True)
        configs = configurations()[:args.trials or None]; trials = []; best_score = (-1.,-np.inf)
        for i,config in enumerate(configs):
            started = time.monotonic(); model = fit(split_rows['train'], config, args, args.seed)
            _,p = logits_and_probabilities(model, [r['normalized_text'] for r in split_rows['validation']])
            val = metrics(split_rows['validation'],p)
            trial = {'trial':i,'config':config,'seed':args.seed,'seconds':time.monotonic()-started,
                     'validation':val}
            trials.append(trial)
            score = (val['macro_f1'],-val['log_loss'])
            if score > best_score:
                best_score = score; manifest['selected'] = trial
                model.save_model(str(args.output/'model.bin'))
            # Preserve feature-family winners for predeclared ablation reporting.
            family = f"n{config['wordNgrams']}-char{config['minn']}-{config['maxn']}"
            previous = manifest.setdefault('feature_winners',{}).get(family)
            if previous is None or score > (previous['validation']['macro_f1'],-previous['validation']['log_loss']):
                manifest['feature_winners'][family] = trial
                model.save_model(str(args.output/(family+'.bin')))
            save_json(args.output/'sweep.json',trials)
            save_json(args.output/'manifest.json',manifest)
            print(json.dumps(trial), flush=True)
            del model
        # Selection is now frozen. Test and audits are never used above.
        evaluations = []
        for seed in [args.seed]+[s for s in args.repeat_seeds if s!=args.seed]:
            if seed == args.seed: model = fasttext.load_model(str(args.output/'model.bin'))
            else:
                model = fit(split_rows['train'], manifest['selected']['config'], args, seed)
                model.save_model(str(args.output/f'repeat-seed{seed}.bin'))
            predicted = prediction_rows(rows, model)
            pq.write_table(pa.Table.from_pylist(predicted), args.output/f'predictions-seed{seed}.parquet', compression='zstd')
            by_id = {r['doc_id']:r for r in predicted}
            ev = {'seed':seed}
            for split,rr in split_rows.items():
                p = np.array([[by_id[r['doc_id']]['p_'+name] for name in CLASSES] for r in rr])
                ev[split] = metrics(rr,p)
                if split=='test':
                    ev['test_by_source'] = {source:metrics([r for r in rr if r['source']==source],
                        p[[r['source']==source for r in rr]]) for source in ('document','domain','cluster')}
            evaluations.append(ev)
            del model
        manifest['evaluation'] = evaluations
        manifest.update(status='completed',finished_at=datetime.now(timezone.utc).isoformat())
        manifest['outputs'] = {str(p.relative_to(args.output)):file_hash(p) for p in args.output.rglob('*')
            if p.is_file() and p != args.output/'manifest.json'}
        save_json(args.output/'manifest.json',manifest)
        print(json.dumps({'selected_trial':manifest['selected']['trial'],'evaluation':evaluations}),flush=True)
    except BaseException as error:
        manifest.update(status='failed',error=f'{type(error).__name__}: {error}')
        save_json(args.output/'manifest.json',manifest); raise


def predict(args):
    if args.output.exists(): raise ValueError('Output exists')
    model = fasttext.load_model(str(args.model))
    table = pq.read_table(args.samples, columns=['original_id','sample_id','text'])
    rows = [{'doc_id':r['original_id'],'sample_id':r['sample_id'],
             'normalized_text':normalize(r['text'])} for r in table.to_pylist()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(prediction_rows(rows,model)),args.output,compression='zstd')
    save_json(args.output.with_suffix('.json'), {'model_sha256':file_hash(args.model),
        'samples_sha256':file_hash(args.samples),'preprocessing':PREPROCESSING,
        'documents':len(rows),'output_sha256':file_hash(args.output)})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='command',required=True)
    t = sub.add_parser('train'); t.add_argument('--reference',type=Path,default=REFERENCE)
    t.add_argument('--samples',type=Path,default=SAMPLES); t.add_argument('--output',type=Path,required=True)
    t.add_argument('--seed',type=int,default=42); t.add_argument('--epochs',type=int,default=25)
    t.add_argument('--dim',type=int,default=64); t.add_argument('--bucket',type=int,default=200000)
    t.add_argument('--trials',type=int,default=0); t.add_argument('--train-limit',type=int,default=0,
        help='Pilot cap per training class; validation/test unchanged')
    t.add_argument('--repeat-seeds',type=int,nargs='*',default=[43,44])
    q = sub.add_parser('predict'); q.add_argument('--model',type=Path,required=True)
    q.add_argument('--samples',type=Path,default=SAMPLES); q.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    if args.command=='train':
        if min(args.epochs,args.dim,args.bucket)<=0 or min(args.trials,args.train_limit)<0:
            p.error('Positive epochs/dim/bucket and nonnegative trials/train-limit required')
        train(args)
    else: predict(args)


if __name__=='__main__': main()
