"""Train a small three-class FFN directly on saved document embeddings."""

import argparse
from collections import Counter
import hashlib
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import random
import shutil
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import classification_report, confusion_matrix, log_loss
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn

from embed_cluster import file_hash

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ('word_salad', 'legible_bad', 'good_text')
DEFAULT_EMBEDDINGS = ROOT/'artifacts/seo-embeddings/replication-embeddings-v2/embeddings.parquet'
DEFAULT_LABELS = ROOT/'artifacts/seo-labeling/joint-100k/labels.parquet'


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def read_vectors(path):
    table = pq.read_table(path, columns=['original_id', 'sample_id', 'embedding'])
    if len(set(table['original_id'].to_pylist())) != len(table):
        raise ValueError('Duplicate embedding IDs')
    values = table['embedding'].combine_chunks()
    x = values.values.to_numpy().reshape(len(table), values.type.list_size).copy()
    if not np.isfinite(x).all() or (np.linalg.norm(x, axis=1) == 0).any():
        raise ValueError('Non-finite or zero embeddings')
    return table, x


def align_labels(labels, embeddings):
    lookup = {key:i for i,key in enumerate(embeddings['original_id'].to_pylist())}
    rows = labels.to_pylist()
    if len({r['doc_id'] for r in rows}) != len(rows): raise ValueError('Duplicate label IDs')
    indices = []
    for r in rows:
        if r['doc_id'] not in lookup: raise ValueError('Label ID missing from embeddings')
        i = lookup[r['doc_id']]
        if embeddings['sample_id'][i].as_py() != r['sample_id']:
            raise ValueError('Sample ID and document ID disagree')
        indices.append(i)
    return np.asarray(indices)


def make_splits(y, groups, seed, reference=None):
    """One fold for test, one for validation, three for training; domains never cross."""
    partition = np.full(len(y), 'train', dtype=object)
    if reference is None:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(splitter.split(np.zeros(len(y)), y, groups))
        partition[folds[0][1]] = 'test'
        partition[folds[1][1]] = 'validation'
    else:
        if not set(reference.values()) <= {'train', 'validation', 'test'}:
            raise ValueError('Invalid reference domain split')
        # Preserve old held-out domains. Previously unlabeled domains receive a
        # deterministic 60/20/20 allocation without examining their labels.
        for i, group in enumerate(groups):
            fold = int.from_bytes(hashlib.sha256(f'{seed}:{group}'.encode()).digest()[:8], 'big') % 5
            partition[i] = reference.get(group, 'test' if fold == 0 else 'validation' if fold == 1 else 'train')
    seen = set()
    for split in ('train', 'validation', 'test'):
        mask = partition == split
        if set(y[mask]) != set(range(len(CLASSES))):
            raise ValueError(f'{split} lacks a class; collect more domains or change the split seed')
        current = set(groups[mask])
        if seen & current: raise ValueError('Domain leakage')
        seen |= current
    return partition


def training_candidates(rows):
    # A cluster assignment is a regular label, but the original evaluation
    # domains remain reserved for later individual review regardless of label.
    return np.array([r['label'] in CLASSES and r['split']=='train' for r in rows])


def build_model(input_dim, config):
    layers = []; dim = input_dim
    for width in config['hidden']:
        layers.extend([nn.Linear(dim, width), nn.ReLU(), nn.Dropout(config['dropout'])]); dim = width
    layers.append(nn.Linear(dim, len(CLASSES)))
    return nn.Sequential(*layers)


def class_weights(y, mode):
    counts = torch.bincount(y, minlength=len(CLASSES)).float()
    if (counts == 0).any(): raise ValueError('Training data lacks a class')
    exponent = {'none':0., 'sqrt':.5, 'balanced':1.}[mode]
    weights = counts.pow(-exponent)
    return weights/weights.mean()


def metrics(y, probabilities):
    if not len(y): return None
    pred = probabilities.argmax(axis=1)
    report = classification_report(y, pred, labels=list(range(3)), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    return {'documents':len(y), 'accuracy':float(np.mean(y == pred)),
            'macro_f1':report['macro avg']['f1-score'],
            'balanced_accuracy':report['macro avg']['recall'],
            'log_loss':float(log_loss(y, probabilities, labels=list(range(3)))),
            'classes':{name:report[name] for name in CLASSES},
            'confusion_matrix':confusion_matrix(y, pred, labels=list(range(3))).tolist()}


@torch.inference_mode()
def probabilities(model, x, batch_size=4096):
    model.eval()
    return torch.cat([model(batch).softmax(-1).cpu() for batch in x.split(batch_size)]).numpy()


def fit(config, seed, x_train, y_train, x_val, y_val, epochs, patience, batch_size):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = build_model(x_train.shape[1], config).to(x_train.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    criterion = nn.CrossEntropyLoss(weight=class_weights(y_train, config['class_weight']))
    best = None; best_score = (-1., float('-inf')); stale = 0; history = []; started = time.monotonic()
    for epoch in range(1, epochs+1):
        model.train(); order = torch.randperm(len(y_train), device=x_train.device)
        total = torch.zeros((), device=x_train.device)
        for indices in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_train[indices]), y_train[indices])
            if not torch.isfinite(loss): raise ValueError('Non-finite loss')
            loss.backward(); optimizer.step(); total += loss.detach()*len(indices)
        p = probabilities(model, x_val)
        result = metrics(y_val, p)
        history.append({'epoch':epoch, 'train_loss':float(total.cpu())/len(y_train),
                        'validation_macro_f1':result['macro_f1'], 'validation_log_loss':result['log_loss']})
        score = (result['macro_f1'], -result['log_loss'])
        if score > best_score:
            best_score = score; stale = 0
            best = {'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    'epoch':epoch, 'validation':result}
        else: stale += 1
        if epoch >= 10 and stale >= patience: break
    best.update(config=config, seed=seed, epochs_run=epoch, seconds=time.monotonic()-started,
                parameters=sum(p.numel() for p in model.parameters()))
    return best, history


def configurations(seed):
    grid = [dict(hidden=list(hidden), lr=lr, dropout=dropout, weight_decay=decay, class_weight=weight)
            for hidden,lr,dropout,decay,weight in product([(128,), (256,128)], [.001,.003], [0.,.3],
                                                         [.0001,.01], ['none','sqrt','balanced'])]
    random.Random(seed).shuffle(grid)
    # Linear softmax provides a no-hidden-layer reference with the same loss choices.
    return [dict(hidden=[], lr=.003, dropout=0., weight_decay=.0001, class_weight=w)
            for w in ('none','sqrt','balanced')] + grid


def checkpoint(result, dim, embedding_model):
    return {k:result[k] for k in ('state_dict','config','seed','epoch')} | {
        'input_dim':dim, 'classes':list(CLASSES), 'embedding_model':embedding_model,
        'input_processing':'Saved embedding vectors directly; no PCA, UMAP, standardization or added features.'}


def load_model(path, device, embedding_model=None):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['classes'] != list(CLASSES): raise ValueError('Checkpoint class order mismatch')
    if embedding_model:
        for key in ('id','revision','prefix','pooling'):
            if saved['embedding_model'][key] != embedding_model[key]:
                raise ValueError(f'Embedding model mismatch: {key}')
    model = build_model(saved['input_dim'], saved['config']).to(device)
    model.load_state_dict(saved['state_dict']); model.eval()
    return model, saved


def predict(args):
    table, x = read_vectors(args.embeddings)
    embedding_model = json.loads(args.embeddings.with_name('manifest.json').read_text())['model']
    model, saved = load_model(args.checkpoint, args.device, embedding_model)
    if x.shape[1] != saved['input_dim']: raise ValueError('Embedding dimension mismatch')
    p = probabilities(model, torch.as_tensor(x, device=args.device))
    result = table.select(['original_id','sample_id']).rename_columns(['doc_id','sample_id'])
    for i,name in enumerate(CLASSES): result = result.append_column('p_'+name, pa.array(p[:,i]))
    result = result.append_column('prediction', pa.array([CLASSES[i] for i in p.argmax(1)]))
    if args.output.exists(): raise ValueError('Output already exists')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(result, args.output, compression='zstd')
    print(json.dumps({'output':str(args.output),'documents':len(result)}), flush=True)


def train(args):
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = args.output/'inputs'; inputs.mkdir()
    shutil.copyfile(args.labels, inputs/'labels.parquet')
    for source in [Path(__file__), Path(__file__).with_name('test_train_classifier.py'), ROOT/'pyproject.toml', ROOT/'uv.lock']:
        if source.exists(): shutil.copyfile(source, inputs/source.name)
    embedding_manifest = json.loads(args.embeddings.with_name('manifest.json').read_text())
    shutil.copyfile(args.embeddings.with_name('manifest.json'), inputs/'embedding_manifest.json')
    for name in ('manifest.json','rubric.json'):
        source=args.labels.parent/name
        if source.exists(): shutil.copyfile(source, inputs/('labeling_'+name))
    if args.split_reference:
        shutil.copyfile(args.split_reference, inputs/'split_reference.parquet')
    manifest = {'status':'running', 'started_at':datetime.now(timezone.utc).isoformat(),
                'parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                'classes':list(CLASSES), 'embedding_model':embedding_manifest['model'],
                'provenance':embedding_manifest.get('provenance'),
                'inputs':{'labels_sha256':file_hash(inputs/'labels.parquet'),
                          'embeddings_path':str(args.embeddings.resolve()), 'embeddings_sha256':file_hash(args.embeddings)},
                'hardware':{'device':args.device, 'name':torch.cuda.get_device_name(0) if args.device=='cuda' else 'CPU'},
                'packages':{name:version(name) for name in ('torch','numpy','scikit-learn','pyarrow')},
                'notes':['All three-class assignments are regular labels; no weak/strong weighting.',
                         'Mixed, unsure, skipped and unlabeled documents are excluded, except explicit individual class overrides.',
                         ('Reference classifier domain partitions preserved; new domains assigned by seed/domain SHA256 modulo five (0 test, 1 validation, others train).'
                          if args.split_reference else 'Fresh five-fold stratified domain groups: folds 2–4 train, fold 1 validation, fold 0 test.'),
                         'All original evaluation domains remain reserved, including their regularly labeled cluster members; the 80-document review queue stays untouched.',
                         'Class weighting depends only on training class counts.',
                         'Model/epoch selection uses validation macro F1, with log loss breaking ties. Test is evaluated after selection.',
                         'Domain/cluster labels and a jointly fitted cluster partition limit the independence of this benchmark.',
                         'Domain separation does not ensure campaign/template separation. No automatic filtering is performed.']}
    def save(): save_json(args.output/'manifest.json', manifest)
    save()
    try:
        expected=embedding_manifest['outputs'][args.embeddings.name]
        if expected!=manifest['inputs']['embeddings_sha256']: raise ValueError('Embedding checksum differs from its manifest')
        table, all_x = read_vectors(args.embeddings)
        labels = pq.read_table(inputs/'labels.parquet')
        indices = align_labels(labels, table)
        rows = labels.to_pylist()
        group_splits={}
        for row in rows:
            previous=group_splits.setdefault(row['split_group'],row['split'])
            if previous!=row['split']:raise ValueError('Original evaluation domain split is inconsistent')
        valid = training_candidates(rows)
        selected = np.flatnonzero(valid)
        y = np.array([CLASSES.index(rows[i]['label']) for i in selected])
        groups = np.array([rows[i]['split_group'] for i in selected])
        reference = None
        if args.split_reference:
            reference = {}
            for row in pq.read_table(inputs/'split_reference.parquet', columns=['split_group','classifier_split']).to_pylist():
                prior = reference.setdefault(row['split_group'], row['classifier_split'])
                if prior != row['classifier_split']: raise ValueError('Inconsistent reference domain splits')
            manifest['inputs']['split_reference_sha256'] = file_hash(inputs/'split_reference.parquet')
        splits = make_splits(y, groups, args.seed, reference)
        selected_rows = [rows[i] | {'classifier_split':str(split)} for i,split in zip(selected,splits)]
        dataset = pa.Table.from_pylist(selected_rows).replace_schema_metadata(None)
        dataset = dataset.append_column('embedding', table['embedding'].take(pa.array(indices[selected])))
        pq.write_table(dataset, args.output/'labeled_embeddings.parquet', compression='zstd')
        manifest['data']={'labeled':int(valid.sum()), 'excluded':int((~valid).sum()), 'dimension':all_x.shape[1],
                          'available_labels':sum(r['label'] in CLASSES for r in rows),
                          'reserved_labeled':sum(r['label'] in CLASSES and r['split']=='evaluation' for r in rows),
                          'counts':dict(Counter(r['label'] for r in selected_rows)),
                          'splits':{s:{'documents':int((splits==s).sum()), 'domains':len(set(groups[splits==s])),
                                       'classes':dict(Counter(CLASSES[i] for i in y[splits==s]))}
                                    for s in ('train','validation','test')}}
        print(json.dumps(manifest['data']), flush=True); save()
        x = torch.as_tensor(all_x[indices[selected]], device=args.device)
        ty = torch.as_tensor(y, device=args.device)
        train_mask = torch.as_tensor(splits=='train',device=args.device)
        val_mask = torch.as_tensor(splits=='validation',device=args.device)
        x_train,y_train=x[train_mask],ty[train_mask];x_val=x[val_mask];y_val=y[splits=='validation']
        configs = configurations(args.seed)
        if args.trials: configs=configs[:args.trials]
        trials=[]; histories=[]; best=None; best_id=None
        for i,config in enumerate(configs):
            result,history = fit(config,args.seed,x_train,y_train,x_val,y_val,args.epochs,args.patience,args.batch_size)
            row={k:v for k,v in result.items() if k not in ('state_dict','validation')}
            row.update(trial=i, phase='sweep', validation_macro_f1=result['validation']['macro_f1'],
                       validation_log_loss=result['validation']['log_loss'])
            trials.append(row); histories.extend(dict(trial=i, **r) for r in history)
            print(json.dumps(row), flush=True)
            if best is None or (row['validation_macro_f1'],-row['validation_log_loss']) > (best['validation']['macro_f1'],-best['validation']['log_loss']):
                best=result;best_id=i
                torch.save(checkpoint(best,x.shape[1],embedding_manifest['model']),args.output/'model.pt')
            pq.write_table(pa.Table.from_pylist(trials),args.output/'sweep.parquet',compression='zstd')
            pq.write_table(pa.Table.from_pylist(histories),args.output/'history.parquet',compression='zstd')
        # Freeze selection before any test-set evaluation. Extra seeds are diagnostics,
        # never candidates selected on test performance; the saved model keeps the sweep seed.
        manifest['selected']={'trial':best_id,'config':best['config'],'seed':best['seed'],'epoch':best['epoch'],
                              'validation':best['validation'],'parameters':best['parameters']}
        save()
        fitted=[best]
        for seed in args.repeat_seeds:
            if seed==args.seed:continue
            result,history=fit(best['config'],seed,x_train,y_train,x_val,y_val,args.epochs,args.patience,args.batch_size)
            fitted.append(result)
            torch.save(checkpoint(result,x.shape[1],embedding_manifest['model']),args.output/f'repeat-seed{seed}.pt')
        evaluations=[]
        for result in fitted:
            model=build_model(x.shape[1],result['config']).to(args.device);model.load_state_dict(result['state_dict'])
            p=probabilities(model,x)
            ev={'seed':result['seed'],'epoch':result['epoch'], 'validation':result['validation'],
                'test':metrics(y[splits=='test'],p[splits=='test'])}
            sources=np.array([r['source'] for r in selected_rows])
            ev['test_by_source']={source:metrics(y[(splits=='test')&(sources==source)],p[(splits=='test')&(sources==source)])
                                  for source in ('document','domain','cluster')}
            evaluations.append(ev)
        model,saved=load_model(args.output/'model.pt',args.device)
        p_all=probabilities(model,torch.as_tensor(all_x[indices],device=args.device))
        inference=labels.replace_schema_metadata(None)
        classification_splits=np.array(['reserved_evaluation' if r['split']=='evaluation' else 'unlabeled' for r in rows],dtype=object)
        classification_splits[selected]=splits
        inference=inference.append_column('classifier_split',pa.array(classification_splits))
        for i,name in enumerate(CLASSES):inference=inference.append_column('p_'+name,pa.array(p_all[:,i]))
        inference=inference.append_column('prediction',pa.array([CLASSES[i] for i in p_all.argmax(1)]))
        pq.write_table(inference,args.output/'predictions.parquet',compression='zstd')
        test_mask=splits=='test'; test_y=y[test_mask]
        majority=np.zeros((len(test_y),3));majority[:,np.bincount(y[splits=='train']).argmax()]=1
        test_scores=[e['test']['macro_f1'] for e in evaluations]
        manifest['evaluation']={'runs':evaluations,'majority_test':metrics(test_y,majority),
                                'test_macro_f1_mean':float(np.mean(test_scores)),
                                'test_macro_f1_std':float(np.std(test_scores)),
                                'prediction_counts':dict(Counter(CLASSES[i] for i in p_all.argmax(1))),
                                'seed_variation_note':'Same domain split and selected configuration; variation is training seed only.'}
        manifest['status']='completed';manifest['finished_at']=datetime.now(timezone.utc).isoformat()
        manifest['outputs']={str(p.relative_to(args.output)):file_hash(p) for p in args.output.rglob('*') if p.is_file() and p.name!='manifest.json'}
        save();print(json.dumps({'selected':manifest['selected'],'evaluation':manifest['evaluation']}),flush=True)
    except BaseException as error:
        manifest.update(status='failed',error=f'{type(error).__name__}: {error}');save();raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('train')
    p.add_argument('--labels',type=Path,default=DEFAULT_LABELS)
    p.add_argument('--embeddings',type=Path,default=DEFAULT_EMBEDDINGS)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--split-reference',type=Path,help='Prior labeled_embeddings file; preserve domain partitions, hash-assign newly labeled domains')
    p.add_argument('--trials',type=int,help='Limit the sweep for a smoke run; default is 3 linear + 48 FFNs')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=15)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--repeat-seeds',type=int,nargs='*',default=[43,44])
    p=sub.add_parser('predict')
    p.add_argument('--embeddings',type=Path,default=DEFAULT_EMBEDDINGS)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    for p in sub.choices.values():p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; use --device cpu or run with GPU access')
    if args.action=='train':
        if min(args.epochs,args.patience,args.batch_size)<1 or (args.trials is not None and args.trials<1):parser.error('Training budgets must be positive')
        train(args)
    else:predict(args)


if __name__=='__main__':main()
