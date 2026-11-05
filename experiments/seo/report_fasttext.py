"""Matched classifier evaluation and retrospective writing-audit transfer checks."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil

import fasttext
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from train_fasttext import (ROOT,CLASSES,SAMPLES,file_hash,save_json,normalize,
                            logits_and_probabilities,metrics)

AUDIT = ROOT/'artifacts/seo-filtering/gemma2-cluster-distributions-v1/audited_scores.parquet'
GEMMA = ROOT/'artifacts/seo-filtering/ffn-gemma2-v1-100k/decisions.parquet'


def validation_cutoff(rows, risk):
    """Max recall at <=1% non-word-salad flags on canonical validation only."""
    word = np.array([r['label']=='word_salad' for r in rows])
    best = None
    # Include the abstain-all rule. Strict > makes ties conservative.
    for cut in [float(risk.max())]+sorted(set(map(float,risk))):
        flags = risk > cut
        if int((flags & ~word).sum()) > int(.01*int((~word).sum())): continue
        score = (int((flags & word).sum()),-int((flags & ~word).sum()),cut)
        if best is None or score > best[0]: best = (score,cut)
    return {'cutoff':best[1],'operator':'>','validation_word_salad':int(word.sum()),
            'validation_non_word':int((~word).sum()),
            'validation_word_flagged':best[0][0],'validation_non_word_flagged':-best[0][1]}


def writing_metrics(rows, logits, p, cutoff):
    mask = np.array([r['writing'] in ('coherent','word_salad') for r in rows])
    rows = [r for r,m in zip(rows,mask) if m]; logits = logits[mask]; p = p[mask]
    if not rows: return None
    word = np.array([r['writing']=='word_salad' for r in rows])
    content = np.array([r['quality']=='content_bearing' for r in rows]) & ~word
    risk = logits[:,0]-logits[:,2]
    def counts(flag):
        return {'word_salad_caught':int((flag&word).sum()),
                'coherent_flagged':int((flag&~word).sum()),
                'content_bearing_flagged':int((flag&content).sum())}
    return {'documents':len(rows),'word_salad':int(word.sum()),'coherent':int((~word).sum()),
        'content_bearing':int(content.sum()),
        'roc_auc_word_minus_good':float(roc_auc_score(word,risk)) if len(set(word))==2 else None,
        'average_precision_word_minus_good':float(average_precision_score(word,risk)) if word.any() else None,
        'argmax_word_salad':counts(p.argmax(1)==0),'argmax_non_good':counts(p.argmax(1)!=2),
        'validation_margin_gate':counts(risk>cutoff)}


def report(run, samples_path, audit_path, gemma_path, output=None):
    output = output or run/'evaluation'; output.mkdir(parents=True,exist_ok=False)
    manifest = json.loads((run/'manifest.json').read_text())
    if manifest['status']!='completed': raise ValueError('Training is incomplete')
    paths = {'run_manifest':run/'manifest.json','samples':samples_path,'audit':audit_path,'gemma':gemma_path}
    inputs = {k:{'path':str(p.resolve()),'sha256':file_hash(p)} for k,p in paths.items()}
    for name,digest in manifest['outputs'].items():
        if file_hash(run/name)!=digest: raise ValueError(f'Run artifact changed: {name}')
    rows = pq.read_table(run/'labeled_texts.parquet').to_pylist()
    test = [r for r in rows if r['classifier_split']=='test']
    val = [r for r in rows if r['classifier_split']=='validation']
    fitting_domains = {r['split_group'] for r in rows if r['classifier_split'] in ('train','validation')}
    audit = pq.read_table(audit_path).to_pylist()
    labels = pq.read_table(run/'inputs/labels.parquet').to_pylist()
    labels_by_sample = {r['sample_id']:r for r in labels}
    source = pq.read_table(samples_path,columns=['original_id','sample_id','text'])
    positions = {key:i for i,key in enumerate(source['sample_id'].to_pylist())}
    audit_sources = source.take(pa.array([positions[r['sample_id']] for r in audit])).to_pylist()
    reference_by_id = {r['doc_id']:r for r in rows}
    for r,s in zip(audit,audit_sources):
        annotation = labels_by_sample[r['sample_id']]
        r.update(doc_id=s['original_id'],split_group=annotation['split_group'],
                 fitting_domain=annotation['split_group'] in fitting_domains,
                 classifier_split=reference_by_id.get(s['original_id'],{}).get('classifier_split',
                     'reserved_evaluation' if annotation['split']=='evaluation' else 'unlabeled'))
    if len({r['sample_id'] for r in audit})!=len(audit): raise ValueError('Duplicate audit samples')
    texts = [normalize(r['text']) for r in audit_sources]
    known_hashes = {file_hash_value(r['normalized_text']) for r in rows if r['classifier_split'] in ('train','validation')}
    for r,text in zip(audit,texts): r['fitting_text_duplicate'] = file_hash_value(text) in known_hashes
    # Record the evaluation protocol and input hashes before looking at predictions.
    protocol = {'inputs':inputs,'cohorts':{'all':'All archived audit pages; overlap reported',
        'unseen_domains':'Exclude all classifier train/validation domains and exact normalized fitting texts'},
        'threshold':'Word-minus-good raw margin > cutoff, selected on canonical validation labels at <=1% non-word false flags',
        'selection':'Models and feature-family winners already frozen by canonical validation; no selection on this report',
        'limitations':'Retrospective assistant writing judgments, targeted/score-stratified samples, all Gemma-retained; domain separation does not establish unseen campaigns or unbiased corpus prevalence.'}
    save_json(output/'protocol.json',protocol)
    models = {'fasttext_selected':run/'model.bin'}
    models.update({'fasttext_'+name:run/(name+'.bin') for name in manifest['feature_winners']})
    models.update({f'fasttext_seed{seed}':run/f'repeat-seed{seed}.bin'
                   for seed in manifest['parameters']['repeat_seeds'] if seed!=manifest['parameters']['seed']})
    results = {}; scored = []; test_scores = []
    unseen_mask = np.array([not r['fitting_domain'] and not r['fitting_text_duplicate'] for r in audit])
    cohorts = {'all':np.ones(len(audit),dtype=bool),'unseen_domains':unseen_mask}
    for origin in sorted({r['audit_origin'] for r in audit}):
        cohorts['unseen_'+origin] = unseen_mask & np.array([r['audit_origin']==origin for r in audit])
    gemma_by_id = {r['sample_id']:r for r in pq.read_table(gemma_path).to_pylist()}
    for name,path in list(models.items())+[('gemma',gemma_path)]:
        if name=='gemma':
            def get(rr):
                zz = np.array([[gemma_by_id[r['sample_id']]['logit_'+c] for c in CLASSES] for r in rr])
                pp = np.exp(zz-zz.max(1,keepdims=True)); pp /= pp.sum(1,keepdims=True)
                return zz,pp
            z_val,p_val=get(val); z_test,p_test=get(test); z_audit,p_audit=get(audit)
        else:
            model=fasttext.load_model(str(path))
            z_val,p_val=logits_and_probabilities(model,[r['normalized_text'] for r in val])
            z_test,p_test=logits_and_probabilities(model,[r['normalized_text'] for r in test])
            z_audit,p_audit=logits_and_probabilities(model,texts)
        gate=validation_cutoff(val,z_val[:,0]-z_val[:,2])
        results[name]={'model_sha256':file_hash(path),'validation':metrics(val,p_val),
            'test':metrics(test,p_test),'gate':gate,
            'audit':{cohort:writing_metrics([r for r,m in zip(audit,mask) if m],z_audit[mask],p_audit[mask],gate['cutoff'])
                     for cohort,mask in cohorts.items()}}
        results[name]['unseen_by_cluster']={str(c):writing_metrics(
            [r for r,m in zip(audit,unseen_mask & np.array([r['cluster']==c for r in audit])) if m],
            z_audit[unseen_mask & np.array([r['cluster']==c for r in audit])],
            p_audit[unseen_mask & np.array([r['cluster']==c for r in audit])],gate['cutoff'])
            for c in sorted({r['cluster'] for r in audit})}
        if name=='fasttext_selected':
            # Inference-only perturbation: same tokens, global order randomized.
            shuffled=[]
            for r in test:
                tokens=r['normalized_text'].split(); random.Random(r['doc_id']).shuffle(tokens)
                shuffled.append(' '.join(tokens))
            _,p_shuffle=logits_and_probabilities(model,shuffled)
            results[name]['shuffled_test']=metrics(test,p_shuffle)
            results[name]['shuffle_prediction_changes']=int((p_test.argmax(1)!=p_shuffle.argmax(1)).sum())
        for i,r in enumerate(audit):
            scored.append(r | {'model':name,'prediction':CLASSES[int(p_audit[i].argmax())],
                'word_good_margin':float(z_audit[i,0]-z_audit[i,2]),
                'validation_gate_flag':bool(z_audit[i,0]-z_audit[i,2]>gate['cutoff'])} |
                {'p_'+c:float(p_audit[i,j]) for j,c in enumerate(CLASSES)})
        for i,r in enumerate(test):
            test_scores.append({k:r[k] for k in ('doc_id','sample_id','label','source','split_group')} |
                {'model':name,'prediction':CLASSES[int(p_test[i].argmax())],
                 'word_good_margin':float(z_test[i,0]-z_test[i,2])})
        if name!='gemma': del model
    pq.write_table(pa.Table.from_pylist(scored),output/'audit_predictions.parquet',compression='zstd')
    pq.write_table(pa.Table.from_pylist(test_scores),output/'test_predictions.parquet',compression='zstd')
    save_json(output/'results.json',results)
    selected=results['fasttext_selected'];unseen=selected['audit']['unseen_domains']
    counts=unseen['argmax_word_salad'];rejected=unseen['argmax_non_good']
    loan=selected['unseen_by_cluster'].get('139')
    loan_note=(f"Of these detections, {loan['argmax_word_salad']['word_salad_caught']} are in the loan cluster. "
               f"Outside loans it catches {counts['word_salad_caught']-loan['argmax_word_salad']['word_salad_caught']}/"
               f"{unseen['word_salad']-loan['word_salad']} word salads. " if loan else '')
    lines=['# fastText versus the frozen Gemma classifier','',
        f"The selected fastText model flags {counts['word_salad_caught']}/{unseen['word_salad']} audited word-salad pages on unseen domains. "
        f"It flags {counts['coherent_flagged']}/{unseen['coherent']} coherent pages as word salad "
        f"({rejected['coherent_flagged']}/{unseen['coherent']} as any non-good class), including "
        f"{rejected['content_bearing_flagged']}/{unseen['content_bearing']} content-bearing pages. "
        +loan_note+
        f"Its margin AUC is {unseen['roc_auc_word_minus_good']:.3f}, versus Gemma's {results['gemma']['audit']['unseen_domains']['roc_auc_word_minus_good']:.3f}. "
        'This result does not establish that sentence structure was learned independently of topics/templates.','',
        'Same 12,762 canonical labels and domain partitions; 7,664 training, 2,552 validation, 2,546 test. '
        'All models use complete text. fastText learns its own supervised word/ngram vectors from scratch. '
        'No archived writing observations enter fitting, hyperparameter selection, or threshold selection.','',
        '## Canonical held-out test','',
        '| Model | Validation macro F1 | Test macro F1 | Word-salad precision / recall |',
        '|---|---:|---:|---|']
    for name,r in results.items():
        w=r['test']['classes']['word_salad']
        lines.append(f"| {name} | {r['validation']['macro_f1']:.4f} | {r['test']['macro_f1']:.4f} | {w['precision']:.3f} / {w['recall']:.3f} |")
    parameters=manifest['parameters']
    lines += ['',f"Selected configuration: `{json.dumps(manifest['selected']['config'])}`; {parameters['epochs']} epochs, {parameters['dim']} dimensions, {parameters['bucket']:,} hashing buckets, minCount=2, softmax, no class weighting. Seed {parameters['seed']}; 12 threads. See manifest for actual run parameters and checksums.",
        '', '## Archived writing audits on unseen domains','',
        'Exclude every train/validation domain and exact normalized fitting text. Mixed writing is excluded from binary metrics. '
        'Coherent includes readable promotion and functional text; it does not imply good NTP content. '
        'These pages were selected from Gemma-retained clusters, so Gemma argmax catches no word salad by construction. '
        'This is a retrospective challenge set, not a prevalence estimate or a fresh blind benchmark.','',
        '| Model | Word salad / coherent | Word argmax: caught / coherent flagged | Non-good argmax: caught / coherent rejected | Margin AUC | Validation gate: caught / coherent flagged |',
        '|---|---|---|---|---:|---|']
    for name,r in results.items():
        a=r['audit']['unseen_domains']; w=a['argmax_word_salad']; b=a['argmax_non_good']; g=a['validation_margin_gate']
        lines.append(f"| {name} | {a['word_salad']} / {a['coherent']} | {w['word_salad_caught']} / {w['coherent_flagged']} | {b['word_salad_caught']} / {b['coherent_flagged']} | {a['roc_auc_word_minus_good']:.3f} | {g['word_salad_caught']} / {g['coherent_flagged']} |")
    lines += ['', 'The margin gate is frozen using canonical validation only: maximize word-salad recall with at most 1% flags among other canonical labels. '
        'Its observed transfer false-positive rate can exceed 1%; no cutoff is adjusted on these audits.',
        '', '## Selected-model transfer by inspected cluster','',
        '| Cluster | Word / coherent | Word argmax caught / coherent flags | Non-good caught / coherent rejected | Margin AUC |',
        '|---|---|---|---|---|']
    for cluster,a in selected['unseen_by_cluster'].items():
        if a is None: continue
        w=a['argmax_word_salad'];b=a['argmax_non_good'];auc=a['roc_auc_word_minus_good']
        lines.append(f"| {cluster} | {a['word_salad']} / {a['coherent']} | {w['word_salad_caught']} / {w['coherent_flagged']} | {b['word_salad_caught']} / {b['coherent_flagged']} | {format(auc,'.3f') if auc is not None else '—'} |")
    lines += ['', '## Order sensitivity and limits','',
        f"Randomly shuffling each test document's normalized tokens changes {selected['shuffle_prediction_changes']}/{len(test)} predictions; macro F1 becomes {selected['shuffled_test']['macro_f1']:.4f} from {selected['test']['macro_f1']:.4f}. "
        'This tests sensitivity to local order at inference, not a causal separation of syntax and topic. '
        'Word n-grams can still learn topic, domain and campaign markers. Character n-grams primarily expose spelling/morphology.',
        '',f"Archived audit: {len(audit)} pages; {int(unseen_mask.sum())} pass unseen-domain/text checks; writing counts {dict(Counter(r['writing'] for r in audit))}. "
        'The sample is targeted and partly score-stratified, with subjective assistant judgments. Canonical domain/cluster labels may be noisy and campaign/template overlap remains. '
        'A source revision, dataset licenses, preprocessing, seeds, package versions, input hashes and model hashes are recorded. '
        'No annotations or corpus partitions were changed.',
        '', 'Sources: [fastText supervised tutorial](https://fasttext.cc/docs/en/supervised-tutorial.html), '
        '[supervised sentence-vector implementation](https://github.com/facebookresearch/fastText/blob/v0.9.2/src/fasttext.cc).','']
    (output/'report.md').write_text('\n'.join(lines))
    shutil.copyfile(__file__,output/Path(__file__).name)
    save_json(output/'manifest.json',{'status':'completed','inputs':inputs,
        'outputs':{p.name:file_hash(p) for p in output.iterdir() if p.is_file()}})
    print(json.dumps({name:{'test_macro_f1':r['test']['macro_f1'],'unseen_audit':r['audit']['unseen_domains']}
                      for name,r in results.items()},indent=2))


def file_hash_value(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--samples',type=Path,default=SAMPLES);p.add_argument('--audit',type=Path,default=AUDIT)
    p.add_argument('--gemma',type=Path,default=GEMMA);args=p.parse_args()
    report(args.run,args.samples,args.audit,args.gemma,args.output)
