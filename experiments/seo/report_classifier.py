"""Summarize a completed embedding-classifier sweep."""

import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from embed_cluster import file_hash
from train_classifier import CLASSES


def summarize(run):
    manifest=json.loads((run/'manifest.json').read_text())
    if manifest['status']!='completed':raise ValueError('Run is not completed')
    selected=manifest['selected'];evaluation=manifest['evaluation'];test=evaluation['runs'][0]['test']
    trials=pq.read_table(run/'sweep.parquet').to_pylist()
    predictions=pq.read_table(run/'predictions.parquet').to_pylist()
    errors=[r for r in predictions if r['classifier_split']=='test' and r['label']!=r['prediction']]
    for r in errors:r['confidence']=max(r['p_'+name] for name in CLASSES)
    errors.sort(key=lambda r:-r['confidence'])
    pq.write_table(pa.Table.from_pylist(errors),run/'test_errors.parquet',compression='zstd')
    history=pq.read_table(run/'history.parquet').to_pylist()
    history=[r for r in history if r['trial']==selected['trial']]
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    cm=np.array(test['confusion_matrix']);norm=cm/cm.sum(1,keepdims=True)
    axes[0].imshow(norm,cmap='Blues',vmin=0,vmax=1)
    for i in range(3):
        for j in range(3):axes[0].text(j,i,f'{cm[i,j]:,}\n{norm[i,j]:.1%}',ha='center',va='center',color='white' if norm[i,j]>.55 else '#20343e')
    names=['Word salad','Legible but bad','Good text']
    axes[0].set(xticks=range(3),yticks=range(3),xticklabels=names,yticklabels=names,
                xlabel='Predicted class',ylabel='Assigned class',title='Test: unseen domains')
    axes[1].plot([r['epoch'] for r in history],[r['validation_macro_f1'] for r in history],color='#23794c')
    axes[1].axvline(selected['epoch'],color='#888',ls='--',label=f'Selected epoch {selected["epoch"]}')
    axes[1].set(xlabel='Epoch',ylabel='Validation macro F1',title='Selected configuration',ylim=(0,1))
    axes[1].legend();axes[1].grid(alpha=.2)
    fig.savefig(run/'results.png',dpi=160);plt.close(fig)
    dim=manifest['data']['dimension'];encoder=manifest['embedding_model']['id']
    split_note=next(note for note in manifest['notes'] if 'domain partitions preserved' in note or 'Fresh five-fold' in note)
    lines=['# Three-class embedding FFN','',
           f"The experiment uses {manifest['data']['labeled']:,} labeled documents with the saved {dim}-dimensional `{encoder}` vectors directly. Mixed, unsure, skipped and unlabeled records are excluded. Cluster, domain and individual labels are treated equally; only training-class frequency weighting is swept.",'',
           f"Selected model: **{test['macro_f1']:.3f} test macro F1**, {test['accuracy']:.1%} accuracy, versus {evaluation['majority_test']['macro_f1']:.3f} macro F1 from always predicting good text. Across three training seeds: {evaluation['test_macro_f1_mean']:.3f} ± {evaluation['test_macro_f1_std']:.3f} macro F1 (population standard deviation, fixed domains).",'',
           f"Of {manifest['data']['available_labels']:,} available labels, {manifest['data']['reserved_labeled']} remain in the original evaluation domains. They are regular labels, retained for future review rather than used in this sweep.",'', '## Method','',
           f"Model: {' → '.join(map(str,[dim,*selected['config']['hidden'],3]))}, ReLU between hidden layers, dropout {selected['config']['dropout']}, AdamW learning rate {selected['config']['lr']}, weight decay {selected['config']['weight_decay']}, class weights `{selected['config']['class_weight']}`. {selected['parameters']:,} parameters; selected epoch {selected['epoch']}; batch size {manifest['parameters']['batch_size']}. No PCA, UMAP, raw text, URL, domain or cluster ID is fed to the model.",'',
           'Swept 48 FFNs: hidden layers `[128]` / `[256,128]`; learning rate 0.001 / 0.003; dropout 0 / 0.3; weight decay 0.0001 / 0.01; class weights none / square-root inverse frequency / inverse frequency. Added three linear references. Maximum 100 epochs, patience 15. Every trial uses training seed 42. Validation macro F1 chooses configuration and epoch; validation log loss breaks ties. Seeds 43 and 44 repeat the chosen configuration for diagnostics, without choosing a seed by test score. `model.pt` retains the selected seed-42 checkpoint. No refit on validation/test records was done.','',
           split_note+' Registrable domains, including private suffixes, remain in exactly one partition. All original evaluation domains remain reserved, including any stage 1 assignments in them. The previous 80-document review queue stays unmodified and is excluded from train/validation/test selection.','',
           '| Partition | Documents | Domains | Word salad | Legible bad | Good |','|---|---:|---:|---:|---:|---:|']
    for split,r in manifest['data']['splits'].items():
        lines.append(f"| {split} | {r['documents']:,} | {r['domains']:,} | {r['classes']['word_salad']} | {r['classes']['legible_bad']} | {r['classes']['good_text']:,} |")
    lines+=['','## Test results','','| Class | Precision | Recall | F1 | Documents |','|---|---:|---:|---:|---:|']
    for name,r in test['classes'].items():lines.append(f"| {name} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1-score']:.3f} | {r['support']:.0f} |")
    lines+=['','| Label origin | Test documents | Macro F1 | Word-salad F1 | Legible-bad F1 |','|---|---:|---:|---:|---:|']
    for name,r in evaluation['runs'][0]['test_by_source'].items():
        if r:
            macro=f"{r['macro_f1']:.3f}" if all(v['support'] for v in r['classes'].values()) else '— (class absent)'
            salad=f"{r['classes']['word_salad']['f1-score']:.3f}" if r['classes']['word_salad']['support'] else '—'
            bad=f"{r['classes']['legible_bad']['f1-score']:.3f}" if r['classes']['legible_bad']['support'] else '—'
            lines.append(f"| {name} | {r['documents']} | {macro} | {salad} | {bad} |")
    lines+=['','## Interpretation','',
           'This is agreement with the current assigned labels, not a verified estimate of corpus-wide filtering quality. Most labels came from whole-domain or whole-cluster assignments. The cluster partition was also fitted jointly before this split, so these results do not establish independent family generalization. Cross-domain templates or campaigns may still overlap.','',
           'The individually reviewed subset has no legible-bad test examples in this split, so its three-class macro F1 is not reported in the table. Fixed-class metrics in the machine-readable manifest use zero for absent classes. Individually reviewed test examples are a small diagnostic subset (especially legible-bad); their scores are not precise class-performance estimates. Clusters contribute many easy examples from the starter families. Examine errors by label origin before choosing a filtering threshold. No labels were revised from model output and no documents were removed.','',
           f"There are {len(errors)} test disagreements. Confident disagreements are in `test_errors.parquet`; all 100k original working-pool predictions and probabilities are in `predictions.parquet`. Probabilities are uncalibrated. Predictions for mixed/unlabeled records are not new annotations.",'',
           '## Sweep leaders','','| Trial | Hidden | LR | Dropout | Weight decay | Weighting | Val macro F1 |','|---:|---|---:|---:|---:|---|---:|']
    for r in sorted(trials,key=lambda r:(-r['validation_macro_f1'],r['validation_log_loss']))[:10]:
        c=r['config'];lines.append(f"| {r['trial']} | {c['hidden']} | {c['lr']} | {c['dropout']} | {c['weight_decay']} | {c['class_weight']} | {r['validation_macro_f1']:.3f} |")
    linear=max((r for r in trials if not r['config']['hidden']),key=lambda r:r['validation_macro_f1'])
    lines+=['',f"Best linear reference: validation macro F1 {linear['validation_macro_f1']:.3f}. Total optimizer/evaluation time across the 51 sweep trials: {sum(r['seconds'] for r in trials):.1f} seconds on {manifest['hardware']['name']}.",'',
            '## Artifacts and reproduction','',
            '`model.pt` contains the PyTorch state dictionary, class order, network configuration, best epoch and pinned embedding-model specification. `labeled_embeddings.parquet` freezes the actual training labels, vectors and domain partitions. `inputs/labels.parquet` preserves the complete original annotations. The manifest records source/model revisions, checksums, packages and seeds. See `experiments/seo/CLASSIFIER.md` for train/predict commands.','']
    (run/'report.md').write_text('\n'.join(lines))
    shutil.copyfile(Path(__file__),run/'inputs/report_classifier.py')
    manifest['outputs'].update({str(p.relative_to(run)):file_hash(p) for p in [run/'results.png',run/'test_errors.parquet',run/'report.md',run/'inputs/report_classifier.py']})
    (run/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(run/'report.md')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path)
    summarize(parser.parse_args().run)
