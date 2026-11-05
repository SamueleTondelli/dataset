"""Evaluate paired n-gram losses on held-out labels and residual writing audits."""

import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import random
import shutil

import kenlm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve
from threadpoolctl import threadpool_limits

from train_ngram import (DEFAULT,AUDIT,DECISIONS,PAIRS,file_hash,normalize,save,write,
                         unigram_losses,score_ids,binary_metrics,paired_score)

OLD=AUDIT.parent/'gemma2-cluster-score-audit-v1'
TITLES={4:'Gambling',22:'Betting',56:'Dating/scrapes',84:'Recipes',103:'Medical',139:'Loans',
        140:'Property',148:'Anime/toys',198:'Malware',200:'Downloads',204:'Windows/code',
        228:'Trading',245:'COVID news',252:'Politics'}
COLORS={'coherent':'#268658','word_salad':'#ce4738','mixed':'#8e65ad'}


def audit_texts():
    return {r['sample_id']:r for folder in [AUDIT,OLD,OLD/'fresh_transfer']
            for r in pq.read_table(folder/'review_documents.parquet').to_pylist()}


def features(r,good,bad,order):
    contrast=r[f'{good}_{order}']-r[f'{bad}_{order}'];unigram=r[f'{good}_1']-r[f'{bad}_1']
    return {'salad_lm':-r[f'{bad}_{order}'],'good_lm':r[f'{good}_{order}'],
            'paired_lm':contrast,'unigram_difference':unigram,'context_residual':contrast-unigram}


def shuffled_diagnostic(output):
    selected=json.loads((output/'classifier.json').read_text())['selected'];good,bad=PAIRS[selected['pair']];order=selected['order']
    models={f'{name}_{order}':kenlm.Model(str(output/'models'/f'{name}-{order}.bin')) for name in [good,bad]}
    sp=spm.SentencePieceProcessor(model_file=str(output/'sentencepiece.model'))
    evaluation=pq.read_table(output/'evaluation_documents.parquet').to_pylist()
    score={r['sample_id']:r for r in pq.read_table(output/'evaluation_scores.parquet').to_pylist()}
    pool={r['sample_id']:r for r in pq.read_table(output/'pool_scores.parquet').to_pylist()}
    audit=pq.read_table(AUDIT/'audited_scores.parquet').to_pylist();texts=audit_texts()
    examples=[r|{'cohort':r['classifier_split'],'writing':r['label']} for r in evaluation if not r['audit_domain']]
    examples += [texts[r['sample_id']]|{'normalized_text':normalize(texts[r['sample_id']]['text']),
        'cohort':'residual_audit','writing':r['writing']} for r in audit]
    result=[]
    for r in examples:
        original=score.get(r['sample_id'],pool.get(r['sample_id']));words=r['normalized_text'].split()
        seed=int.from_bytes(hashlib.sha256(('42:'+r['sample_id']).encode()).digest()[:8],'big')
        random.Random(seed).shuffle(words)
        shuffled=score_ids(sp.encode(' '.join(words)),models,{})
        result.append({'sample_id':r['sample_id'],'cohort':r['cohort'],'writing':r['writing'],
            'original_tokens':original['tokens'],'shuffled_tokens':shuffled['tokens'],
            'good_loss_increase':shuffled[f'{good}_{order}']-original[f'{good}_{order}'],
            'salad_loss_increase':shuffled[f'{bad}_{order}']-original[f'{bad}_{order}'],
            'paired_score_change':(shuffled[f'{good}_{order}']-shuffled[f'{bad}_{order}'])-(original[f'{good}_{order}']-original[f'{bad}_{order}'])})
    write(output/'word_shuffle_diagnostic.parquet',result)
    summary=[]
    for cohort in ['validation','test','residual_audit']:
        for writing in sorted({r['writing'] for r in result if r['cohort']==cohort}):
            group=[r for r in result if r['cohort']==cohort and r['writing']==writing]
            summary.append({'cohort':cohort,'writing':writing,'documents':len(group),
                **{name:float(np.median([r[name] for r in group])) for name in ['good_loss_increase','salad_loss_increase','paired_score_change']}})
    write(output/'word_shuffle_summary.parquet',summary)
    print('Word-shuffle diagnostic',json.dumps(summary),flush=True)


def markdown_report(output,manifest,selected,metrics,cluster_rows,summary,variants):
    evaluated=pq.read_table(output/'evaluation.parquet').to_pylist()
    test=next(r for r in evaluated if r['pair']==selected['pair'] and r['order']==selected['order'] and r['split']=='test' and r['operating_point']=='macro_f1')
    sweep=pq.read_table(output/'sweep.parquet').to_pylist()
    feature=lambda cohort,name:next(r for r in metrics if r['cohort']==cohort and r['cluster']==-1 and r['feature']==name)
    lines=['# SentencePiece language-model classifier: first experiment','',
        'A small paired n-gram classifier learns useful word-salad patterns without a neural network. It performs well on the existing domain-held-out labels, but its selected operating point recovers only the loan-family residuals in our harder writing audit. Adding classifier-predicted training examples improves residual diversity, including software-download stitching, at the cost of two coherent promotional flags. This is evidence for useful local statistical patterns, not recovery of a universal generator algorithm.','',
        '## Training and frozen evaluation protocol','',
        '- Binary target: word_salad versus good_text. Legible_bad is excluded from fitting and model selection; a negative prediction means not_word_salad, not a quality guarantee. Existing cluster, domain and document assignments are all regular labels. No label store changes.','- Shared SentencePiece BPE vocabulary: 4,096 pieces, byte fallback, NFKC/lowercase/whitespace normalization. Fit only on the approximately equal-byte existing-label training classes. One thread and fixed input order; tokenizer reused by every LM.','- Preserve the Gemma classifier registrable-domain train/validation/test splits and original reserved evaluation domains. Exclude all 288 domains in the archived writing audit from both LM fitting and validation selection.','- Before fitting, check normalized exact text and approximate near copies against validation/test/audit pages using bottom-64 five-word-shingle Jaccard >=0.8. No candidates were removed. This does not establish independence of campaigns or generator/template families.','- Train modified Kneser-Ney 3-grams and 5-grams. The same single-token vocabulary prior makes every ordinary SentencePiece token known in both classes, preventing asymmetric OOV treatment. Invalid discount count estimates use KenLM’s documented fallback (0.5, 1, 1.5); actual fallback events remain in each model log.','- Each complete normalized document is an independent training line; the plaintext files required by KenLM are temporary. Durable datasets, predictions and audit tables are Parquet; models are SentencePiece/KenLM binaries.','- Good-text documents are drawn in seeded domain-round-robin order. Compare equal-byte labeled classes, a larger good reference with the same labeled word-salad corpus, and equal-byte good/augmented-salad corpora. The last two share the same good LM and isolate the effect of adding teacher predictions.','- Augmentation uses only 989 previously unannotated, teacher-predicted word salads on eligible training domains. All explicit annotations, including mixed and skip, take precedence. No validation, test, reserved or audit domains enter augmentation.','- Six configurations: two orders times three corpus pairs. Select by validation average precision, breaking ties by ROC AUC and simpler order. Freeze macro-F1 threshold on validation; also report a separate validation <=1% good false-positive operating point. Test and writing-audit results never select a model or threshold. No corpus filtering was applied.','',
        '| Corpus | Documents | Domains | Normalized UTF-8 MB |','|---|---:|---:|---:|']
    for name,r in manifest['corpora'].items():lines.append(f"| {name} | {r['documents']} | {r['domains']} | {r['normalized_utf8_bytes']/1e6:.3f} |")
    lines += ['', '## Selected classifier','',
        f"Validation selected **{selected['order']}-grams, {selected['pair']}**: the 358-document labeled word-salad LM and the larger 3,205-document good-text LM. Score is **H_good − H_salad**, in bits per shared SentencePiece token, including one EOS per document. Larger scores mean the word-salad model predicts the text relatively better. The validation diagnostic cutoff is {selected['threshold']:.6f}; it is not a proposed global data-cleaning policy.",'',
        f"On **{test['documents']:,} test documents from unseen domains**, outside all audit domains: **{test['word_caught']}/{test['word_salad']} word salads detected**, **{test['good_flagged']}/{test['good_text']:,} good pages flagged**. Precision {test['word_precision']:.1%}, recall {test['word_recall']:.1%}, binary macro F1 {test['macro_f1']:.4f}, ROC AUC {test['roc_auc']:.4f}, average precision {test['average_precision']:.4f}. Mostly propagated labels and related generator families limit interpretation; this is not a new manually verified corpus-purity benchmark.",'',
        '| Pair | Order | Validation AP | Test AP | Test word caught / good flagged |','|---|---:|---:|---:|---|']
    for s in sweep:
        t=next(r for r in evaluated if r['pair']==s['pair'] and r['order']==s['order'] and r['split']=='test' and r['operating_point']=='macro_f1')
        lines.append(f"| {s['pair']} | {s['order']} | {s['validation_average_precision']:.4f} | {t['average_precision']:.4f} | {t['word_caught']}/{t['word_salad']}; {t['good_flagged']}/{t['good_text']} |")
    lines += ['', '## Does sequence modeling add anything?','',
        '| Score | Test ROC AUC | Test AP | Residual-audit AP |','|---|---:|---:|---:|']
    for name in ['salad_lm','good_lm','unigram_difference','paired_lm','context_residual','gemma_score']:
        t=feature('test',name);a=feature('residual_audit',name)
        lines.append(f"| {name} | {t['roc_auc']:.4f} | {t['average_precision']:.4f} | {a['average_precision']:.4f} |")
    lines += ['', 'Word-salad loss alone is a weak detector here: test AP is 0.285, versus 0.947 for the loss difference. The unigram difference already reaches 0.913 AP, so vocabulary contributes strongly; 3-gram context improves AP but does not establish algorithm discovery. Context residual is paired n-gram score minus paired unigram score, a diagnostic subtraction of the vocabulary-only signal. It is not fitted as a new classifier. Gemma margin uses exactly the same evaluated documents and binary target for this table; it is not a comparison of binary LM macro F1 with the earlier three-class FFN macro F1.','',
        'As an exploratory order-sensitivity check after selection, whitespace-delimited words were deterministically shuffled and re-tokenized. On the test set, median good-LM loss rises by 1.80 bits/token for good text and 0.93 for labeled word salad. On the residual audit, the corresponding medians are 1.79 for coherent text and 1.81 for word salad. This perturbation preserves lexical inventory approximately but destroys word order; token counts can change. It does not demonstrate recovery of a generator, and residual stitching can retain strong local phrase structure. Full summaries are in word_shuffle_summary.parquet.','',
        '![Training comparison](results.png)','','## Harder test: word salads Gemma retained','',
        'These are the same 328 archived writing observations: 47 word salads, 276 coherent documents and five mixed. All their domains are excluded from LM training and calibration. The writing annotations were inherited unchanged, and were not used to choose configurations or cutoffs. The sample was targeted/score-stratified under earlier studies and is conditioned on Gemma retention, so it is neither a fresh random sample nor a corpus-prevalence estimate.','',
        f"The validation-selected model flags **{summary['default']['word_caught']}/47 word salads and {summary['default']['good_flagged']}/276 coherent pages**. Every catch is in the loan cluster: 23/24 word salads there, 0/105 coherent flags. It still misses the previously identified high-confidence loan/library-stitching page at usdrignanese.it. It does not detect the inspected download, dating, betting or anime salads at this cutoff.",'',
        '| Cluster/topic | Word / coherent / mixed reviewed | Selected LM word caught; coherent flagged | Selected LM / unigram / Gemma AUC |','|---|---|---|---|']
    for r in cluster_rows:
        auc=' / '.join('n/a' if r[k] is None else f"{r[k]:.3f}" for k in ['lm_auc','unigram_auc','gemma_auc'])
        lines.append(f"| {r['cluster']}: {r['topic']} | {r['word_salad']}/{r['coherent']}/{r['mixed']} | {r['lm_word_caught']}/{r['word_salad']}; {r['lm_coherent_flagged']}/{r['coherent']} | {auc} |")
    lines += ['', 'Within-cluster ordering remains useful even where all scores lie below the diagnostic cutoff: selected-LM AUC is 1.0 on the small betting/gambling samples and 0.833 on downloads. It is only 0.20 on dating and 0.781 on anime, below Gemma there. These scores can be examined as cluster-specific distributions; the run does not choose new cluster thresholds from these audit labels. The separate validation-1%-FPR threshold catches no additional audit word salads, but flags five coherent pages; its validation error budget does not transfer automatically.','',
        '## Adding classifier predictions','',
        'The augmented 3-gram model was not selected by the original validation criterion, so it remains a separate exploratory variant, not a replacement chosen after looking at the audit. It uses the same 10.05 MB good reference as the selected model, adding 989 predicted word salads to the 358 existing labeled examples.','',
        '| Variant, selected order | Residual word caught /47 | Coherent flagged /276 | Residual AP |','|---|---:|---:|---:|']
    for v in variants:
        if v['cluster']==-1:lines.append(f"| {v['pair']} | {v['word_caught']} | {v['good_flagged']} | {v['average_precision']:.4f} |")
    lines += ['', 'The augmented variant catches 28/47 residual word salads: the same 23 loans, four of six downloads, and one of two gambling pages. Its two coherent flags are readable broker promotion and a personal-loan request/promotional page; no substantive audit page is flagged at its frozen validation threshold. It still catches none of the inspected anime/dating/betting word salads. These small, known audit groups cannot validate a universal filter or justify choosing this variant as a new champion without a fresh check.','',
        '![Likelihoods by cluster](cluster_likelihoods.png)','','![Within-cluster ranking](cluster_rankings.png)','','## Saved outputs and practical limits','',
        f"Scored all 100,000 working-pool documents. The selected classifier marks {summary['pool_predictions'].get('word_salad',0):,} word-salad candidates, including {summary['new_word_predictions_on_gemma_retained']:,} currently retained by Gemma. These are model outputs, not new verified labels. The original 50k SEO discovery material was not silently added to this training set. No dataset partition, label store, existing model or retention decision was changed.",'',
        'This experiment supports the paired-LM idea as an inexpensive complementary score, especially for some template/spinning families. It does not support using low word-salad perplexity alone, nor show that this short-context model can distinguish all kinds of stitching from natural prose. The remaining gaps point to missing negative-family coverage and/or a need for longer context. A shared-tokenizer GRU would be a reasonable later comparison, but was not trained in this run.','',
        '- `classifier.json` and `sentencepiece.model`: selected configuration, calibration and shared tokenizer.','- `models/good_augmented-3.bin` and `models/salad_gold-3.bin`: selected paired LMs; other trained alternatives are retained separately.','- `pool_scores.parquet`: all 100k IDs, per-model losses, unigram losses, three paired scores and selected binary predictions.','- `evaluation.parquet`, `sweep.parquet`, `feature_metrics.parquet`: domain-held-out results and baselines.','- `residual_audit_scores.parquet`, `cluster_results.parquet`, `audit_variant_comparison.parquet`, `review.html`: archived writing evidence and scores.','- `word_shuffle_diagnostic.parquet`, `word_shuffle_summary.parquet`: exploratory word-order perturbation.','- `training_documents.parquet`, `evaluation_documents.parquet`, `unigrams.parquet`, `manifest.json`, `validation.json`, `inputs/`: reproducible training corpora, source IDs, provenance, hashes, packages and code.','',
        'See experiments/seo/NGRAM.md for training, scoring new documents and reproduction commands. Source data are FineWeb2 ita_Latn/train revision af9c13333eb981300149d5ca60a8e9d659b276b9 (ODC-By 1.0/Common Crawl terms); SentencePiece is 0.2.1 (Apache-2.0), KenLM 0.3.0 (LGPL-2.1-or-later core, bundled license exceptions). Source documents are archived human web data; the vocabulary prior and diagnostic word shuffling are explicitly recorded algorithmic transformations, not newly generated training articles.']
    (output/'report.md').write_text('\n'.join(lines)+'\n')


def report(output):
    selected=json.loads((output/'classifier.json').read_text())['selected'];order=selected['order'];good,bad=PAIRS[selected['pair']]
    manifest=json.loads((output/'manifest.json').read_text())
    pool=pq.read_table(output/'pool_scores.parquet').to_pylist();pool_lookup={r['sample_id']:r for r in pool}
    decisions={r['sample_id']:r for r in pq.read_table(DECISIONS).to_pylist()}
    audit=pq.read_table(AUDIT/'audited_scores.parquet').to_pylist()
    texts=audit_texts();training=pq.read_table(output/'training_documents.parquet').to_pylist()
    fit_domains={r['split_group'] for r in training}
    assert not fit_domains.intersection(r['domain'] for r in audit)
    review=[]
    for r in audit:
        s=pool_lookup[r['sample_id']];d=decisions[r['sample_id']]
        assert d['prediction']=='good_text'
        review.append(r|s|features(s,good,bad,order)|{'gemma_score':d['logit_word_salad']-d['logit_good_text'],
            'lm_flag':s['score']>selected['threshold'],'lm_1pct_flag':s['score']>selected['high_precision_threshold'],
            'fitting_domain':r['domain'] in fit_domains})
    write(output/'residual_audit_scores.parquet',review)
    metrics=[]
    def assess(group,cohort,cluster):
        group=[r for r in group if r['writing'] in ('word_salad','coherent')]
        y=np.array([r['writing']=='word_salad' for r in group],dtype=int)
        for feature in ['salad_lm','good_lm','paired_lm','unigram_difference','context_residual','gemma_score']:
            x=np.array([r[feature] for r in group]);valid=y.any() and not y.all()
            metrics.append({'cohort':cohort,'cluster':cluster,'feature':feature,'documents':len(group),
                'word_salad':int(y.sum()),'coherent':int((y==0).sum()),
                'roc_auc':float(roc_auc_score(y,x)) if valid else None,
                'average_precision':float(average_precision_score(y,x)) if valid else None})
    assess(review,'residual_audit',-1)
    cluster_rows=[]
    for c,title in TITLES.items():
        group=[r for r in review if r['cluster']==c];assess(group,'residual_audit',c)
        binary=[r for r in group if r['writing'] in ('word_salad','coherent')]
        cluster_rows.append({'cluster':c,'topic':title,'reviewed':len(group),
            'word_salad':sum(r['writing']=='word_salad' for r in binary),'coherent':sum(r['writing']=='coherent' for r in binary),
            'mixed':sum(r['writing']=='mixed' for r in group),
            'lm_word_caught':sum(r['lm_flag'] and r['writing']=='word_salad' for r in binary),
            'lm_coherent_flagged':sum(r['lm_flag'] and r['writing']=='coherent' for r in binary),
            'lm_content_bearing_flagged':sum(r['lm_flag'] and r['quality']=='content_bearing' for r in binary),
            'high_recall_word_caught':sum(r['lm_1pct_flag'] and r['writing']=='word_salad' for r in binary),
            'high_recall_coherent_flagged':sum(r['lm_1pct_flag'] and r['writing']=='coherent' for r in binary),
            'lm_auc':next(r['roc_auc'] for r in metrics if r['cluster']==c and r['feature']=='paired_lm'),
            'unigram_auc':next(r['roc_auc'] for r in metrics if r['cluster']==c and r['feature']=='unigram_difference'),
            'gemma_auc':next(r['roc_auc'] for r in metrics if r['cluster']==c and r['feature']=='gemma_score')})
    evaluation=pq.read_table(output/'evaluation_scores.parquet').to_pylist()
    for split in ['validation','test']:
        group=[]
        for r in evaluation:
            if r['classifier_split']!=split or r['audit_domain']:continue
            d=decisions[r['sample_id']]
            group.append(r|features(r,good,bad,order)|{'writing':'word_salad' if r['label']=='word_salad' else 'coherent',
                'gemma_score':d['logit_word_salad']-d['logit_good_text']})
        assess(group,split,-1)
    write(output/'feature_metrics.parquet',metrics);write(output/'cluster_results.parquet',cluster_rows)
    variants=[]
    for config in pq.read_table(output/'sweep.parquet').to_pylist():
        if config['order']!=order:continue
        for cluster in [-1,139,148,56,200,22,4,204]:
            group=[r for r in review if r['writing'] in ('coherent','word_salad') and(cluster==-1 or r['cluster']==cluster)]
            yy=np.array([r['writing']=='word_salad' for r in group],dtype=int)
            variants.append({'pair':config['pair'],'order':order,'cluster':cluster,**binary_metrics(yy,paired_score(group,config['pair'],order),config['threshold'])})
    write(output/'audit_variant_comparison.parquet',variants)
    binary=[r for r in review if r['writing'] in ('word_salad','coherent')]
    y=np.array([r['writing']=='word_salad' for r in binary],dtype=int)
    summary={'review_documents':len(review),'binary_documents':len(binary),'writing_counts':dict(Counter(r['writing'] for r in review)),
        'default':binary_metrics(y,np.array([r['score'] for r in binary]),selected['threshold']),
        'validation_1pct_good_fpr':binary_metrics(y,np.array([r['score'] for r in binary]),selected['high_precision_threshold']),
        'all_audit_domains_excluded_from_training':True,
        'pool_predictions':dict(Counter(r['prediction'] for r in pool)),
        'new_word_predictions_on_gemma_retained':sum(r['prediction']=='word_salad' and decisions[r['sample_id']]['retained'] for r in pool)}
    save(output/'residual_summary.json',summary)

    # Component likelihoods and word-salad scores within the same frozen clusters.
    assignment_path=Path('artifacts/seo-embeddings/gemma2-filtered-100k-clusters/umap10_seed42_leaf50_10/assignments.parquet')
    assignments={r['sample_id']:r['cluster'] for r in pq.read_table(assignment_path).to_pylist()}
    fig,axs=plt.subplots(2,3,figsize=(15,9))
    for ax,c in zip(axs.flat,[139,200,56,148,84,245]):
        full=[r for r in pool if assignments.get(r['sample_id'])==c]
        ax.scatter([r[f'{bad}_{order}'] for r in full],[r[f'{good}_{order}'] for r in full],s=9,c='#c9cfd3',alpha=.55)
        for writing,color in COLORS.items():
            group=[r for r in review if r['cluster']==c and r['writing']==writing]
            ax.scatter([r[f'{bad}_{order}'] for r in group],[r[f'{good}_{order}'] for r in group],s=30,color=color,marker='x' if writing=='word_salad' else 'o',alpha=.85,label=writing)
        lo=min(ax.get_xlim()[0],ax.get_ylim()[0]);hi=max(ax.get_xlim()[1],ax.get_ylim()[1]);grid=np.array([lo,hi])
        ax.plot(grid,grid,color='#777',lw=.8);ax.plot(grid,grid+selected['threshold'],color='#b57224',ls='--',lw=1)
        ax.set(title=f'{c}: {TITLES[c]}',xlabel='Word-salad LM loss (bits/token)',ylabel='Good-text LM loss (bits/token)');ax.grid(alpha=.15)
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.95),ncol=3)
    fig.suptitle('Held-out audit domains: paired losses inside Gemma-retained clusters',fontsize=15)
    fig.text(.5,.005,'Gray: all cluster members; colored: archived writing audits. Solid: equal losses. Dashed: validation-calibrated diagnostic decision.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.015,1,.91));fig.savefig(output/'cluster_likelihoods.png',dpi=175);plt.close(fig)

    fig,axs=plt.subplots(2,3,figsize=(15,8.5))
    for ax,c in zip(axs.flat,[139,200,4,22,56,148]):
        group=[r for r in binary if r['cluster']==c];yy=np.array([r['writing']=='word_salad' for r in group])
        for name,label,color in [('paired_lm','Paired LM','#ca5039'),('unigram_difference','Unigram difference','#a47c27'),('gemma_score','Gemma margin','#3276a1')]:
            vals=[r[name] for r in group];fpr,tpr,_=roc_curve(yy,vals)
            ax.plot(fpr,tpr,label=f'{label}: {roc_auc_score(yy,vals):.3f}',color=color)
        ax.plot([0,1],[0,1],color='#aaa',ls='--',lw=.8)
        ax.set(title=f'{c}: {TITLES[c]} · {int(yy.sum())} salad / {int((~yy).sum())} coherent',xlabel='Coherent false-positive rate',ylabel='Word-salad recall');ax.legend(fontsize=8,loc='lower right');ax.grid(alpha=.15)
    fig.suptitle('Within-cluster ranking on previously reviewed residual pages (small targeted samples)',fontsize=14)
    fig.tight_layout();fig.savefig(output/'cluster_rankings.png',dpi=170);plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    sweep=pq.read_table(output/'sweep.parquet').to_pylist()
    for order,color in [(3,'#3276a1'),(5,'#ca5039')]:
        vals=[next(r['validation_average_precision'] for r in sweep if r['pair']==pair and r['order']==order) for pair in PAIRS]
        xx=np.arange(3)+(-.17 if order==3 else .17);axs[0].bar(xx,vals,width=.32,label=f'{order}-gram',color=color)
    axs[0].set_xticks(np.arange(3),['Gold / matched good','Gold / larger good','Augmented / matched good'],rotation=12,ha='right');axs[0].set(ylabel='Validation average precision',ylim=(0,1),title='Configuration selection');axs[0].legend()
    test=[r for r in metrics if r['cohort']=='test'];names=['salad_lm','good_lm','unigram_difference','paired_lm','context_residual']
    axs[1].barh(names,[next(r['average_precision'] for r in test if r['feature']==n) for n in names],color='#3276a1')
    axs[1].set(xlim=(0,1),xlabel='Held-out test average precision',title='Absolute loss versus paired scores')
    fig.tight_layout();fig.savefig(output/'results.png',dpi=180);plt.close(fig)

    sections=[]
    for c in TITLES:
        group=sorted([r for r in review if r['cluster']==c],key=lambda r:-r['score'])
        pages=[]
        for r in group:
            t=texts[r['sample_id']]
            pages.append(f"<details><summary>{html.escape(r['writing'])} · score {r['score']:.3f} · LM flag {r['lm_flag']} · {html.escape(t['url'])}</summary><p>{html.escape(r['note'])}</p><pre>{html.escape(t['text'])}</pre></details>")
        sections.append(f"<section><h2>{c}: {TITLES[c]}</h2>{''.join(pages)}</section>")
    (output/'review.html').write_text("<!doctype html><meta charset='utf-8'><title>N-gram writing evidence</title><style>body{max-width:1100px;margin:30px auto;padding:15px;font:15px system-ui}pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer;padding:10px}section{border-top:1px solid #ddd}</style><h1>Paired-LM scores on archived writing audits</h1><p>All 328 audit pages are from domains excluded from LM training and calibration. Observations were inherited unchanged. No labels or corpus decisions were changed.</p>"+''.join(sections))
    markdown_report(output,manifest,selected,metrics,cluster_rows,summary,variants)
    print('Residual summary',json.dumps(summary),flush=True)
    for r in cluster_rows:print(r,flush=True)
    manifest['status']='reported';manifest['residual_audit']=summary
    manifest['protocol']['discount_fallback']='Use KenLM --discount_fallback (0.5,1,1.5) only for invalid modified Kneser-Ney count-of-counts discounts. Shared vocabulary prior creates class-like subword counts; actual fallback events are archived in model logs.'
    manifest['protocol']['shuffle_diagnostic']='Exploratory check after model selection: deterministically shuffle whitespace-delimited words per document using SHA256(42:sample_id), re-tokenize, compare per-token losses. Not used to choose any model or cutoff.'
    save(output/'manifest.json',manifest)
    shutil.copyfile(__file__,output/'inputs'/Path(__file__).name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['shuffle','report']);p.add_argument('--output',type=Path,default=DEFAULT);a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.action=='shuffle':shuffled_diagnostic(a.output)
        else:report(a.output)
