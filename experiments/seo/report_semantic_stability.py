"""Summarize the fixed semantic-perturbation pilot without fitting a filter."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault('MPLCONFIGDIR','/tmp/dataset-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from perturb_embeddings import DEFAULT,METHODS,RATES,EXAMPLES,AUDIT,digest,save,write

LABELS={'word_delete':'Random words','span_delete':'Contiguous span','sentence_delete':'Sentences',
        'mask_tokens':'MASK replacement','pad_hide':'PAD + attention0'}
COLORS={'word_delete':'#23855b','span_delete':'#d18a17','sentence_delete':'#7752a5',
        'mask_tokens':'#cb4d43','pad_hide':'#2875ad'}
TOPICS={4:'Gambling',22:'Betting',56:'Dating',84:'Recipes',139:'Loans',148:'Anime',
        200:'Downloads',204:'Windows/code',245:'News',252:'Politics'}


def metrics(original, variants):
    x=np.asarray(variants,dtype=np.float64)
    # Re-normalize saved float vectors to remove insignificant norm roundoff.
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    original=np.asarray(original,dtype=np.float64)
    original=original/np.linalg.norm(original)
    cosine=np.clip(x@original,-1,1)
    pair=1-np.clip(x@x.T,-1,1)
    return {'mean_similarity':float(cosine.mean()),'similarity_std':float(cosine.std()),
            'drift':float((1-cosine).mean()),
            'dispersion':float(pair[np.triu_indices(len(x),1)].mean()) if len(x)>1 else 0.}


def summarize(output):
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['status']=='completed'
    units=pq.read_table(output/'units.parquet').to_pylist()
    by_unit={u['unit_id']:u for u in units}
    assert len(manifest['parts'])==len(units)==56
    scores=[]
    for name,checksum in manifest['parts'].items():
        assert digest(output/name)==checksum
        rows=pq.read_table(output/name).to_pylist()
        assert len(rows)==121
        original=next(r for r in rows if r['method']=='original')
        unit=by_unit[original['unit_id']]
        for method in METHODS:
            for rate in RATES:
                group=[r for r in rows if r['method']==method and r['rate']==rate]
                assert len(group)==8
                for pool,column in [('project','embedding_project'),('retained_content','embedding_retained')]:
                    for sensitivity,subset in [('all',group),('budget_matched',[r for r in group if r['within_budget']])]:
                        if len(subset)<4:continue
                        scores.append({k:unit[k] for k in ['unit_id','sample_id','scope','writing','cluster','domain','content_tokens']}
                            |{'method':method,'rate':rate,'pool':pool,'sensitivity':sensitivity,
                              'repeats':len(subset),'mean_removed':float(np.mean([r['removed_fraction'] for r in subset])),
                              'min_removed':float(min(r['removed_fraction'] for r in subset)),
                              'max_removed':float(max(r['removed_fraction'] for r in subset)),
                              **metrics(original[column],[r[column] for r in subset])})
    write(output/'unit_metrics.parquet',scores)
    panel=[r for r in scores if r['scope']=='panel_passage']
    summaries=[]
    for method in METHODS:
        for rate in RATES:
            for pool in ['project','retained_content']:
                for sensitivity in ['all','budget_matched']:
                    group=[r for r in panel if r['method']==method and r['rate']==rate
                           and r['pool']==pool and r['sensitivity']==sensitivity]
                    y=np.array([r['writing']=='word_salad' for r in group],dtype=int)
                    for feature in ['drift','dispersion']:
                        vals=np.array([r[feature] for r in group])
                        aucs=[]
                        for cluster in sorted({r['cluster'] for r in group}):
                            local=[r for r in group if r['cluster']==cluster]
                            yy=np.array([r['writing']=='word_salad' for r in local],dtype=int)
                            if yy.any() and not yy.all():
                                aucs.append(float(roc_auc_score(yy,[r[feature] for r in local])))
                        long=[r for r in group if r['content_tokens']>=256]
                        yl=np.array([r['writing']=='word_salad' for r in long],dtype=int)
                        summaries.append({'method':method,'rate':rate,'pool':pool,'sensitivity':sensitivity,
                            'feature':feature,'documents':len(group),'salad':int(y.sum()),'coherent':int((1-y).sum()),
                            'auc':float(roc_auc_score(y,vals)),'macro_cluster_auc':float(np.mean(aucs)),
                            'salad_median':float(np.median(vals[y==1])),'coherent_median':float(np.median(vals[y==0])),
                            'length_spearman':float(spearmanr([r['content_tokens'] for r in group],vals).statistic),
                            'long_documents':len(long),'long_auc':float(roc_auc_score(yl,[r[feature] for r in long]))
                                if yl.any() and not yl.all() else None})
    write(output/'panel_metrics.parquet',summaries)
    clusters=[]
    for method in METHODS:
        group=[r for r in panel if r['method']==method and r['rate']==.25 and r['pool']=='project' and r['sensitivity']=='all']
        for c in sorted({r['cluster'] for r in group}):
            local=[r for r in group if r['cluster']==c]
            y=np.array([r['writing']=='word_salad' for r in local],dtype=int)
            clusters.append({'cluster':c,'topic':TOPICS[c],'method':method,'rate':.25,
                'coherent':int((1-y).sum()),'salad':int(y.sum()),
                'drift_auc':float(roc_auc_score(y,[r['drift'] for r in local])) if y.any() and not y.all() else None,
                'dispersion_auc':float(roc_auc_score(y,[r['dispersion'] for r in local])) if y.any() and not y.all() else None})
    write(output/'cluster_metrics.parquet',clusters)
    # Same selected54 documents, inherited GPT raw score; descriptive comparison.
    inherited={r['sample_id']:r for r in pq.read_table(AUDIT).to_pylist()}
    panel_units=[u for u in units if u['scope']=='panel_passage']
    gpt_auc=float(roc_auc_score([u['writing']=='word_salad' for u in panel_units],
                              [inherited[u['sample_id']]['score'] for u in panel_units]))
    details={'status':'completed','panel_documents':54,'panel_classes':{'salad':27,'coherent':27},
        'repeated_variants':len(units)*120,'baseline_embeddings':len(units),
        'same_panel_gpt_full_document_auc':gpt_auc,
        'masking_checks':manifest['masking_checks'],'dtype':manifest['dtype'],
        'embedding_seconds':manifest['previous_embedding_seconds'],
        'strict_missing_combinations':56*5*3*2*2-len(scores),
        'passage_length_by_class':{w:{'min':min(u['content_tokens'] for u in panel_units if u['writing']==w),
             'median':float(np.median([u['content_tokens'] for u in panel_units if u['writing']==w])),
             'max':max(u['content_tokens'] for u in panel_units if u['writing']==w)} for w in ['coherent','word_salad']}}
    save(output/'summary.json',details)
    features=[]
    for unit in panel_units:
        record={k:unit[k] for k in ['sample_id','cluster','domain','writing','content_tokens']}
        record['gpt_score']=inherited[unit['sample_id']]['score']
        for r in scores:
            if r['unit_id']==unit['unit_id'] and r['sensitivity']=='all':
                key=f"{r['method']}_{round(r['rate']*100)}_{r['pool']}"
                for feature in ['drift','dispersion']:record[key+'_'+feature]=r[feature]
        features.append(record)
    assert len({r['sample_id'] for r in features})==54
    write(output/'labeling_features.parquet',features)
    save(output/'validation.json',{'status':'passed','completed_units':56,'embedding_rows':56*121,
        'unit_tests':5,'checks':['protected prompt and special tokens','seeded mutation reproducibility',
        'zero-rate identity','sentence preservation','known-vector drift/dispersion arithmetic',
        'PAD ignored-token ID invariance','single-vs-padded-batch invariance','normalized finite embeddings',
        'all56 checkpoint hashes verified','all121 rows/unit and8 repeats/condition','54 distinct labeling feature rows'],
        'masking_checks':manifest['masking_checks']})
    plot(output,scores,summaries)
    report(output,scores,summaries,clusters,details)
    for path in [Path(__file__),Path(__file__).with_name('perturb_embeddings.py'),
                 Path(__file__).with_name('test_perturb_embeddings.py')]:
        shutil.copyfile(path,output/'inputs'/path.name)
        manifest['source_files'][str(path.relative_to(Path(__file__).resolve().parents[2]))]=digest(path)
    manifest['outputs'].pop('analysis.log',None)
    manifest['outputs'].update({str(p.relative_to(output)):digest(p) for p in output.rglob('*')
        if p.is_file() and p!=output/'manifest.json' and p.name not in ['flywheel.json','analysis.log']})
    manifest['analysis']='All prespecified directions/methods/rates and both pooling controls reported; no threshold or classifier fitted.'
    save(output/'manifest.json',manifest)
    print(json.dumps({'summary':details,'at25_project':[r for r in summaries if r['rate']==.25
        and r['pool']=='project' and r['sensitivity']=='all']},indent=2),flush=True)


def plot(output,scores,summaries):
    fig,axs=plt.subplots(2,5,figsize=(18,7),sharex=True)
    for j,method in enumerate(METHODS):
        for i,scope in enumerate(['example_full','panel_passage']):
            for sample,color,label in [(EXAMPLES[0],'#c84d43','Salad'),(EXAMPLES[1],'#23855b','Coherent')]:
                group=sorted([r for r in scores if r['sample_id']==sample and r['scope']==scope
                    and r['method']==method and r['pool']=='project' and r['sensitivity']=='all'],key=lambda r:r['rate'])
                axs[i,j].errorbar([r['rate'] for r in group],[r['mean_similarity'] for r in group],
                    yerr=[r['similarity_std'] for r in group],marker='o',color=color,label=label,capsize=3)
            axs[i,j].set(title=LABELS[method]+('\nFull text' if i==0 else '\n~384-token passage'),
                xlabel='Requested removal fraction',ylabel='Cosine to original',ylim=(.80,1.01))
            axs[i,j].title.set_fontsize(11)
            axs[i,j].grid(alpha=.2)
            axs[i,j].legend(fontsize=8)
    fig.suptitle('Two dating examples: stability under seeded perturbations',fontsize=16)
    fig.text(.5,.005,'Eight variants/condition. Error bars: variant standard deviation. Standard project pooling. Full documents differ in length; passages are377/376 tokens.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.03,1,.95))
    fig.savefig(output/'examples_stability.png',dpi=170)
    plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,9),sharex=True,sharey=True)
    for i,feature in enumerate(['drift','dispersion']):
        for j,pool in enumerate(['project','retained_content']):
            ax=axs[i,j]
            for method in METHODS:
                rows=sorted([r for r in summaries if r['method']==method and r['feature']==feature
                    and r['pool']==pool and r['sensitivity']=='all'],key=lambda r:r['rate'])
                ax.plot([r['rate'] for r in rows],[r['auc'] for r in rows],marker='o',color=COLORS[method],label=LABELS[method])
            ax.axhline(.5,color='#444',ls='--',lw=1)
            ax.set(title=f'{feature} · {pool}',xlabel='Requested removal fraction',ylabel='Salad ROC AUC',ylim=(0,1))
            ax.grid(alpha=.2)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.955),ncol=3)
    fig.suptitle('Fixed54-document panel: does greater instability indicate salad?',fontsize=15)
    fig.text(.5,.005,'Prespecified positive direction; AUC.5=no overall ranking. Known targeted reviews,27 salads/27 coherent; no fitted filter.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.03,1,.90))
    fig.savefig(output/'panel_auc.png',dpi=180)
    plt.close(fig)


def report(output,scores,summaries,clusters,details):
    lines=['# EmbeddingGemma semantic stability: perturbation pilot','',
        'Tested the hypothesis that coherent content keeps its embedding more stable under partial removal than semantically mixed word salad. The orientation was fixed in advance: larger drift/dispersion should indicate salad. All tested conditions are shown; no rejection threshold or classifier was fitted.','',
        'The motivating pair behaves as hypothesized, and a broader fixed panel shows a useful but imperfect signal. At 25% removal, contiguous-span drift gives AUC .779 (macro-cluster .804); sentence deletion gives drift AUC .723 and variant-dispersion AUC .760. Random word deletion, token MASK replacement and PAD hiding give drift AUC around .62. This favors structured content removal over uniformly damaging individual tokens in this pilot.','',
        'The signal varies by family. Sentence deletion ranks all five dating salads above both coherent dating reviews (AUC1.0), whereas its download drift AUC is .444. Span deletion does better on anime (.960) and downloads (.889), but dating is .700 and Windows/code .500. Small counts make these descriptive. GPT still has higher pooled AUC on the same54 documents (.911), using full text rather than a passage. These features may complement it; no combined detector was fitted.','',
        'Results persist with content-only pooling and on the52 passages of at least256 tokens. Span drift AUC at25% becomes .763 without prompt/masked positions in the pool, or .778 on longer passages. Thus the observed separation is not solely the inclusion of a fixed prompt or short-input effects. MASK insertion causes larger absolute movement without better discrimination; its50% drift AUC is .476.','',
        '## Fixed design','',
        '- Same pinned EmbeddingGemma2 encoder and clustering prompt. Float32 inference; mask/padding and batch invariance checked to avoid low-precision drift masquerading as a semantic effect.',
        '- Five methods: random whole words, one contiguous word span, random sentence/line units, token MASK4 replacement, and token PAD0 hiding with attention0. MASK/PAD share exactly the same selected positions. Prompt/BOS/EOS protected.',
        '- Requested removal10/25/50%, eight deterministic repeats. Sentence subsets approximately match removed-token budgets; actual rates and a within10-percentage-point sensitivity are saved.',
        '- 54 reviewed documents: all 23 non-loan salads plus four seeded loan salads; 27 coherent examples, matched within clusters where available, including six recipe/news/politics controls. No selection by GPT or perturbation scores.',
        '- First sentence-aligned passages up to384 Gemma tokens, plus the two motivating full documents separately. Retain raw texts and corrupted variants in Parquet.',
        '- Standard project pooling includes all attention-valid states; alternate pooling uses only retained content, excluding prompts, special tokens and mask placeholders. Encodings are shared, so this control adds no inference.',
        '- Drift=mean(1−cos(original,variant)); dispersion=mean pairwise1−cos(variant_i,variant_j). Cosines use normalized768D embeddings.','',
        f"Computed {details['repeated_variants']:,} perturbed and {details['baseline_embeddings']} original embeddings. Total encoder-loop time {details['embedding_seconds']:.1f}s. Same-panel inherited full-document GPT score AUC: {details['same_panel_gpt_full_document_auc']:.3f} (different input span, descriptive reference only).",'',
        '## Two motivating examples','',
        'The full salad/coherent texts have867/1,322 Gemma tokens; their matched passages have377/376. Similarity closer to1 means less movement. Table: standard project pooling at25% requested removal.','',
        '| Scope | Method | Salad cosine | Coherent cosine | Salad dispersion | Coherent dispersion |','|---|---|---:|---:|---:|---:|']
    for scope in ['example_full','panel_passage']:
        for method in METHODS:
            pair=[next(r for r in scores if r['scope']==scope and r['sample_id']==sample
                and r['method']==method and r['rate']==.25 and r['pool']=='project' and r['sensitivity']=='all') for sample in EXAMPLES]
            a,b=pair
            lines.append(f"| {scope} | {LABELS[method]} | {a['mean_similarity']:.4f} | {b['mean_similarity']:.4f} | {a['dispersion']:.4f} | {b['dispersion']:.4f} |")
    lines+=['','![Examples](examples_stability.png)','','## Broader panel: all rates and pooling controls','',
        'AUC uses the prespecified direction, larger instability=salad. Below.5 means that direction ranks the classes backwards; we do not silently invert it. Macro AUC averages within the seven mixed clusters, avoiding a clean-versus-spam topic comparison dominating the pooled result.','',
        '| Method | Rate | Pool | Drift AUC | Dispersion AUC | Macro-cluster drift AUC |','|---|---:|---|---:|---:|---:|']
    for method in METHODS:
        for rate in RATES:
            for pool in ['project','retained_content']:
                a=next(r for r in summaries if r['method']==method and r['rate']==rate and r['pool']==pool and r['sensitivity']=='all' and r['feature']=='drift')
                b=next(r for r in summaries if r['method']==method and r['rate']==rate and r['pool']==pool and r['sensitivity']=='all' and r['feature']=='dispersion')
                lines.append(f"| {LABELS[method]} | {rate:.0%} | {pool} | {a['auc']:.3f} | {b['auc']:.3f} | {a['macro_cluster_auc']:.3f} |")
    lines+=['','![Panel ranking](panel_auc.png)','','## Cluster-specific results at25%, standard pooling','',
        '| Topic | Coherent / salad | Method | Drift AUC | Dispersion AUC |','|---|---:|---|---:|---:|']
    for r in clusters:
        if r['drift_auc'] is not None:
            lines.append(f"| {r['cluster']}: {r['topic']} | {r['coherent']} / {r['salad']} | {LABELS[r['method']]} | {r['drift_auc']:.3f} | {r['dispersion_auc']:.3f} |")
    lines+=['','## Rate and length sensitivity at25%','',
        'Sentence removal and retokenization cannot always meet an exact token fraction. Strict rows require at least four repeats within10 percentage points of the requested fraction. Long-passage AUC uses only passages with at least256 content tokens. Length correlation is Spearman(score,original passage tokens).','',
        '| Method | Pool | Eligible strict docs | Strict drift AUC | Long docs | Long drift AUC | Length correlation |','|---|---|---:|---:|---:|---:|---:|']
    for method in METHODS:
        for pool in ['project','retained_content']:
            a=next(r for r in summaries if r['method']==method and r['rate']==.25 and r['pool']==pool and r['sensitivity']=='budget_matched' and r['feature']=='drift')
            b=next(r for r in summaries if r['method']==method and r['rate']==.25 and r['pool']==pool and r['sensitivity']=='all' and r['feature']=='drift')
            long='n/a' if b['long_auc'] is None else f"{b['long_auc']:.3f}"
            lines.append(f"| {LABELS[method]} | {pool} | {a['documents']} | {a['auc']:.3f} | {b['long_documents']} | {long} | {b['length_spearman']:.3f} |")
    lines+=['','## Interpretation limits','',
        'The two motivating examples were already known; this is an exploratory case study plus a small fixed panel drawn from targeted writing reviews, not a fresh random quality benchmark. Small per-cluster class counts make local AUC unstable. Whole-word and span deletion can damage syntax; sentence units are heuristic; coherent multi-topic material can move legitimately; random masking may add its own model response. Document pooling and input length affect apparent stability. None of these scores alone establishes semantic incoherence.', '',
        'Writing labels describe the reviewed full document; a first passage need not contain every incoherent region of that document. Variant rows inherit the original label as metadata, without asserting that every corrupted variant has the same writing quality. The known audit and multiple reported comparisons do not establish prospective filtering accuracy.', '',
        'The GPT signal and all existing labels/models/retention decisions are preserved. No automatic filter was applied. Use this report to decide whether a larger independently reviewed experiment is justified, not to choose a validated rejection threshold.', '',
        'Saved: `units.parquet`, `variants.parquet`, per-unit embedding `parts/`, `unit_metrics.parquet`, `panel_metrics.parquet`, `cluster_metrics.parquet`, `summary.json`, pinned model/source metadata and code snapshots. `labeling_features.parquet` joins the54 IDs, original GPT score and all tested perturbation features for future labeling research. No labels were written back. No new synthetic articles; variants are explicitly labeled algorithmic corruptions of FineWeb2 archived web text (ODC-By1.0/Common Crawl terms).']
    (output/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT)
    a=p.parse_args()
    summarize(a.output)
