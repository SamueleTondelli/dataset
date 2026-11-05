"""Synthesize existing GPT, perturbation and chunk features on matched IDs."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault('MPLCONFIGDIR','/tmp/dataset-matplotlib')
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from perturb_embeddings import ROOT, DEFAULT as PERTURB, EXAMPLES, digest, save, write
from chunk_coherence import DEFAULT as CHUNK, TOPICS

DEFAULT=ROOT/'artifacts/seo-filtering/final-method-comparison-v1'
GPT=ROOT/'artifacts/seo-classifier/gpt-sentencepiece-v1'
METHODS={
    'gpt':('GPT loss difference','gpt_score'),
    'mask_drift':('MASK 25% · drift','mask_tokens_25_project_drift'),
    'mask_dispersion':('MASK 25% · dispersion','mask_tokens_25_project_dispersion'),
    'pad_drift':('PAD-hide 25% · drift','pad_hide_25_project_drift'),
    'span_drift':('Span deletion 25% · drift','span_delete_25_project_drift'),
    'sentence_dispersion':('Sentence deletion 25% · dispersion','sentence_delete_25_project_dispersion'),
    'chunk_adjacent':('128-token chunks · adjacent','tokens128_full_project_adjacent_distance'),
    'chunk_allpairs':('128-token chunks · all pairs','tokens128_full_project_all_pair_distance'),
    'sentence_chunks':('3-sentence chunks · adjacent','sentences3_full_project_adjacent_distance'),
    'mask_content':('MASK 25% · drift · content pool','mask_tokens_25_retained_content_drift'),
    'span_content':('Span deletion · drift · content pool','span_delete_25_retained_content_drift'),
    'chunk_content':('128-token adjacent · content pool','tokens128_full_content_adjacent_distance'),
    'sentence_chunk_content':('3-sentence adjacent · content pool','sentences3_full_content_adjacent_distance'),
}
MAIN=['gpt','mask_drift','mask_dispersion','pad_drift','span_drift','sentence_dispersion',
      'chunk_adjacent','chunk_allpairs','sentence_chunks']


def bootstrap_scores(y,x,positive_draws,negative_draws):
    positives=x[y]
    negatives=x[~y]
    d=positives[:,None]-negatives
    order=(d>0).astype(float)+.5*(d==0)
    auc=float(order.mean())
    assert abs(auc-roc_auc_score(y,x))<1e-12
    samples=order[positive_draws[:,:,None],negative_draws[:,None,:]].mean(axis=(1,2))
    return auc,samples


def compare(output):
    if output.exists():raise ValueError('Use a fresh output directory')
    output.mkdir(parents=True)
    (output/'inputs').mkdir()
    paths=[PERTURB/'labeling_features.parquet',CHUNK/'labeling_features.parquet',
        PERTURB/'manifest.json',CHUNK/'manifest.json',GPT/'classifier.json',GPT/'manifest.json',
        GPT/'report.md',PERTURB/'variants.parquet',CHUNK/'chunks.parquet',CHUNK/'document_metrics.parquet',
        ROOT/'artifacts/seo-filtering/gpt-cluster-distributions-v1/reviewed_scores.parquet']
    a={r['sample_id']:r for r in pq.read_table(paths[0]).to_pylist()}
    b={r['sample_id']:r for r in pq.read_table(paths[1]).to_pylist()}
    original={r['sample_id']:r for r in pq.read_table(paths[-1]).to_pylist()}
    assert set(a)==set(b) and len(a)==54
    rows=[]
    for sample in sorted(a):
        assert all(a[sample][k]==b[sample][k] for k in ['writing','cluster','domain','gpt_score'])
        assert a[sample]['gpt_score']==original[sample]['score']
        r={k:a[sample][k] for k in ['sample_id','writing','cluster','domain','gpt_score']}
        r['full_gemma_tokens']=b[sample]['content_tokens']
        r['perturb_passage_tokens']=a[sample]['content_tokens']
        for key,(_,column) in METHODS.items():
            r[key]=a[sample][column] if column in a[sample] else b[sample][column]
        r['chunk_head3']=b[sample]['tokens128_first3_project_adjacent_distance']
        rows.append(r)
    common=[r for r in rows if r['chunk_adjacent'] is not None]
    assert len(common)==52 and Counter(r['writing'] for r in common)=={'coherent':26,'word_salad':26}
    assert all(r[key] is not None and np.isfinite(r[key]) for r in common for key in METHODS)
    write(output/'document_scores.parquet',rows)
    write(output/'common_panel.parquet',common)
    y=np.array([r['writing']=='word_salad' for r in common])
    rng=np.random.default_rng(42)
    pdraw=rng.integers(int(y.sum()),size=(5000,int(y.sum())))
    ndraw=rng.integers(int((~y).sum()),size=(5000,int((~y).sum())))
    summaries,clusters,boot={},[],{}
    for key,(label,_) in METHODS.items():
        x=np.array([r[key] for r in common])
        auc,samples=bootstrap_scores(y,x,pdraw,ndraw)
        boot[key]=samples
        local=[]
        for cluster in sorted({r['cluster'] for r in common}):
            group=[r for r in common if r['cluster']==cluster]
            yy=[r['writing']=='word_salad' for r in group]
            value=float(roc_auc_score(yy,[r[key] for r in group])) if len(set(yy))==2 else None
            if value is not None:local.append(value)
            clusters.append({'method':key,'label':label,'cluster':cluster,'topic':TOPICS[cluster],
                'salad':sum(yy),'coherent':len(yy)-sum(yy),'auc':value})
        native=[r for r in rows if r[key] is not None]
        summaries[key]={'method':key,'label':label,'documents':52,'salad':26,'coherent':26,
            'auc':auc,'auc_ci95':[float(z) for z in np.quantile(samples,[.025,.975])],
            'macro_cluster_auc':float(np.mean(local)),
            'spearman_gpt':float(spearmanr(x,[r['gpt'] for r in common]).statistic),
            'native_documents':len(native),'native_auc':float(roc_auc_score(
                [r['writing']=='word_salad' for r in native],[r[key] for r in native]))}
    write(output/'method_metrics.parquet',list(summaries.values()))
    write(output/'cluster_metrics.parquet',clusters)
    differences=[]
    for left,right in [('gpt','chunk_adjacent'),('gpt','span_drift'),('gpt','mask_drift'),
            ('chunk_adjacent','span_drift'),('chunk_adjacent','mask_drift'),
            ('sentence_chunks','chunk_adjacent')]:
        values=boot[left]-boot[right]
        differences.append({'left':left,'right':right,
            'auc_difference':summaries[left]['auc']-summaries[right]['auc'],
            'paired_ci95':[float(z) for z in np.quantile(values,[.025,.975])]})
    write(output/'paired_auc_differences.parquet',differences)
    pair_rows=[]
    for cluster in sorted({r['cluster'] for r in common}):
        bad=[r for r in common if r['cluster']==cluster and r['writing']=='word_salad']
        good=[r for r in common if r['cluster']==cluster and r['writing']=='coherent']
        for w in bad:
            for g in good:
                pair_rows.append({'cluster':cluster,'salad_id':w['sample_id'],'coherent_id':g['sample_id'],
                    **{key+'_difference':w[key]-g[key] for key in METHODS}})
    write(output/'within_cluster_pairs.parquet',pair_rows)
    complement=[]
    for key in MAIN:
        complement.append({'method':key,'pairs':len(pair_rows),
            'correct':sum(r[key+'_difference']>0 for r in pair_rows),
            'ties':sum(r[key+'_difference']==0 for r in pair_rows),
            'gpt_wrong_corrected':sum(r['gpt_difference']<0 and r[key+'_difference']>0 for r in pair_rows),
            'gpt_correct_reversed':sum(r['gpt_difference']>0 and r[key+'_difference']<0 for r in pair_rows)})
    write(output/'complementarity.parquet',complement)
    head=[r for r in common if r['chunk_head3'] is not None]
    assert len(head)==47
    head_metrics={key:float(roc_auc_score([r['writing']=='word_salad' for r in head],[r[key] for r in head]))
        for key in ['gpt','mask_drift','span_drift','sentence_dispersion','chunk_adjacent','chunk_head3']}
    # Count actual inputs for these representative conditions, not the all-condition sweep.
    ids={r['sample_id'] for r in common}
    variants=pq.read_table(PERTURB/'variants.parquet').to_pylist()
    chunks=pq.read_table(CHUNK/'chunks.parquet').to_pylist()
    work=[]
    for key,method in [('mask_drift','mask_tokens'),('span_drift','span_delete'),
                       ('sentence_dispersion','sentence_delete')]:
        subset=[r for r in variants if r['sample_id'] in ids and r['scope']=='panel_passage'
                and (r['method']==method and r['rate']==.25 or
                     r['method']=='original' and key!='sentence_dispersion')]
        assert len(subset)==52*(8 if key=='sentence_dispersion' else 9)
        work.append({'method':key,'encoder_inputs':len(subset),
            'encoder_tokens_including_prompt_specials':sum(len(r['input_ids']) for r in subset),
            'scope':'leading passage; 8 variants plus original for drift, only 8 for dispersion'})
    for key,scheme in [('chunk_adjacent','tokens128'),('sentence_chunks','sentences3')]:
        subset=[r for r in chunks if r['sample_id'] in ids and r['scheme']==scheme]
        work.append({'method':key,'encoder_inputs':len(subset),
            'encoder_tokens_including_prompt_specials':sum(len(r['input_ids']) for r in subset),
            'scope':'full document; independent chunk encodings'})
    write(output/'embedding_workload.parquet',work)
    summary={'status':'completed','created_at':datetime.now(timezone.utc).isoformat(),
        'common_documents':52,'classes':{'salad':26,'coherent':26},
        'methods':list(summaries.values()),'paired_differences':differences,
        'within_cluster_complementarity':complement,'head47_control':head_metrics,
        'embedding_workload':work,
        'examples':[{k:r[k] for k in ['sample_id','writing','cluster',*MAIN]} for r in common if r['sample_id'] in EXAMPLES],
        'bootstrap':{'seed':42,'replicates':5000,'unit':'document','stratification':'class',
            'paired_resamples':True,'limitations':'Exploratory estimates on targeted reviews; domain dependence and feature selection not modeled.'},
        'models_or_thresholds_fitted':False,'new_inference':False}
    save(output/'summary.json',summary)
    plot(output,summaries,clusters)
    report(output,summaries,clusters,differences,complement,head_metrics,work,summary)
    validate(output,summary,clusters)
    shutil.copyfile(Path(__file__),output/'inputs'/Path(__file__).name)
    manifest={'status':'completed','analysis':'Matched-ID retrospective comparison of frozen scores; all tested representatives reported, no new training, inference, threshold or filtering.',
        'inputs':{str(p.relative_to(ROOT)):digest(p) for p in paths},
        'source_code':{str(Path(__file__).relative_to(ROOT)):digest(Path(__file__))},
        'packages':{p:version(p) for p in ['numpy','scipy','scikit-learn','pyarrow']},
        'seed':42,'bootstrap_replicates':5000,'common_ids':52,
        'provenance':{'dataset':'HuggingFaceFW/fineweb-2','config':'ita_Latn',
            'revision':'af9c13333eb981300149d5ca60a8e9d659b276b9','license':'ODC-By1.0/Common Crawl terms',
            'encoder':'google/embeddinggemma-2','encoder_revision':'f9972ac22e696a105c482202646979e33e4b5a1e',
            'encoder_license':'Apache-2.0','synthetic_articles':False},
        'outputs':{str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}}
    save(output/'manifest.json',manifest)
    print(json.dumps(summary,indent=2),flush=True)


def validate(output,summary,clusters):
    for r in summary['within_cluster_complementarity']:
        expected=sum(c['auc']*c['salad']*c['coherent'] for c in clusters
                     if c['method']==r['method'] and c['auc'] is not None)
        assert abs(expected-(r['correct']+.5*r['ties']))<1e-10
        baseline=next(x for x in summary['within_cluster_complementarity'] if x['method']=='gpt')
        assert r['correct']==baseline['correct']+r['gpt_wrong_corrected']-r['gpt_correct_reversed']
    assert pq.read_table(output/'common_panel.parquet').num_rows==52
    assert pq.read_table(output/'document_scores.parquet').num_rows==54
    save(output/'validation.json',{'status':'passed','checks':[
        '54 unique source IDs and exact writing/cluster/domain/GPT score joins',
        'original GPT score table equality','52 common IDs with26 documents per class',
        'finite nonmissing representative scores on all common IDs',
        'independent sklearn AUC equality for all13 methods',
        'paired bootstrap uses the same resampled document indices',
        'within-cluster pair counts reproduce sklearn cluster AUCs',
        'GPT disagreement accounting reconciles for every representative method',
        'expected perturbation input counts and saved Parquet row counts'],
        'no_models_thresholds_or_labels_changed':True})


def plot(output,summaries,clusters):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    shown=['gpt','mask_drift','span_drift','sentence_dispersion','chunk_adjacent','sentence_chunks']
    fig,axes=plt.subplots(1,2,figsize=(15,6),gridspec_kw={'width_ratios':[1,1.4]})
    labels=[METHODS[k][0] for k in shown]
    values=np.array([summaries[k]['auc'] for k in shown])
    bounds=np.array([summaries[k]['auc_ci95'] for k in shown])
    axes[0].barh(range(len(shown)),values,color=['#414b64','#ab8494','#ba9551','#ba9551','#438781','#438781'])
    axes[0].errorbar(values,range(len(shown)),xerr=[values-bounds[:,0],bounds[:,1]-values],fmt='none',color='#222',capsize=3)
    axes[0].set(yticks=range(len(shown)),yticklabels=labels,xlim=(0,1),xlabel='ROC AUC · 95% document bootstrap',title='Same 52 documents')
    axes[0].invert_yaxis()
    axes[0].axvline(.5,color='gray',ls=':')
    mixed=[4,22,56,139,148,200,204]
    matrix=np.array([[next(r['auc'] for r in clusters if r['method']==k and r['cluster']==c) for c in mixed] for k in shown])
    im=axes[1].imshow(matrix,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    axes[1].set(yticks=range(len(shown)),yticklabels=labels,xticks=range(len(mixed)),
        xticklabels=[TOPICS[c] for c in mixed],title='Within mixed clusters · small class counts')
    axes[1].tick_params(axis='x',rotation=35)
    for i in range(len(shown)):
        for j in range(len(mixed)):
            axes[1].text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='black' if matrix[i,j]>.6 else 'white')
    fig.colorbar(im,ax=axes[1],label='ROC AUC',fraction=.035,pad=.03)
    fig.suptitle('GPT vs embedding perturbation vs chunk consistency · retrospective comparison')
    fig.tight_layout()
    fig.savefig(output/'comparison.png',dpi=170)
    plt.close(fig)


def report(output,metrics,clusters,differences,complement,head,work,summary):
    lines=['# Final comparison: GPT, embedding perturbation and chunk coherence','',
        'All methods below are compared on exactly the same 52 reviewed documents: 26 salad and 26 coherent, including seven mixed-topic clusters and coherent controls. The cohort is the intersection eligible for two full 128-token chunks. Scores and settings are frozen outputs of earlier experiments; this synthesis performs no training, new inference, threshold fitting or label changes.','',
        'GPT has the highest pooled AUC estimate (.904) and mean within-cluster estimate (.911). Neighboring128-token chunk distance is the leading semantic companion (.852 pooled, .830 with content-only pooling). Span deletion (.778) and sentence-deletion dispersion (.749) are more promising than literal MASK movement (.632). The paired GPT-minus-chunk interval includes zero, so this small retrospective panel does not establish a precise superiority margin.','',
        'The semantic features address a concrete GPT failure: dating AUC is .375 for GPT versus1.000 for neighboring chunks (only four salads/two coherent). Across all mixed clusters, chunking corrects all five GPT-wrong salad/good pair rankings but reverses ten GPT-correct pairs. Preserve both features for independent disagreement review; their combination is not yet validated.','',
        '“Masking embeddings” includes two distinct mechanisms: literal special-token MASK/PAD experiments, and structured span/sentence removal. They should not be treated as interchangeable. Standard pooling includes the clustering prompt and special tokens; content-only pooling excludes them. Higher scores always indicate salad, with no direction flipping.','',
        '## Matched-ID comparison','',
        '| Method | ROC AUC | 95% bootstrap interval | Mean within-cluster AUC |','|---|---:|---|---:|']
    for key in MAIN:
        r=metrics[key]
        ci=r['auc_ci95']
        lines.append(f"| {r['label']} | {r['auc']:.3f} | {ci[0]:.3f}–{ci[1]:.3f} | {r['macro_cluster_auc']:.3f} |")
    lines+=['','Intervals use 5,000 class-stratified document resamples, seed42, shared across methods. The within-cluster mean weights each of the seven mixed clusters equally, avoiding between-topic rankings dominating the comparison. The small targeted panel, dependent domains and prior condition inspection are not corrected by the bootstrap. AUC is a ranking statistic, not document-classification accuracy.','',
        '## Pooling and evaluated-text controls','',
        '| Method | Standard AUC | Content-only AUC |','|---|---:|---:|']
    for a,b in [('mask_drift','mask_content'),('span_drift','span_content'),
                ('chunk_adjacent','chunk_content'),('sentence_chunks','sentence_chunk_content')]:
        lines.append(f"| {metrics[a]['label']} | {metrics[a]['auc']:.3f} | {metrics[b]['auc']:.3f} |")
    lines+=['','The 47-document leading-text control has all methods on identical eligible IDs. GPT remains a full-document score; perturbations use the original first sentence-aligned passage (up to384 tokens); first-three chunk similarity uses exactly384 tokens. Thus matching IDs does not match input coverage or compute.','',
        '| 47-document control | ROC AUC |','|---|---:|']
    for key,value in head.items():
        label='First three 128-token chunks · adjacent' if key=='chunk_head3' else METHODS[key][0]
        lines.append(f'| {label} | {value:.3f} |')
    lines+=['','## Paired differences on the main 52 documents','',
        '| Left minus right | AUC difference | Paired 95% interval |','|---|---:|---|']
    for r in differences:
        ci=r['paired_ci95']
        lines.append(f"| {METHODS[r['left']][0]} − {METHODS[r['right']][0]} | {r['auc_difference']:+.3f} | {ci[0]:+.3f}–{ci[1]:+.3f} |")
    lines+=['','An interval containing zero leaves the ordering uncertain on this small panel. These intervals are descriptive, unadjusted for multiple comparisons and domain/selection effects.','',
        '## Mixed-cluster comparison','',
        '| Topic | Salad/good | GPT | MASK drift | Span drift | Sentence dispersion | Chunk adjacent | 3-sentence chunks |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for c in [4,22,56,139,148,200,204]:
        selected=[next(r for r in clusters if r['cluster']==c and r['method']==key) for key in
            ['gpt','mask_drift','span_drift','sentence_dispersion','chunk_adjacent','sentence_chunks']]
        counts=f"{selected[0]['salad']}/{selected[0]['coherent']}"
        values=' | '.join(f"{r['auc']:.3f}" for r in selected)
        lines.append(f'| {TOPICS[c]} | {counts} | {values} |')
    lines+=['','![Comparison](comparison.png)','','## Complementarity without a chosen threshold','',
        'Compare every salad/coherent pair inside the same mixed cluster. Count pairs the GPT ranks backwards and an embedding method ranks correctly, plus the reverse disagreements. Pairs share documents, so they are not independent test cases. These counts show disagreement, not the performance of a combined classifier.','',
        '| Method | Correct / within-cluster pairs | GPT-wrong pairs corrected | GPT-correct pairs reversed |','|---|---:|---:|---:|']
    for r in complement:
        lines.append(f"| {METHODS[r['method']][0]} | {r['correct']}/{r['pairs']} | {r['gpt_wrong_corrected']} | {r['gpt_correct_reversed']} |")
    lines+=['','No combined classifier or union-of-flags policy was fitted: improvements on some pairs can be offset by new mistakes. Retain the raw features and independently label disagreements before fitting a combination.','',
        '## The motivating dating pair','',
        '| Score (higher = salad) | Salad | Good | Correct order? |','|---|---:|---:|---|']
    bad=next(r for r in summary['examples'] if r['writing']=='word_salad')
    good=next(r for r in summary['examples'] if r['writing']=='coherent')
    for key in ['gpt','mask_drift','span_drift','sentence_dispersion','chunk_adjacent','sentence_chunks']:
        lines.append(f"| {METHODS[key][0]} | {bad[key]:.4f} | {good[key]:.4f} | {'yes' if bad[key]>good[key] else 'no'} |")
    lines+=['','This pair motivated the semantic experiments and is not independent validation. Chunk scores above are distances; the equivalent full128 adjacent similarities are .857 salad versus .901 good.','',
        '## Practical scope and workload','',
        '| Approach | Evaluated text and mechanism | Main limitation |','|---|---|---|',
        '| Paired GPT | Two independent 1.701M-parameter LMs, frozen SentencePiece4096, full document scored in128-token causal segments; H_good−H_salad bits/token | Learns class-associated linguistic statistics; coherent-looking topic stitching can escape. Training/domain artifacts can also influence it. |',
        '| Perturbed embeddings | Same frozen Gemma encoder; eight seeded variants at25%, compared to original or one another; leading passage only | Literal token corruption is weak here. Structured deletion is better, but depends on redundancy, topic mix, passage coverage and encoder response. |',
        '| Chunk embeddings | Same frozen Gemma encoder; independently embed all non-overlapping chunks; average neighboring distances | Detects local semantic changes but also legitimate topic changes/code; repetitive salad may remain similar. Small documents have too few comparisons. |','',
        'Representative saved Gemma input workload for the shared52 IDs (includes prompt/special tokens, no padding). This is a token/input count, not a throughput benchmark; differing lengths/batching, shared originals and model implementations prevent direct time inference. The full pilot timings cover many conditions and are not per-method comparisons.','',
        '| Condition | Encoder inputs | Total encoded tokens |','|---|---:|---:|']
    for r in work:lines.append(f"| {METHODS[r['method']][0]} | {r['encoder_inputs']} | {r['encoder_tokens_including_prompt_specials']:,} |")
    lines+=['','## Decision and limits','',
        'Retain the GPT as the primary existing ranking feature, with mean adjacent 128-token chunk distance as the leading semantic companion. Preserve25% span-deletion drift and sentence-deletion dispersion for targeted review/research; literal MASK/PAD scores are lower priority. Three-sentence chunking is an interesting alternative, but its stronger standard-pool estimate is exploratory and less robust to pooling.','',
        'The recommendation concerns feature retention, not a deployed rejection rule. All results come from known targeted/score-stratified reviews, not a fresh random benchmark. Per-cluster class counts are tiny. Matching document IDs does not equalize text coverage, tokenizer, parameter count or compute. Coherent lists/comparisons and repetitive salad limit all semantic scores. The original GPT validation selection was separate from these audit labels, but choosing embedding settings after inspecting this panel still introduces optimism. Preserve all original labels, raw scores and retention decisions; gather independent disagreement reviews before setting cluster-aware policies or fitting fusion.','',
        'Source revisions, provenance, score joins and hashes are recorded in manifest.json; Parquet artifacts include all54 score records, the shared52 cohort, method/cluster metrics, paired bootstrap differences and every within-cluster pair used in the complementarity table. Reproduce with `uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/compare_semantic_filters.py --output <fresh-directory>`.']
    (output/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    args=parser.parse_args()
    compare(args.output)
