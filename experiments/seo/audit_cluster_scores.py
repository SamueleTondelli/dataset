"""Blind archived-text audit of confidence separation inside retained clusters."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from embed_cluster import file_hash

ROOT=Path('artifacts')
CLUSTERS=ROOT/'seo-embeddings/gemma2-filtered-100k-clusters/umap10_seed42_leaf50_10'
DECISIONS=ROOT/'seo-filtering/ffn-gemma2-v1-100k/decisions.parquet'
VECTORS=ROOT/'seo-filtering/ffn-gemma2-v1-100k/retained/embeddings.parquet'
PREDICTIONS=ROOT/'seo-classifier/ffn-gemma2-v1/predictions.parquet'
LABELS=ROOT/'seo-labeling/joint-100k/labels.parquet'


def save(path,value): path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def excerpt(text):
    text=' '.join(text.split())
    if len(text)<=800:return text
    mid=len(text)//2
    return text[:460]+' [...] '+text[mid:mid+190]+' [...] '+text[-150:]


def prepare(output):
    assigned=pq.read_table(CLUSTERS/'assignments.parquet').to_pylist()
    assignments={r['sample_id']:r for r in assigned}
    decisions={r['sample_id']:r for r in pq.read_table(DECISIONS).to_pylist()}
    pred=pq.read_table(PREDICTIONS).to_pylist()
    previous={r['sample_id']:r for r in pred}
    fit_domains={r['split_group'] for r in pred if r['classifier_split'] in ('train','validation')}
    canonical=pq.read_table(LABELS)
    state=json.loads(canonical.schema.metadata[b'review_state'])
    seen_ids={key for event in state['decisions'] for key in event.get('reviewed_ids',[])}
    seen_samples={r['sample_id'] for r in pred if r['doc_id'] in seen_ids}
    paths=[CLUSTERS/'assignments.parquet',CLUSTERS/'clusters.parquet',DECISIONS,PREDICTIONS,LABELS,VECTORS]
    for path in [ROOT/'seo-embeddings/joint-100k-labels/review_documents.parquet',
                 ROOT/'seo-embeddings/gemma2-10k-labels/review_documents.parquet',
                 ROOT/'seo-filtering/ffn-gemma2-v1-report/changed_decision_samples.parquet']:
        if path.exists(): seen_samples.update(pq.read_table(path,columns=['sample_id'])['sample_id'].to_pylist());paths.append(path)
    target={r['sample_id'] for r in assigned if r['cluster']==139}
    secondary=[r['sample_id'] for r in assigned if r['cluster']==148]
    rng=np.random.default_rng(42)
    target.update(rng.choice(secondary,50,replace=False).tolist())
    # Already inspected high-confidence stitched page is a discovery sentinel,
    # excluded from confirmation by the prior-review rules above.
    target.add('replication:B:001_00000.parquet:98078')
    table=pq.read_table(VECTORS,columns=['sample_id','original_id','subset','url','text'])
    source_ids=table['sample_id'].to_pylist();source_positions={key:i for i,key in enumerate(source_ids)}
    keys=sorted(target);rng=np.random.default_rng(20261102);rng.shuffle(keys)
    texts=table.take(pa.array([source_positions[key] for key in keys])).to_pylist()
    forced_groups={previous[key]['split_group'] for key in keys
                   if key in seen_samples or previous[key]['split_group'] in fit_domains}
    review=[];scores=[]
    for i,row in enumerate(texts):
        key=row['sample_id']; p=previous[key]; d=decisions[key]; c=assignments[key]
        if d['prediction']!='good_text' or not d['retained']:raise ValueError('Audit must concern retained good predictions')
        group=p['split_group']
        fold=int.from_bytes(hashlib.sha256(f'20261102:{group}'.encode()).digest()[:8],'big')%3
        phase='discovery' if group in forced_groups or fold==0 else 'confirmation'
        review.append(row|{'review_id':i,'cluster':c['cluster'],'display_excerpt':excerpt(row['text'])})
        lg=d['logit_good_text'];lw=d['logit_word_salad'];lb=d['logit_legible_bad']
        probabilities=np.array([d[f'p_{name}'] for name in ('word_salad','legible_bad','good_text')],dtype=float)
        scores.append({'review_id':i,'sample_id':key,'cluster':c['cluster'],'split_group':group,
                       'phase':phase,'classifier_split':p['classifier_split'],
                       'classifier_fitting_domain':group in fit_domains,'previously_reviewed':key in seen_samples,
                       'cluster_probability':c['probability'],
                       'p_good':d['p_good_text'],'p_word_salad':d['p_word_salad'],'p_legible_bad':d['p_legible_bad'],
                       'good_word_margin':lg-lw,'good_next_margin':lg-max(lw,lb),
                       'logit_good':lg,'logit_word':lw,'logit_bad':lb,
                       'entropy':float(-np.sum(probabilities*np.log(np.maximum(probabilities,1e-300))))})
    output.mkdir(parents=True,exist_ok=False)
    pq.write_table(pa.Table.from_pylist(review),output/'review_documents.parquet',compression='zstd')
    pq.write_table(pa.Table.from_pylist(scores),output/'scores.parquet',compression='zstd')
    shutil.copyfile(__file__,output/Path(__file__).name)
    manifest={'status':'reviewing','created_at':datetime.now(timezone.utc).isoformat(),
              'clusters':{'139':'Entire 130-document loan/finance group nominated by known residual random-word page.',
                          '148':'Seed-42 uniform 50-document subset of the 191-page anime/toy group, plus known stitched-content sentinel if absent.'},
              'review_documents':len(review),'counts':dict(Counter(r['cluster'] for r in review)),
              'phase_counts':dict(Counter((str(r['cluster'])+':'+r['phase']) for r in scores)),
              'review_protocol':'Assistant reads whitespace-normalized full short text or beginning/middle/end excerpt, with full text for ambiguities. Score/phase/old-label columns hidden during review. Descriptive audit only; canonical classifier labels unchanged.',
              'writing_categories':['coherent','word_salad','mixed','uncertain'],
              'quality_categories':['content_bearing','legible_promotion','functional_or_fragmentary','word_salad','mixed','uncertain'],
              'split_protocol':'Freeze discovery/confirmation before inspecting new labels, by registrable-domain SHA256(seed20261102), one third discovery. Model-fitting/validation domains or domains with previously inspected sampled IDs forced to discovery. Confirmation excludes those entire domains.',
              'statistical_protocol':{'primary':'Within cluster139, choose among low p_good, low good_word_margin, low good_next_margin and high entropy on discovery only. Maximize word-salad recall with at most 5% coherent-document rejection in discovery; break ties by lower coherent loss, then feature order. Freeze and evaluate confirmation once.',
                  'secondary':'Test the same numeric rule unchanged on unseen cluster148 confirmation examples; also report per-cluster score rankings descriptively.',
                  'unsupervised':'Fit one- versus two-component Gaussian mixtures to discovery good_word_margin, choose by BIC. If two components win, reject the lower-mean component at posterior>0.5; freeze on confirmation. No audit labels enter mixture fitting.',
                  'uncertainty':'Report AUC, domain bootstrap intervals, discovery/confirmation confusion counts and score overlap. A mean difference is not evidence of a safe cutoff. Mixed/uncertain excluded from primary binary writing analysis, listed separately.',
                  'scope':'Word salad versus legible writing is primary. Coherent promotion is tracked separately and is not automatically good NTP content. No global filtering or model retraining.'},
              'input_checksums':{str(path):file_hash(path) for path in paths}}
    save(output/'manifest.json',manifest)
    print(json.dumps({k:manifest[k] for k in ['review_documents','counts','phase_counts']},indent=2))


def show(output,start,end,full=False):
    rows=pq.read_table(output/'review_documents.parquet').to_pylist()
    for row in rows:
        if start<=row['review_id']<end:
            print(f"\nREVIEW {row['review_id']} | CLUSTER {row['cluster']} | {row['url']}")
            print(row['text'] if full else row['display_excerpt'])


def save_batch(output,rows):
    path=output/'writing_audit.parquet'
    previous=pq.read_table(path).to_pylist() if path.exists() else []
    lookup={r['review_id']:r for r in previous}
    for row in rows:
        assert row['writing'] in ('coherent','word_salad','mixed','uncertain')
        assert row['quality'] in ('content_bearing','legible_promotion','functional_or_fragmentary','word_salad','mixed','uncertain')
        assert bool(row['note'])
        lookup[row['review_id']]=row
    pq.write_table(pa.Table.from_pylist([lookup[k] for k in sorted(lookup)]),path,compression='zstd')
    print(f'{len(lookup)} documents audited.')


FEATURES=('p_good','good_word_margin','good_next_margin','entropy')


def risks(rows,feature):
    sign=1 if feature=='entropy' else -1
    return sign*np.array([r[feature] for r in rows],dtype=float)


def apply_rule(rows,rule):
    """Apply the frozen numeric rule without consulting text or audit labels."""
    return risks(rows,rule['feature'])>rule['risk_cutoff']


def select_rule(rows):
    """Fit only on discovery: maximize sensitivity, with <=5% legible loss."""
    y=np.array([r['writing']=='word_salad' for r in rows])
    if not y.any() or y.all():raise ValueError('Discovery requires both writing classes')
    leaders=[]
    for feature in FEATURES:
        risk=risks(rows,feature);values=np.unique(risk)
        cuts=np.r_[np.nextafter(values[0],-np.inf),(values[:-1]+values[1:])/2,np.nextafter(values[-1],np.inf)]
        candidates=[]
        for cut in cuts:
            reject=risk>cut;fp=int((reject&~y).sum());tp=int((reject&y).sum())
            if fp/(~y).sum()<=.05:
                candidates.append((tp,-fp,float(cut)))
        tp,negative_fp,cut=max(candidates)
        leaders.append({'feature':feature,'risk_cutoff':cut,'recall':tp/int(y.sum()),
                        'coherent_false_rejects':-negative_fp,'coherent_documents':int((~y).sum()),
                        'word_salad_documents':int(y.sum()),'word_salad_caught':tp})
    # Feature order is fixed in the pre-review protocol.
    selected=max(enumerate(leaders),key=lambda item:(item[1]['recall'],-item[1]['coherent_false_rejects'],-item[0]))[1]
    return selected,leaders


def interval(successes,total):
    from scipy.stats import beta
    if not total:return None
    return [float(beta.ppf(.025,successes,total-successes+1)) if successes else 0.,
            float(beta.ppf(.975,successes+1,total-successes)) if successes<total else 1.]


def confusion(rows,reject):
    if any(r['writing'] not in ('coherent','word_salad') for r in rows):
        raise ValueError('Binary writing metrics require explicit exclusion of mixed/uncertain rows')
    y=np.array([r['writing']=='word_salad' for r in rows]);reject=np.asarray(reject,dtype=bool)
    tp=int((y&reject).sum());fn=int((y&~reject).sum());fp=int((~y&reject).sum());tn=int((~y&~reject).sum())
    useful=np.array([r['quality']=='content_bearing' for r in rows])
    return {'documents':len(rows),'word_salad':tp+fn,'coherent':fp+tn,'word_salad_caught':tp,
            'word_salad_missed':fn,'coherent_false_rejects':fp,'coherent_retained':tn,
            'recall':tp/(tp+fn) if tp+fn else None,'precision':tp/(tp+fp) if tp+fp else None,
            'coherent_retention':tn/(fp+tn) if fp+tn else None,
            'recall_binomial_95ci':interval(tp,tp+fn),'precision_binomial_95ci':interval(tp,tp+fp),
            'coherent_retention_binomial_95ci':interval(tn,tn+fp),
            'useful_content_documents':int(useful.sum()),'useful_content_false_rejects':int((reject&useful).sum()),
            'false_reject_quality_counts':dict(Counter(r['quality'] for r,bad,word in zip(rows,reject,y) if bad and not word))}


def auc_interval(rows,feature,iterations=1000):
    from sklearn.metrics import roc_auc_score
    if not rows:return {'auc':None,'domain_bootstrap_95ci':None,'valid_bootstraps':0}
    y=np.array([r['writing']=='word_salad' for r in rows]);risk=risks(rows,feature)
    if len(set(y))<2:return {'auc':None,'domain_bootstrap_95ci':None,'valid_bootstraps':0}
    domains=sorted({r['split_group'] for r in rows});indices={d:np.array([i for i,r in enumerate(rows) if r['split_group']==d]) for d in domains}
    rng=np.random.default_rng(42);values=[]
    for _ in range(iterations):
        sample=np.concatenate([indices[d] for d in rng.choice(domains,len(domains),replace=True)])
        if len(set(y[sample]))==2:values.append(float(roc_auc_score(y[sample],risk[sample])))
    return {'auc':float(roc_auc_score(y,risk)),
            'domain_bootstrap_95ci':np.quantile(values,[.025,.975]).tolist() if values else None,
            'valid_bootstraps':len(values)}


def analyze(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.mixture import GaussianMixture
    manifest=json.loads((output/'manifest.json').read_text())
    if manifest['status']!='review_completed':raise ValueError('Freeze the complete text review before examining scores')
    if file_hash(output/'writing_audit.parquet')!=manifest['audit_sha256_before_score_analysis']:
        raise ValueError('Audit changed after its pre-analysis freeze')
    for name,digest in manifest['input_checksums'].items():
        if file_hash(name)!=digest:raise ValueError(f'Input changed: {name}')
    annotations=pq.read_table(output/'writing_audit.parquet').to_pylist()
    score_rows=pq.read_table(output/'scores.parquet').to_pylist()
    docs={r['review_id']:r for r in pq.read_table(output/'review_documents.parquet').to_pylist()}
    lookup={r['review_id']:r for r in annotations}
    if set(lookup)!=set(docs) or len(lookup)!=len(annotations):raise ValueError('Incomplete/duplicate annotation IDs')
    rows=[s|lookup[s['review_id']]|{'url':docs[s['review_id']]['url'],'doc_id':docs[s['review_id']]['original_id']} for s in score_rows]
    # Confirmation domains have no fitted/validation examples or inspected pages.
    assert not any(r['classifier_fitting_domain'] or r['previously_reviewed'] for r in rows if r['phase']=='confirmation')
    assert not ({r['split_group'] for r in rows if r['phase']=='discovery'} & {r['split_group'] for r in rows if r['phase']=='confirmation'})
    binary=[r for r in rows if r['writing'] in ('coherent','word_salad')]
    discovery=[r for r in binary if r['cluster']==139 and r['phase']=='discovery']
    selected,leaders=select_rule(discovery)
    # Persist the choice before computing any confirmation outcomes.
    save(output/'frozen_rule.json',{'selected':selected,'discovery_feature_candidates':leaders,
                                   'annotation_sha256':manifest['audit_sha256_before_score_analysis'],
                                   'selection_scope':'cluster139 discovery only; maximize recall with <=5% coherent loss'})
    evaluations=[];aucs=[];distributions=[];mixtures={};mixture_models={}
    for cluster in [139,148]:
        group=[r for r in rows if r['cluster']==cluster]
        for phase in ['all','discovery','confirmation']:
            current=[r for r in binary if r['cluster']==cluster and (phase=='all' or r['phase']==phase)]
            flag=apply_rule(current,selected)
            evaluations.append({'cluster':cluster,'phase':phase,'rule':'loan_discovery_selected',**confusion(current,flag)})
            for feature in FEATURES:
                aucs.append({'cluster':cluster,'phase':phase,'feature':feature,**auc_interval(current,feature)})
            for writing in ['coherent','word_salad','mixed','uncertain']:
                subset=[r for r in group if r['writing']==writing and (phase=='all' or r['phase']==phase)]
                if not subset:continue
                for feature in ['p_good','good_word_margin','good_next_margin','entropy','cluster_probability']:
                    values=np.array([r[feature] for r in subset])
                    distributions.append({'cluster':cluster,'phase':phase,'writing':writing,'feature':feature,
                                          'documents':len(subset),'mean':float(values.mean()),'median':float(np.median(values)),
                                          'min':float(values.min()),'q10':float(np.quantile(values,.1)),
                                          'q90':float(np.quantile(values,.9)),'max':float(values.max()),
                                          'exactly_one':int((values==1).sum()) if feature=='p_good' else None})
        # No audit labels are used for either mixture fit or BIC selection.
        fit_rows=[r for r in group if r['phase']=='discovery']
        x=np.array([r['good_word_margin'] for r in fit_rows]).reshape(-1,1)
        options=[GaussianMixture(n_components=k,random_state=42,n_init=10,reg_covar=1e-5).fit(x) for k in [1,2]]
        bics=[float(model.bic(x)) for model in options];choice=int(np.argmin(bics));model=options[choice]
        low=int(np.argmin(model.means_.ravel()));mixture_models[cluster]=(model,low)
        mixtures[cluster]={'discovery_documents':len(x),'components':choice+1,'bic1':bics[0],'bic2':bics[1],
                           'means':model.means_.ravel().tolist(),'variances':model.covariances_.ravel().tolist(),
                           'weights':model.weights_.tolist(),'low_component':low,
                           'rule':'If BIC prefers 2 components, flag lower-mean component at posterior>0.5; otherwise no flags.'}
        for phase in ['all','discovery','confirmation']:
            current=[r for r in binary if r['cluster']==cluster and (phase=='all' or r['phase']==phase)]
            margins=np.array([r['good_word_margin'] for r in current]).reshape(-1,1)
            flag=model.predict_proba(margins)[:,low]>.5 if choice else np.zeros(len(current),dtype=bool)
            evaluations.append({'cluster':cluster,'phase':phase,'rule':'unlabeled_bic_mixture',**confusion(current,flag)})
    for row in rows:
        row['score_rule_flag']=bool(risks([row],selected['feature'])[0]>selected['risk_cutoff'])
        model,low=mixture_models[row['cluster']]
        row['mixture_low_posterior']=float(model.predict_proba([[row['good_word_margin']]])[0,low]) if model.n_components==2 else 0.
        row['mixture_flag']=row['mixture_low_posterior']>.5
    for name,data in [('audited_scores',rows),('rule_evaluation',evaluations),('auc',aucs),('score_distributions',distributions)]:
        pq.write_table(pa.Table.from_pylist(data),output/f'{name}.parquet',compression='zstd')
    save(output/'mixtures.json',mixtures)
    # Audit evidence page contains scores only after the frozen writing review.
    import html
    sections=[]
    for row in rows:
        d=docs[row['review_id']]
        sections.append(f"<section id='d{row['review_id']}'><h2>{row['review_id']} · cluster {row['cluster']} · {row['writing']}</h2><p>{html.escape(row['quality'])} · {row['phase']} · p(good) {row['p_good']:.8f} · good/word margin {row['good_word_margin']:.3f}</p><p>{html.escape(row['url'])}</p><p>{html.escape(row['note'])}</p><details><summary>Archived full text</summary><pre>{html.escape(d['text'])}</pre></details></section>")
    (output/'review.html').write_text("<!doctype html><meta charset='utf-8'><title>Cluster confidence audit</title><style>body{max-width:1100px;margin:30px auto;padding:0 20px;font:16px system-ui}section{border-top:1px solid #ddd;margin:24px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.5 system-ui}</style><h1>Frozen writing audit and classifier scores</h1><p>Scores were revealed after text annotations were saved. Audit observations do not modify the classifier label store.</p>"+''.join(sections))
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    palette={'coherent':'#278153','word_salad':'#c54636','mixed':'#8a8c91'}
    for row_index,cluster in enumerate([139,148]):
        for col,feature in enumerate(['p_good','good_word_margin']):
            ax=axes[row_index,col]
            for writing,color in palette.items():
                values=np.sort([r[feature] for r in rows if r['cluster']==cluster and r['writing']==writing])
                if len(values):ax.step(np.r_[values[0],values],np.r_[0,np.arange(1,len(values)+1)/len(values)],where='post',color=color,label=f'{writing} (n={len(values)})')
            if selected['feature']==feature:
                cut=selected['risk_cutoff']*(1 if feature=='entropy' else -1)
                ax.axvline(cut,color='#222',ls='--',label='Frozen loan rule')
            ax.set(title=f'Cluster {cluster}',xlabel='Saved p(good), linear scale' if feature=='p_good' else 'Good logit minus word-salad logit',ylabel='Empirical cumulative fraction',ylim=(0,1.02))
            if feature=='p_good' and cluster==148:
                from matplotlib.ticker import MaxNLocator
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.ticklabel_format(axis='x',style='plain',useOffset=False)
            ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Classifier confidence within two mixed retained clusters',fontweight='bold')
    fig.supxlabel('All reviewed examples shown descriptively; rule selection uses loan discovery only. Confirmation is by unseen domain. Coherent includes promotion.',fontsize=9)
    fig.savefig(output/'score_separation.png',dpi=180);plt.close(fig)
    # A separate confirmation-only view avoids presenting discovery curves as validation.
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,cluster in zip(axes,[139,148]):
        current=[r for r in binary if r['cluster']==cluster and r['phase']=='confirmation']
        y=np.array([r['writing']=='word_salad' for r in current])
        if len(set(y))==2:
            from sklearn.metrics import roc_curve,roc_auc_score
            for feature in FEATURES:
                risk=risks(current,feature);fpr,tpr,_=roc_curve(y,risk)
                ax.plot(fpr,tpr,label=f'{feature}: AUC {roc_auc_score(y,risk):.3f}')
        ax.plot([0,1],[0,1],c='#bbb',ls='--');ax.set(title=f'Cluster {cluster}: confirmation only',xlabel='Coherent false-rejection rate',ylabel='Word-salad recall',xlim=(0,1),ylim=(0,1.02));ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.savefig(output/'confirmation_roc.png',dpi=180);plt.close(fig)
    primary=[r for r in evaluations if r['rule']=='loan_discovery_selected']
    selected_description=f"{selected['feature']} {'>' if selected['feature']=='entropy' else '<'} {selected['risk_cutoff']*(1 if selected['feature']=='entropy' else -1):.8g}"
    lines=['# Can classifier confidence separate residual word salad within a topic?', '',
           'All documents here were already classified as good by the Gemma FFN and retained. The text review was frozen before score/phase/old-label columns were shown. This audits writing coherence, independently of the existing three classifier targets; coherent promotions and functional archives are tracked separately. No canonical labels, model or retained dataset were changed.', '',
           '## Scope and audit', '',
           'Cluster 139: all 130 retained loan/finance documents. Cluster 148: a seeded uniform 50 of 191 retained anime/toy documents, including the previously known stitched-page sentinel. Clusters were selected because known errors nominated them; they are not a random sample of the 279 groups. Three ambiguous documents (review IDs 51,90,140) received additional full-text inspection.', '',
           '| Cluster | Writing | Count |','|---:|---|---:|']
    for (cluster,writing),count in sorted(Counter((r['cluster'],r['writing']) for r in rows).items()):lines.append(f'| {cluster} | {writing} | {count} |')
    lines += ['', '## Probability and margin distributions', '',
              '| Cluster | Writing | N | Mean p(good) | Median p(good) | p10 | Minimum | Median good/word margin | p(good)=1 |', '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for cluster in [139,148]:
        for writing in ['coherent','word_salad','mixed']:
            group=[r for r in rows if r['cluster']==cluster and r['writing']==writing]
            if not group:continue
            ps=np.array([r['p_good'] for r in group]);margins=np.array([r['good_word_margin'] for r in group])
            lines.append(f"| {cluster} | {writing} | {len(group)} | {ps.mean():.7f} | {np.median(ps):.7f} | {np.quantile(ps,.1):.7f} | {ps.min():.7f} | {np.median(margins):.3f} | {(ps==1).sum()} |")
    lines += ['', 'Means do not measure separability: inspect overlap, false rejections and missed word salad. Saved probabilities are float32 and can saturate at 1; logit differences retain ranking information. None of these probabilities is calibrated as a likelihood of actual data quality.', '',
              '## Frozen score rule', '',
              f"Selected using cluster139 discovery only: **flag {selected_description}**. Maximize recall subject to at most 5% rejection of coherent discovery documents; ties favor fewer coherent losses, then predeclared feature order. All four feature/cutoff candidates are in frozen_rule.json. Confirmation is evaluated once; the unchanged numeric rule is also tested on cluster148.", '',
              'Domain split: one third discovery by SHA256(seed20261102, registrable domain); domains containing model train/validation examples or previously inspected sampled pages are forced to discovery. No confirmation domain occurs in discovery or in classifier fitting/selection. Discovery is consequently not population-representative, and shifts between phases are expected.', '',
              '| Cluster | Phase | Word salad | Coherent | Word caught | Coherent lost | Useful content lost | Recall | Precision |', '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in primary:
        fmt=lambda x:'n/a' if x is None else f'{x:.1%}'
        lines.append(f"| {r['cluster']} | {r['phase']} | {r['word_salad']} | {r['coherent']} | {r['word_salad_caught']} | {r['coherent_false_rejects']} | {r['useful_content_false_rejects']} | {fmt(r['recall'])} | {fmt(r['precision'])} |")
    lines += ['', '## Confirmation score ranking', '',
              '| Cluster | Feature (larger risk = worse) | ROC AUC | Domain-bootstrap 95% interval |', '|---:|---|---:|---|']
    for r in aucs:
        if r['phase']!='confirmation':continue
        auc='n/a' if r['auc'] is None else f"{r['auc']:.3f}"
        ci='n/a' if r['domain_bootstrap_95ci'] is None else '–'.join(f'{v:.3f}' for v in r['domain_bootstrap_95ci'])
        lines.append(f"| {r['cluster']} | {r['feature']} | {auc} | {ci} |")
    lines += ['', 'AUC is writing ranking within this selected cluster, not a causal test of topic bias. Bootstrap resamples registrable domains; rare positives make intervals unstable. Rule-level binomial intervals in rule_evaluation.parquet assume independent documents and should not be read as a campaign-generalization guarantee.', '',
              '## Label-free mixture test', '',
              'Fit one- and two-Gaussian models to discovery good/word logit margin using no writing labels; choose by BIC. Only if two components win, flag the lower-mean component at posterior >0.5. Per-cluster mixtures are frozen before applying confirmation scores. A component is not intrinsically a quality class.', '',
              '| Cluster | BIC1 | BIC2 | Selected components | Phase | Word caught/total | Coherent lost/total | Useful lost |', '|---:|---:|---:|---:|---|---:|---:|---:|']
    for r in evaluations:
        if r['rule']!='unlabeled_bic_mixture':continue
        m=mixtures[r['cluster']]
        lines.append(f"| {r['cluster']} | {m['bic1']:.1f} | {m['bic2']:.1f} | {m['components']} | {r['phase']} | {r['word_salad_caught']}/{r['word_salad']} | {r['coherent_false_rejects']}/{r['coherent']} | {r['useful_content_false_rejects']} |")
    lines += ['', '## Limits', '',
              'The audit is one assistant’s excerpt-based judgment, with full archived texts for checking, not an independent multi-rater gold set. No medical or financial facts were validated. Extensive random-template or cross-topic stitching is word salad here; promotional or generic but interpretable writing is coherent. One severely mistranslated loan document is mixed and excluded from binary metrics. The old user labels remain unchanged.', '',
              'The population is conditioned on good-text argmax, so all scores are truncated by that earlier decision. Source topics, campaigns and domain styles can still correlate with confidence; a within-cluster comparison controls broad theme only partially. Discovery has previously seen/fitting domains, while confirmation deliberately excludes them. The selected rule is a local experiment and is not authorized evidence for a global corpus cutoff.', '',
              'See review.html for full archived evidence, audited_scores.parquet for joined observations/scores, score_distributions.parquet, auc.parquet and rule_evaluation.parquet for metrics, and score_separation.png/confirmation_roc.png. The frozen manifests record IDs, splits, provenance, seeds and checksums.','']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    shutil.copyfile(__file__,output/Path(__file__).name)
    manifest.update(status='completed',finished_at=datetime.now(timezone.utc).isoformat(),
                    audit_counts={f'{c}:{w}':n for (c,w),n in Counter((r['cluster'],r['writing']) for r in rows).items()},
                    selected_rule=selected,evaluations=evaluations)
    manifest['outputs']={p.name:file_hash(p) for p in output.iterdir() if p.is_file() and p.name!='manifest.json'}
    save(output/'manifest.json',manifest)
    print(json.dumps({'selected':selected,'primary_confirmation':[r for r in primary if r['phase']=='confirmation'],
                      'mixture_confirmation':[r for r in evaluations if r['rule']=='unlabeled_bic_mixture' and r['phase']=='confirmation']},indent=2))


def export_candidates(output):
    """Materialize a local score quarantine without changing the source dataset."""
    manifest=json.loads((output/'manifest.json').read_text())
    if manifest['status']!='completed':raise ValueError('Complete the frozen score evaluation first')
    for name in ['scores.parquet','audited_scores.parquet','review_documents.parquet','frozen_rule.json']:
        if file_hash(output/name)!=manifest['outputs'][name]:raise ValueError(f'Audit output changed: {name}')
    for name,digest in manifest['input_checksums'].items():
        if file_hash(name)!=digest:raise ValueError(f'Frozen source changed: {name}')
    rule=json.loads((output/'frozen_rule.json').read_text())['selected']
    scores=[r for r in pq.read_table(output/'scores.parquet').to_pylist() if r['cluster']==139]
    # Only score columns enter this mask. Descriptive writing observations are
    # joined afterwards for review and never override a model score.
    flags=apply_rule(scores,rule)
    docs={r['review_id']:r for r in pq.read_table(output/'review_documents.parquet').to_pylist()}
    annotations={r['review_id']:r for r in pq.read_table(output/'writing_audit.parquet').to_pylist()}
    records=[docs[r['review_id']]|r|annotations[r['review_id']]|{'score_rule_flag':bool(flag)} for r,flag in zip(scores,flags)]
    table=pa.Table.from_pylist(records).replace_schema_metadata({
        b'scope':b'Experimental score-only quarantine for frozen Gemma UMAP10 seed42 cluster139; not a new corpus filter or classifier label store.',
        b'rule':json.dumps(rule).encode(),b'assignment_sha256':file_hash(CLUSTERS/'assignments.parquet').encode()})
    pq.write_table(table,output/'loan_score_flags.parquet',compression='zstd')
    pq.write_table(table.filter(pa.array(flags)),output/'loan_score_quarantine.parquet',compression='zstd')
    pq.write_table(table.filter(pa.array(~flags)),output/'loan_score_remainder.parquet',compression='zstd')
    summary={'cluster':139,'documents':len(scores),'flagged':int(flags.sum()),'remaining':int((~flags).sum()),
             'flagged_writing':dict(Counter(r['writing'] for r,b in zip(records,flags) if b)),
             'flagged_quality':dict(Counter(r['quality'] for r,b in zip(records,flags) if b)),
             'remaining_word_salad':sum(r['writing']=='word_salad' and not b for r,b in zip(records,flags)),
             'source_dataset_changed':False,'rule_inputs':'Saved logits only; no per-document text/label overrides.'}
    save(output/'quarantine_summary.json',summary)
    shutil.copyfile(__file__,output/'audit_cluster_scores_export.py')
    for name in ['loan_score_flags.parquet','loan_score_quarantine.parquet','loan_score_remainder.parquet',
                 'quarantine_summary.json','audit_cluster_scores_export.py']:
        manifest['outputs'][name]=file_hash(output/name)
    manifest['quarantine']=summary;save(output/'manifest.json',manifest)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','show','analyze','export'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=10)
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    if a.action=='prepare':prepare(a.output)
    elif a.action=='show':show(a.output,a.start,a.end,a.full)
    elif a.action=='analyze':analyze(a.output)
    else:export_candidates(a.output)
