"""Render and audit per-cluster logit shapes; no dataset changes."""

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from profile_cluster_logits import DEFAULT, OLD, fit_mixtures, low_component, write_rows
from audit_cluster_scores import save
from embed_cluster import file_hash

TITLES={4:'Gambling / lottery',22:'Football betting',56:'Dating / scraped fragments',84:'Recipes',
103:'Pregnancy / urology',139:'Loans',140:'Property / mortgages',148:'Anime / toys',
198:'Malware / browsers',200:'Software / music downloads',204:'Windows / programming',
228:'Trading',245:'Public health / COVID news',252:'Politics / commentary'}
COLORS={'coherent':'#248954','word_salad':'#d44736','mixed':'#9665aa','uncertain':'#777777'}


def summary(rows, flags):
    return {'reviewed':len(rows),'word_salad':sum(r['writing']=='word_salad' for r in rows),
        'coherent':sum(r['writing']=='coherent' for r in rows),'mixed':sum(r['writing']=='mixed' for r in rows),
        'word_salad_in_low':sum(bool(f) and r['writing']=='word_salad' for r,f in zip(rows,flags)),
        'coherent_in_low':sum(bool(f) and r['writing']=='coherent' for r,f in zip(rows,flags)),
        'content_bearing_in_low':sum(bool(f) and r['quality']=='content_bearing' for r,f in zip(rows,flags))}


def key_plot(output,members,audit):
    fig,axs=plt.subplots(2,2,figsize=(12,7.6))
    for ax,cluster in zip(axs.flat,[139,200,56,245]):
        x=np.array([r['good_word_margin'] for r in members if r['cluster']==cluster])
        model,_=fit_mixtures(x)
        ax.hist(x,bins=max(12,int(np.sqrt(len(x)))),density=True,color='#c9d1d9',edgecolor='white')
        grid=np.linspace(0,max(x)*1.05,400)
        for j,c in enumerate(np.argsort(model.means_.ravel())):
            ax.plot(grid,model.weights_[c]*norm.pdf(grid,model.means_[c,0],np.sqrt(model.covariances_[c,0,0])),ls='--',color=['#bd6a1c','#346ea1','#77569f'][j])
        for writing,color in COLORS.items():
            vals=[r['good_word_margin'] for r in audit if r['cluster']==cluster and r['writing']==writing]
            if vals:ax.plot(vals,np.full(len(vals),-.035),'|',color=color,transform=ax.get_xaxis_transform(),clip_on=False,alpha=.85,markersize=9)
        ax.set(title=f'{cluster}: {TITLES[cluster]} · {len(x)} documents',xlabel='logit_good − logit_word_salad',ylabel='Density',xlim=(0,max(x)*1.05));ax.grid(alpha=.15)
    fig.legend(handles=[Line2D([0],[0],ls='none',marker='|',color=col,markersize=10,label=w.replace('_',' ')) for w,col in COLORS.items() if w!='uncertain'],loc='upper center',bbox_to_anchor=(.5,.945),ncol=3)
    fig.suptitle('Some statistical components separate writing quality; others do not',fontsize=14)
    fig.text(.5,.008,'Gray: all cluster members. Dashed: score-only Gaussian components. Colored ticks: inspected writing quality.',ha='center',fontsize=10)
    for ax in axs.flat:ax.tick_params(axis='x',pad=12)
    for ax in np.asarray(axs).flat:ax.tick_params(axis='x',pad=12)
    fig.tight_layout(rect=(0,.02,1,.91));fig.savefig(output/'key_cluster_distributions.png',dpi=180);plt.close(fig)


def analyze(output):
    manifest=json.loads((output/'manifest.json').read_text())
    assert file_hash(output/'writing_audit.parquet')==manifest['review_audit_sha256']
    profiles=pq.read_table(output/'cluster_distributions.parquet').to_pylist()
    lookup={r['cluster']:r for r in profiles}
    members=pq.read_table(output/'member_scores.parquet').to_pylist()
    scores={r['sample_id']:r for r in members}
    audit=[]
    for p,origin in [(output/'writing_audit.parquet','new_score_stratified'),
                     (OLD/'audited_scores.parquet','prior_initial'),
                     (OLD/'fresh_transfer/audited_scores.parquet','prior_fresh')]:
        for r in pq.read_table(p).to_pylist():
            audit.append(r|scores[r['sample_id']]|{'audit_origin':origin,'audit_review_id':r['review_id']})
    assert len(audit)==len({r['sample_id'] for r in audit})==328
    write_rows(output/'audited_scores.parquet',audit)
    key_plot(output,members,audit)
    alternate=[];bootstrap=[]; evaluations=[]
    # All choices are unsupervised; audit observations are read only after fitting.
    for cluster in sorted(lookup):
        group=[r for r in members if r['cluster']==cluster];x=np.array([r['good_word_margin'] for r in group])
        raw,bics=fit_mixtures(x);logged,lbics=fit_mixtures(np.log1p(x))
        alternate.append({'cluster':cluster,'raw_components':raw.n_components,'log1p_components':logged.n_components,
            'log1p_bic_1':lbics[0],'log1p_bic_2':lbics[1],'log1p_bic_3':lbics[2],
            'log1p_bic_improvement_vs_one':lbics[0]-min(lbics),
            'log1p_component_means_in_margin_units':np.expm1(np.sort(logged.means_.ravel())).tolist(),
            'log1p_low_documents':int(low_component(logged,np.log1p(x)).sum())})
        if cluster not in TITLES:continue
        selected_flags=low_component(raw,x);rng=np.random.default_rng(20261103+cluster)
        for b in range(30):
            draw=rng.choice(x,len(x),replace=True);model,_=fit_mixtures(draw,seed=42+b,restarts=3)
            flags=low_component(model,x);union=(flags|selected_flags).sum()
            bootstrap.append({'cluster':cluster,'bootstrap':b,'components':model.n_components,
                'low_jaccard':float((flags&selected_flags).sum()/union) if union else None,
                'low_documents':int(flags.sum())})
        rows=[r for r in audit if r['cluster']==cluster];vals=np.array([r['good_word_margin'] for r in rows])
        for method,model,values in [('raw',raw,vals),('log1p',logged,np.log1p(vals))]:
            flags=low_component(model,values)
            evaluations.append({'cluster':cluster,'representation':method,'components':model.n_components,**summary(rows,flags)})
        binary=[r for r in rows if r['writing'] in ('word_salad','coherent')]
        y=np.array([r['writing']=='word_salad' for r in binary])
        if y.any() and not y.all():
            auc=float(roc_auc_score(y,[-r['good_word_margin'] for r in binary]))
        else:auc=None
        lookup[cluster]['audit_margin_auc']=auc
    write_rows(output/'transform_comparison.parquet',alternate)
    write_rows(output/'bootstrap.parquet',bootstrap)
    write_rows(output/'component_writing_audit.parquet',evaluations)

    # The population overview includes every cluster, not just audited examples.
    ordered=sorted(profiles,key=lambda r:r['median'])
    fig,axs=plt.subplots(1,3,figsize=(16,7),gridspec_kw={'width_ratios':[2,1,1]})
    ax=axs[0]
    for i,r in enumerate(ordered):
        color='#cb4938' if r['cluster'] in (139,200) else '#166d91' if r['cluster'] in TITLES else '#b2b8bd'
        ax.plot([r['q05'],r['q95']],[i,i],color=color,alpha=.55,lw=.8)
        ax.plot([r['q25'],r['q75']],[i,i],color=color,lw=1.8)
        ax.scatter(r['median'],i,color=color,s=5)
    ax.set(xlabel='good − word-salad logit',ylabel='279 clusters, sorted by median',title='Each cluster: 5–95%, IQR and median',ylim=(-3,282))
    axs[1].hist([r['median'] for r in profiles],bins=24,color='#2c7897')
    axs[1].set(xlabel='Within-cluster median margin',ylabel='Clusters',title='Different cluster score baselines')
    axs[2].bar(['1','2','3'],[sum(r['gmm_components']==i for r in profiles) for i in (1,2,3)],color=['#7b8b9b','#dda43b','#cb4938'])
    axs[2].set(xlabel='BIC-selected Gaussian components',ylabel='Clusters',title='Fit independently in each cluster')
    for ax in axs:ax.grid(alpha=.15)
    fig.suptitle('Retained Gemma pool: 41,172 assigned documents; no shared cutoff',fontsize=15)
    for ax in np.asarray(axs).flat:ax.tick_params(axis='x',pad=12)
    fig.tight_layout();fig.savefig(output/'all_cluster_distributions.png',dpi=170);plt.close(fig)

    fig,axs=plt.subplots(4,4,figsize=(18,15));selected=list(TITLES)
    for ax,cluster in zip(axs.flat,selected):
        group=[r for r in members if r['cluster']==cluster];x=np.array([r['good_word_margin'] for r in group])
        model,_=fit_mixtures(x)
        bins=np.histogram_bin_edges(x,bins='fd')
        if len(bins)<9:bins=np.linspace(min(x),max(x),9)
        ax.hist(x,bins=bins,density=True,color='#c9d1d9',edgecolor='white',label='All members')
        grid=np.linspace(0,max(x)*1.04,400)
        order=np.argsort(model.means_.ravel())
        for j,c in enumerate(order):
            y=model.weights_[c]*norm.pdf(grid,model.means_[c,0],np.sqrt(model.covariances_[c,0,0]))
            ax.plot(grid,y,color=['#bd6a1c','#346ea1','#77569f'][j],lw=1.7,ls='--')
        for writing,color in COLORS.items():
            vals=[r['good_word_margin'] for r in audit if r['cluster']==cluster and r['writing']==writing]
            if vals:ax.plot(vals,np.full(len(vals),-.035),marker='|',linestyle='none',color=color,
                           transform=ax.get_xaxis_transform(),clip_on=False,alpha=.8,markersize=8)
        r=lookup[cluster]; ax.set_title(f"{cluster}: {TITLES[cluster]}\nn={len(x)}; GMM={model.n_components}; ΔBIC={r['bic_improvement_vs_one']:.1f}",fontsize=10)
        ax.set(xlabel='good − word-salad logit',ylabel='Density',xlim=(0,max(x)*1.04));ax.grid(alpha=.15)
    for ax in list(axs.flat)[len(selected):]:ax.axis('off')
    handles=[Line2D([0],[0],color=col,marker='|',ls='none',markersize=10,label=w.replace('_',' ')) for w,col in COLORS.items() if any(r['writing']==w for r in audit)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.97),ncol=4)
    fig.suptitle('Independent cluster distributions; colored ticks are inspected documents',fontsize=16,y=.995)
    fig.text(.5,.005,'Gray: all cluster members. Dashed: fitted Gaussian components (not quality labels). Audits are exploratory/targeted, not prevalence estimates.',ha='center',fontsize=10)
    for ax in np.asarray(axs).flat:ax.tick_params(axis='x',pad=12)
    fig.tight_layout(rect=(0,.015,1,.945));fig.savefig(output/'selected_cluster_distributions.png',dpi=180);plt.close(fig)

    fig,axs=plt.subplots(2,3,figsize=(15,8.5))
    for ax,cluster in zip(axs.flat,[139,200,56,148,245,252]):
        group=[r for r in members if r['cluster']==cluster]
        ax.scatter([r['good_word_margin'] for r in group],[r['good_bad_margin'] for r in group],color='#c5cbd0',s=10,alpha=.6)
        for writing,color in COLORS.items():
            rr=[r for r in audit if r['cluster']==cluster and r['writing']==writing]
            ax.scatter([r['good_word_margin'] for r in rr],[r['good_bad_margin'] for r in rr],color=color,s=30,alpha=.8,marker='x' if writing=='word_salad' else 'o',label=writing)
        ax.set(title=f'{cluster}: {TITLES[cluster]}',xlabel='good − word-salad logit',ylabel='good − legible-bad logit');ax.grid(alpha=.15)
    fig.suptitle('Second classifier contrast: do low word-salad margins merely track promotion?',fontsize=14)
    for ax in np.asarray(axs).flat:ax.tick_params(axis='x',pad=12)
    fig.tight_layout();fig.savefig(output/'two_margin_scores.png',dpi=170);plt.close(fig)

    fig,axs=plt.subplots(3,4,figsize=(17,11))
    for pair,cluster in enumerate([139,200,4,148,56,245]):
        group=[r for r in members if r['cluster']==cluster]
        raw=np.array([r['good_word_margin'] for r in group])
        row=pair//2;col=(pair%2)*2
        for ax,transformed in [(axs[row,col],False),(axs[row,col+1],True)]:
            x=np.log1p(raw) if transformed else raw
            model,_=fit_mixtures(x)
            ax.hist(x,bins=max(10,int(np.sqrt(len(x)))),density=True,color='#c9d1d9',edgecolor='white')
            grid=np.linspace(0,max(x)*1.05,400)
            for j,c in enumerate(np.argsort(model.means_.ravel())):
                ax.plot(grid,model.weights_[c]*norm.pdf(grid,model.means_[c,0],np.sqrt(model.covariances_[c,0,0])),ls='--',color=['#bd6a1c','#346ea1','#77569f'][j])
            for writing,color in COLORS.items():
                vals=np.array([r['good_word_margin'] for r in audit if r['cluster']==cluster and r['writing']==writing])
                if transformed:vals=np.log1p(vals)
                if len(vals):ax.plot(vals,np.full(len(vals),-.035),'|',color=color,transform=ax.get_xaxis_transform(),clip_on=False,alpha=.8)
            ax.set(title=f"{cluster}: {TITLES[cluster]} · K={model.n_components}",xlabel='log(1 + margin)' if transformed else 'Raw margin',ylabel='Density',xlim=(0,max(x)*1.05));ax.grid(alpha=.15)
    fig.suptitle('Same documents, independently fitted raw and log-transformed margins',fontsize=15)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.955),ncol=4)
    for ax in np.asarray(axs).flat:ax.tick_params(axis='x',pad=12)
    fig.tight_layout(rect=(0,0,1,.925));fig.savefig(output/'raw_vs_log_distributions.png',dpi=175);plt.close(fig)

    # Readable records for every cluster plus a searchable offline shape gallery.
    sections=[];reviews={}
    for r in pq.read_table(output/'review_documents.parquet').to_pylist():reviews[r['sample_id']]=r
    for folder in [OLD,OLD/'fresh_transfer']:
        for r in pq.read_table(folder/'review_documents.parquet').to_pylist():reviews[r['sample_id']]=r
    evidence=[]
    for cluster in selected:
        pages=[]
        for r in [r for r in audit if r['cluster']==cluster]:
            text=reviews[r['sample_id']]
            pages.append(f"<details><summary>{html.escape(r['writing'])} · margin {r['good_word_margin']:.3f} · component {r['component']} · {html.escape(text['url'])}</summary><p>{html.escape(r['note'])}</p><pre>{html.escape(text['text'])}</pre></details>")
        evidence.append(f"<section><h2>{cluster}: {TITLES[cluster]}</h2>{''.join(pages)}</section>")
    style='body{max-width:1300px;margin:25px auto;padding:15px;font:15px system-ui}pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer;padding:8px}section{border-top:1px solid #ddd;padding:15px}svg{width:100%;height:155px}a{color:#176987}'
    (output/'review.html').write_text("<!doctype html><meta charset='utf-8'><title>Cluster writing evidence</title><style>"+style+'</style><h1>328 inspected documents</h1><p>108 new score-stratified reviews plus 220 prior reviews. Descriptive writing observations only; classifier labels unchanged.</p>'+''.join(evidence))
    for r in ordered:
        group=[a for a in members if a['cluster']==r['cluster']]; x=np.array([a['good_word_margin'] for a in group])
        count,edges=np.histogram(x,bins=25);height=max(count); xmax=max(edges[-1],1.)
        bars=''.join(f"<rect x='{20+900*lo/xmax:.2f}' y='{135-110*n/height:.2f}' width='{900*(hi-lo)/xmax:.2f}' height='{110*n/height:.2f}' fill='#5285a0'/>" for n,lo,hi in zip(count,edges[:-1],edges[1:]))
        svg=f"<svg viewBox='0 0 950 155' role='img' aria-label='Histogram of cluster margins'>{bars}<text x='20' y='152'>0</text><text x='875' y='152'>{xmax:.1f}</text></svg>"
        hint=html.escape(r['pilot_hint'] or 'No pilot description')
        sections.append(f"<section id='c{r['cluster']}'><h2>{r['cluster']}: {hint}</h2><p>n={r['documents']}; median={r['median']:.2f}; GMM components={r['gmm_components']}; ΔBIC={r['bic_improvement_vs_one']:.1f}; pilot overlap={r['pilot_overlap']} docs (hint only).</p>{svg}</section>")
    nav=' '.join(f"<a href='#c{c}'>{c}</a>" for c in TITLES)
    (output/'gallery.html').write_text("<!doctype html><meta charset='utf-8'><title>All cluster margin distributions</title><style>"+style+'</style><h1>All 279 cluster margin distributions</h1><p>Sorted by median; each histogram has its own x/y scales. Descriptions are exact-member pilot overlap hints, not inherited quality labels. Browser Find can search IDs/topics.</p><nav>'+nav+'</nav>'+''.join(sections))
    # Export all per-cluster rows enriched with independent review/sensitivity summaries.
    sensitivity={r['cluster']:r for r in alternate}
    enriched=[]
    for r in profiles:
        if r['cluster'] in TITLES:
            bs=[b for b in bootstrap if b['cluster']==r['cluster']]
            r=r|{'review_title':TITLES[r['cluster']],
                'bootstrap_multicomponent_fraction':sum(b['components']>1 for b in bs)/len(bs),
                'bootstrap_low_jaccard_median':float(np.median([b['low_jaccard'] for b in bs if b['low_jaccard'] is not None])) if any(b['low_jaccard'] is not None for b in bs) else None,
                'log1p_components':sensitivity[r['cluster']]['log1p_components']}
        else:r=r|{'review_title':None,'bootstrap_multicomponent_fraction':None,'bootstrap_low_jaccard_median':None,'log1p_components':sensitivity[r['cluster']]['log1p_components'],'audit_margin_auc':None}
        enriched.append(r)
    write_rows(output/'cluster_distributions_audited.parquet',enriched)
    manifest.update(status='analyzed',new_review_documents=108,prior_review_documents=220,total_review_documents=328,
        bootstrap={'replicates_per_selected_cluster':30,'sampling':'Document bootstrap with replacement, same n. Fit/reselect components each time; tests distribution-fit stability, not domain-independent quality validation.'},
        transform_check='Per-cluster BIC 1/2/3 on log1p(margin), all 279 clusters. Raw/log1p BIC values are not compared across representations.',
        packages={name:__import__('importlib.metadata',fromlist=['version']).version(name) for name in ['numpy','scipy','scikit-learn','pyarrow','matplotlib']})
    shutil.copyfile(__file__,output/Path(__file__).name)
    save(output/'manifest.json',manifest)
    print('cluster | raw/log components | bootstrap multi | bootstrap J | audited low word/coherent | AUC')
    for r in enriched:
        if r['cluster'] not in TITLES:continue
        e=next(e for e in evaluations if e['cluster']==r['cluster'] and e['representation']=='raw')
        le=next(e for e in evaluations if e['cluster']==r['cluster'] and e['representation']=='log1p')
        print(r['cluster'],r['gmm_components'],r['log1p_components'],round(r['bootstrap_multicomponent_fraction'],2),r['bootstrap_low_jaccard_median'],f"{e['word_salad_in_low']}/{e['word_salad']} word; {e['coherent_in_low']}/{e['coherent']} coherent",'log:',f"{le['word_salad_in_low']}/{le['word_salad']} word; {le['coherent_in_low']}/{le['coherent']} coherent",r['audit_margin_auc'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    args=parser.parse_args()
    with threadpool_limits(limits=1):analyze(args.output)
