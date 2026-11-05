"""Describe score distributions within frozen retained Gemma clusters; no filtering."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from audit_cluster_scores import CLUSTERS, DECISIONS, VECTORS, LABELS, excerpt, save
from embed_cluster import file_hash

DEFAULT=Path('artifacts/seo-filtering/gemma2-cluster-distributions-v1')
OLD=Path('artifacts/seo-filtering/gemma2-cluster-score-audit-v1')
HINTS=Path('artifacts/seo-filtering/ffn-gemma2-v1-report/full_cluster_reference_hints.parquet')


def write_rows(path, rows):
    pq.write_table(pa.Table.from_pylist(rows),path,compression='zstd')


def fit_mixtures(x, seed=42, restarts=5):
    x=np.asarray(x,dtype=float).reshape(-1,1)
    models=[GaussianMixture(n_components=k,n_init=restarts,random_state=seed,
                            reg_covar=1e-5,max_iter=500).fit(x) for k in (1,2,3)]
    bics=[float(m.bic(x)) for m in models]
    return models[int(np.argmin(bics))],bics


def low_component(model,x):
    if model.n_components==1:return np.zeros(len(x),dtype=bool)
    return model.predict(np.asarray(x).reshape(-1,1))==int(np.argmin(model.means_.ravel()))


def kde_peaks(x,multiplier):
    grid=np.linspace(min(x)-np.std(x),max(x)+np.std(x),1000)
    kde=gaussian_kde(x,bw_method=lambda k:k.scotts_factor()*multiplier)
    density=kde(grid)
    indices,_=find_peaks(density,prominence=.05*density.max())
    return grid[indices].tolist()


def profile(output):
    output.mkdir(parents=True,exist_ok=True)
    if (output/'manifest.json').exists():raise ValueError('Existing run; choose another directory')
    decisions={r['sample_id']:r for r in pq.read_table(DECISIONS).to_pylist()}
    assignments=pq.read_table(CLUSTERS/'assignments.parquet').to_pylist()
    labels={r['sample_id']:r for r in pq.read_table(LABELS).to_pylist()}
    hints={r['cluster']:r for r in pq.read_table(HINTS).to_pylist()}
    members=[]
    for r in assignments:
        d=decisions[r['sample_id']];lab=labels[r['sample_id']]
        assert d['retained'] and d['prediction']=='good_text'
        members.append(r|{'good_word_margin':d['logit_good_text']-d['logit_word_salad'],
            'good_bad_margin':d['logit_good_text']-d['logit_legible_bad'],
            'logit_good':d['logit_good_text'],'logit_word':d['logit_word_salad'],
            'logit_bad':d['logit_legible_bad'],'p_good':d['p_good_text'],
            'domain':lab['split_group'],'canonical_label':lab['label'],'canonical_source':lab['source']})
    rows=[];models={}
    for cluster in sorted(hints):
        group=[r for r in members if r['cluster']==cluster]
        x=np.array([r['good_word_margin'] for r in group]);assert len(x)==hints[cluster]['documents']
        model,bics=fit_mixtures(x);models[cluster]=model
        low=low_component(model,x)
        order=np.argsort(model.means_.ravel()); mapping={int(c):i for i,c in enumerate(order)}
        components=model.predict(x.reshape(-1,1));post=model.predict_proba(x.reshape(-1,1))
        for r,c,p,l in zip(group,components,post,low):
            r.update(component=mapping[int(c)],component_confidence=float(p[c]),low_component=bool(l))
        mid=np.median(x);mad=1.4826*np.median(abs(x-mid))
        quant=np.quantile(x,[0,.05,.1,.25,.5,.75,.9,.95,1])
        means=model.means_.ravel()[order];sd=np.sqrt(model.covariances_.ravel()[order])
        half=np.random.default_rng(20261103+cluster).permutation(len(x))
        halves=[half[:len(x)//2],half[len(x)//2:]]
        half_models=[fit_mixtures(x[ii],seed=42,restarts=3)[0] for ii in halves]
        half_flags=[low_component(m,x) for m in half_models]
        union=np.logical_or(*half_flags).sum()
        jc=float(np.logical_and(*half_flags).sum()/union) if union else None
        domains=Counter(r['domain'] for r in group)
        lows=Counter(r['domain'] for r in group if r['low_component'])
        rows.append({'cluster':cluster,'documents':len(x),'pilot_hint':hints[cluster]['dominant_pilot_description'],
            'pilot_overlap':hints[cluster]['dominant_pilot_overlap'],
            **dict(zip(['min','q05','q10','q25','median','q75','q90','q95','max'],map(float,quant))),
            'mean':float(x.mean()),'sd':float(x.std()),'mad_scale':float(mad),
            'p_good_exactly_one_fraction':float(np.mean([r['p_good']==1 for r in group])),
            'gmm_components':model.n_components,'bic_1':bics[0],'bic_2':bics[1],'bic_3':bics[2],
            'bic_improvement_vs_one':bics[0]-min(bics),'component_means':means.tolist(),
            'component_sd':sd.tolist(),'component_weights':model.weights_[order].tolist(),
            'lowest_next_separation':float(abs(means[1]-means[0])/np.sqrt((sd[0]**2+sd[1]**2)/2)) if len(means)>1 else None,
            'low_component_documents':int(low.sum()),'split_half_components':[m.n_components for m in half_models],
            'split_half_low_jaccard':jc,'kde_modes_scott':kde_peaks(x,1),
            'kde_modes_smooth':kde_peaks(x,1.5),
            'domains':len(domains),'largest_domain_fraction':max(domains.values())/len(x),
            'low_component_largest_domain':lows.most_common(1)[0][0] if lows else None,
            'low_component_largest_domain_fraction':max(lows.values())/sum(lows.values()) if lows else None})
    # Noise is a separate pool, not a semantic cluster or a purity estimate.
    for r in members:
        if r['cluster']==-1:r.update(component=-1,component_confidence=None,low_component=False)
    write_rows(output/'cluster_distributions.parquet',rows)
    write_rows(output/'member_scores.parquet',members)
    inputs=[DECISIONS,CLUSTERS/'assignments.parquet',CLUSTERS/'clusters.parquet',HINTS,LABELS,
            OLD/'audited_scores.parquet',OLD/'fresh_transfer/audited_scores.parquet']
    for p in [Path('artifacts/seo-classifier/ffn-gemma2-v1/manifest.json'),
              Path('artifacts/seo-embeddings/gemma2-100k/manifest.json'),
              Path('artifacts/seo-embeddings/gemma2-filtered-100k-clusters/manifest.json')]:inputs.append(p)
    save(output/'manifest.json',{'status':'profiled','created_at':datetime.now(timezone.utc).isoformat(),
        'seed':42,'split_half_seed_base':20261103,'clusters':len(rows),'assigned_documents':sum(r['documents'] for r in rows),
        'scope':'Frozen retained pool only, positive good-word margins by construction. Fit each cluster independently. Pilot descriptions are overlap hints, not inherited purity labels. No classifier labels or keep/drop changes.',
        'method':{'score':'raw logit_good_text - raw logit_word_salad',
                  'mixture':'Per-cluster 1/2/3 univariate Gaussian components, BIC minimum, 5 initializations; component labels ordered by score mean.',
                  'kde':'Scott bandwidth and 1.5 times Scott, 5% of maximum density peak prominence; descriptive sensitivity, not a multimodality significance test.',
                  'stability':'Random document halves; independently reselect 1/2/3 components; score all original members and compare low-component Jaccard. Does not ensure independence between domains.',
                  'warning':'A Gaussian component can model skew/tails and need not correspond to a density mode or writing quality. Low-score component is an exploratory candidate only.'},
        'input_checksums':{str(p):file_hash(p) for p in inputs}})
    shutil.copyfile(__file__,output/Path(__file__).name)
    print('Clusters',len(rows),'GMM components',dict(Counter(r['gmm_components'] for r in rows)))
    for title,subset in [('LOW MEDIAN',sorted(rows,key=lambda r:r['median'])[:12]),
                         ('STRONG MIXTURES',sorted([r for r in rows if r['gmm_components']>1],key=lambda r:-r['bic_improvement_vs_one'])[:12])]:
        print(title)
        for r in subset:print(r['cluster'],r['documents'],round(r['median'],2),r['gmm_components'],round(r['bic_improvement_vs_one'],1),r['split_half_low_jaccard'],r['pilot_hint'])


def prepare(output,clusters):
    profiles={r['cluster']:r for r in pq.read_table(output/'cluster_distributions.parquet').to_pylist()}
    members=pq.read_table(output/'member_scores.parquet').to_pylist()
    # Three uniform documents per score third, with fresh order hiding component/score.
    chosen=[]
    known=set()
    for p in [OLD/'audited_scores.parquet',OLD/'fresh_transfer/audited_scores.parquet']:
        known.update(pq.read_table(p,columns=['sample_id'])['sample_id'].to_pylist())
    for cluster in clusters:
        group=sorted([r for r in members if r['cluster']==cluster and r['sample_id'] not in known],key=lambda r:r['good_word_margin'])
        rng=np.random.default_rng(20261103+cluster)
        for third,indices in enumerate(np.array_split(np.arange(len(group)),3)):
            for ix in rng.choice(indices,min(3,len(indices)),replace=False):
                chosen.append(group[int(ix)]|{'sampling_stratum':third})
    ids={r['sample_id'] for r in chosen}
    source=pq.read_table(VECTORS,columns=['sample_id','original_id','url','text','subset']).to_pylist()
    texts={r['sample_id']:r for r in source if r['sample_id'] in ids}
    rng=np.random.default_rng(2026110301);rng.shuffle(chosen)
    review=[];scores=[]
    for i,row in enumerate(chosen):
        text=texts[row['sample_id']]
        review.append(text|{'review_id':i,'cluster':row['cluster'],'display_excerpt':excerpt(text['text'])})
        scores.append(row|{'review_id':i})
    write_rows(output/'review_documents.parquet',review)
    write_rows(output/'review_scores.parquet',scores)
    m=json.loads((output/'manifest.json').read_text());m.update(status='reviewing',review_clusters=clusters,
        review_protocol='Exploratory score-stratified sample, three uniform docs in each score third per chosen cluster, excluding prior audits; shuffled display hides scores/components/strata and canonical labels. Read beginning/middle/end excerpts; full text for ambiguities. Does not estimate purity or provide independent validation.',
        review_seed=2026110301,review_documents=len(review))
    m['input_checksums'][str(VECTORS)]=file_hash(VECTORS)
    save(output/'manifest.json',m)
    print('Prepared',len(review),'documents')


def show(output,start,end,full):
    for r in pq.read_table(output/'review_documents.parquet').to_pylist():
        if start<=r['review_id']<end:print(f"\nREVIEW {r['review_id']} | CLUSTER {r['cluster']} | {r['url']}\n{r['text'] if full else r['display_excerpt']}")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['profile','prepare','show'])
    p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--clusters',type=int,nargs='+')
    p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=20)
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.action=='profile':profile(a.output)
        elif a.action=='prepare':prepare(a.output,a.clusters)
        else:show(a.output,a.start,a.end,a.full)
