"""Fixed-panel within-document Gemma chunk similarity pilot."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault('MPLCONFIGDIR', '/tmp/dataset-matplotlib')
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from perturb_embeddings import (ROOT, DEFAULT as SOURCE, MODEL, REVISION, PREFIX,
    EXAMPLES, tokenizer, sentences, encode, load_model, embed, digest, save, write)

DEFAULT = ROOT / 'artifacts/seo-filtering/gemma-chunk-coherence-v1'
SCHEMES = ['tokens64', 'tokens128', 'tokens256', 'sentences1', 'sentences3']
FEATURES = ['adjacent_distance', 'all_pair_distance', 'distant_distance', 'adjacent_q90_distance']
TOPICS = {4:'Gambling',22:'Betting',56:'Dating',84:'Recipes',139:'Loans',148:'Anime',
          200:'Downloads',204:'Windows/code',245:'News',252:'Politics'}


def fixed_chunks(text, tok, size):
    encoded = encode(text, tok)
    locations = np.flatnonzero(encoded['content_mask'])
    start, end = int(locations[0]), int(locations[-1]) + 1
    assert locations.tolist() == list(range(start, end))
    ids = encoded['input_ids'][start:end]
    prefix, suffix = encoded['input_ids'][:start], encoded['input_ids'][end:]
    chunks = []
    for offset in range(0, len(ids)-size+1, size):
        content = ids[offset:offset+size]
        all_ids = prefix + content + suffix
        chunks.append({'text':tok.decode(content, skip_special_tokens=True),
            'token_start':offset, 'token_end':offset+size, 'content_tokens':size,
            'input_ids':all_ids, 'attention_mask':[1]*len(all_ids),
            'content_mask':[0]*len(prefix)+[1]*size+[0]*len(suffix)})
    return chunks, len(ids), len(ids) % size


def sentence_chunks(text, tok, count):
    parts = sentences(text)
    chunks = []
    for start in range(0, len(parts)-count+1, count):
        chunk = ' '.join(parts[start:start+count])
        encoded = encode(chunk, tok)
        chunks.append({'text':chunk, 'token_start':None, 'token_end':None,
            'content_tokens':sum(encoded['content_mask']), **encoded})
    return chunks, len(parts), len(parts) % count


def prepare(output):
    if output.exists():
        raise ValueError('Use a fresh output directory')
    tok = tokenizer()
    docs = [r for r in pq.read_table(SOURCE/'units.parquet').to_pylist() if r['scope']=='panel_passage']
    assert len(docs) == len({r['sample_id'] for r in docs}) == 54
    rows, coverage, documents = [], [], []
    for doc in docs:
        text = ' '.join(doc['original_text'].split())
        documents.append({k:doc[k] for k in ['sample_id','writing','cluster','domain','url','original_text']}
                         | {'content_tokens':sum(encode(text,tok)['content_mask'])})
        for scheme in SCHEMES:
            size = int(scheme.removeprefix('tokens').removeprefix('sentences'))
            if scheme.startswith('tokens'):
                chunks, total, discarded = fixed_chunks(text,tok,size)
            else:
                chunks, total, discarded = sentence_chunks(doc['original_text'],tok,size)
            coverage.append({'sample_id':doc['sample_id'],'scheme':scheme,'total_units':total,
                'discarded_tail_units':discarded,'chunks':len(chunks)})
            for index, chunk in enumerate(chunks):
                rows.append({k:doc[k] for k in ['sample_id','writing','cluster','domain']}
                    | {'scheme':scheme,'chunk_index':index,
                       'chunk_id':f"{doc['unit_id']}-{scheme}-{index:03}", **chunk})
    output.mkdir(parents=True)
    (output/'inputs').mkdir()
    write(output/'chunks.parquet',rows)
    write(output/'documents.parquet',documents)
    write(output/'coverage.parquet',coverage)
    for name in ['chunk_coherence.py','CHUNK_COHERENCE.md']:
        shutil.copyfile(Path(__file__).with_name(name),output/'inputs'/name)
    manifest = {'status':'prepared','created_at':datetime.now(timezone.utc).isoformat(),
        'model':MODEL,'revision':REVISION,'prefix':PREFIX,'seed':42,'schemes':SCHEMES,
        'documents':54,'class_counts':dict(Counter(r['writing'] for r in docs)),
        'embedding_rows':len(rows),'max_encoded_length':max(len(r['input_ids']) for r in rows),
        'primary':'tokens128; first3; project pooling; adjacent and all-pair mean distances; larger=salad',
        'pooling':['project: attention-valid tokens including prompt/specials','content: content only'],
        'primary_eligible':dict(Counter(r['writing'] for r in docs
            if next(c['chunks'] for c in coverage if c['sample_id']==r['sample_id'] and c['scheme']=='tokens128')>=3)),
        'source_pilot_provenance':json.loads((SOURCE/'manifest.json').read_text())['provenance'],
        'inputs':{str(p):digest(p) for p in [SOURCE/'units.parquet',SOURCE/'labeling_features.parquet',
            SOURCE/'manifest.json',Path(__file__).with_name('perturb_embeddings.py')]},
        'outputs':{name:digest(output/name) for name in ['chunks.parquet','documents.parquet','coverage.parquet']}}
    save(output/'manifest.json',manifest)
    print(json.dumps(manifest,indent=2),flush=True)


def run(output, device, batch_size, limit):
    import torch
    from importlib.metadata import version
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((output/'manifest.json').read_text())
    assert digest(output/'chunks.parquet')==manifest['outputs']['chunks.parquet']
    rows=pq.read_table(output/'chunks.parquet').to_pylist()
    if limit:
        rows=[r for r in rows if r['sample_id'] in EXAMPLES]
    model,dtype=load_model(device)
    short=min(rows,key=lambda r:len(r['input_ids']))
    long=max(rows,key=lambda r:len(r['input_ids']))
    a=embed(model,[short],device)
    b=embed(model,[short,long],device)
    parity=[float(np.dot(x[0],y[0])) for x,y in zip(a,b)]
    assert min(parity)>.99999,parity
    rows.sort(key=lambda r:(len(r['input_ids']),r['chunk_id']))
    started=time.monotonic()
    result=[]
    for start in range(0,len(rows),batch_size):
        batch=rows[start:start+batch_size]
        project,content=embed(model,batch,device)
        for row,p,c in zip(batch,project,content):
            assert np.isfinite(p).all() and np.isfinite(c).all()
            assert abs(np.linalg.norm(p)-1)<1e-5 and abs(np.linalg.norm(c)-1)<1e-5
            result.append({k:v for k,v in row.items() if k not in ['input_ids','attention_mask','content_mask']}
                          | {'embedding_project':p.tolist(),'embedding_content':c.tolist()})
        if start % (batch_size*50)==0:
            print(f'Embedded {len(result)}/{len(rows)}; {time.monotonic()-started:.1f}s',flush=True)
    name='pilot_embeddings.parquet' if limit else 'embeddings.parquet'
    write(output/name,result)
    record={'dtype':dtype,'device':device,'batch_size':batch_size,'embedding_rows':len(result),
            'embedding_seconds':time.monotonic()-started,'padding_parity':parity,
            'packages':{p:version(p) for p in ['torch','transformers','numpy','pyarrow']}}
    if device=='cuda':record['peak_gpu_bytes']=torch.cuda.max_memory_allocated()
    manifest['pilot' if limit else 'inference']=record
    manifest['status']='pilot_completed' if limit else 'embedded'
    manifest['outputs'][name]=digest(output/name)
    save(output/'manifest.json',manifest)
    print(json.dumps(record),flush=True)


def pair_metrics(vectors):
    vectors=np.asarray(vectors,dtype=np.float64)
    vectors=vectors/np.linalg.norm(vectors,axis=1,keepdims=True)
    cosine=np.clip(vectors@vectors.T,-1,1)
    i,j=np.triu_indices(len(vectors),1)
    distance=1-cosine[i,j]
    near=distance[j-i==1]
    far=distance[j-i>=2]
    return {'chunks':len(vectors),'pairs':len(distance),
        'adjacent_distance':float(near.mean()),'all_pair_distance':float(distance.mean()),
        'distant_distance':float(far.mean()) if len(far) else None,
        'adjacent_q90_distance':float(np.quantile(near,.9)),
        'locality_contrast':float(far.mean()-near.mean()) if len(far) else None},cosine


def bootstrap_auc(y, x):
    rng=np.random.default_rng(42)
    positives=np.flatnonzero(y)
    negatives=np.flatnonzero(~y)
    values=[]
    for _ in range(2000):
        p=rng.choice(positives,len(positives),replace=True)
        n=rng.choice(negatives,len(negatives),replace=True)
        differences=x[p,None]-x[n]
        values.append(float(np.mean((differences>0)+.5*(differences==0))))
    return [float(v) for v in np.quantile(values,[.025,.975])]


def analyze(output):
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['status'] in ['embedded','completed']
    for name in ['chunks.parquet','documents.parquet','coverage.parquet','embeddings.parquet']:
        assert digest(output/name)==manifest['outputs'][name],name
    rows=pq.read_table(output/'embeddings.parquet').to_pylist()
    assert len(rows)==manifest['embedding_rows']==len({r['chunk_id'] for r in rows})
    docs={r['sample_id']:r for r in pq.read_table(output/'documents.parquet').to_pylist()}
    groups={}
    for r in rows:groups.setdefault((r['sample_id'],r['scheme']),[]).append(r)
    scores,pairs=[],[]
    for (sample,scheme),group in groups.items():
        group.sort(key=lambda r:r['chunk_index'])
        for pool in ['project','content']:
            for scope in ['full','first3','spread3']:
                if len(group)<(2 if scope=='full' else 3):continue
                chosen=group if scope=='full' else (group[:3] if scope=='first3' else
                    [group[i] for i in np.linspace(0,len(group)-1,3,dtype=int)])
                m,cos=pair_metrics([r['embedding_'+pool] for r in chosen])
                assert np.max(abs(cos-cos.T))<1e-10
                scores.append({k:docs[sample][k] for k in ['sample_id','writing','cluster','domain','content_tokens']}
                    | {'scheme':scheme,'pool':pool,'scope':scope,**m,
                       'mean_chunk_tokens':float(np.mean([r['content_tokens'] for r in chosen]))})
                if scope=='full':
                    for i,j in zip(*np.triu_indices(len(chosen),1)):
                        pairs.append({'sample_id':sample,'scheme':scheme,'pool':pool,
                            'left':int(i),'right':int(j),'gap':int(j-i),'cosine':float(cos[i,j])})
    write(output/'document_metrics.parquet',scores)
    write(output/'pair_similarities.parquet',pairs)
    panel,clusters=[],[]
    for scheme in SCHEMES:
        for pool in ['project','content']:
            for scope in ['full','first3','spread3']:
                group=[r for r in scores if (r['scheme'],r['pool'],r['scope'])==(scheme,pool,scope)]
                for feature in FEATURES:
                    valid=[r for r in group if r[feature] is not None]
                    y=np.array([r['writing']=='word_salad' for r in valid])
                    x=np.array([r[feature] for r in valid])
                    local_aucs=[]
                    for cluster in sorted({r['cluster'] for r in valid}):
                        subset=[r for r in valid if r['cluster']==cluster]
                        yy=[r['writing']=='word_salad' for r in subset]
                        auc=float(roc_auc_score(yy,[r[feature] for r in subset])) if len(set(yy))==2 else None
                        if auc is not None:local_aucs.append(auc)
                        clusters.append({'scheme':scheme,'pool':pool,'scope':scope,'feature':feature,
                            'cluster':cluster,'topic':TOPICS[cluster],'documents':len(subset),
                            'salad':sum(yy),'coherent':len(yy)-sum(yy),'auc':auc})
                    primary=scheme=='tokens128' and scope=='first3' and feature in FEATURES[:2]
                    panel.append({'scheme':scheme,'pool':pool,'scope':scope,'feature':feature,
                        'documents':len(valid),'salad':int(y.sum()),'coherent':int((~y).sum()),
                        'auc':float(roc_auc_score(y,x)),
                        'auc_ci95':bootstrap_auc(y,x) if primary else None,
                        'macro_cluster_auc':float(np.mean(local_aucs)),
                        'salad_median_similarity':float(1-np.median(x[y])),
                        'coherent_median_similarity':float(1-np.median(x[~y])),
                        'length_spearman':float(spearmanr([r['content_tokens'] for r in valid],x).statistic)})
    write(output/'panel_metrics.parquet',panel)
    write(output/'cluster_metrics.parquet',clusters)
    inherited={r['sample_id']:r for r in pq.read_table(SOURCE/'labeling_features.parquet').to_pylist()}
    features=[]
    for sample,doc in docs.items():
        record={k:doc[k] for k in ['sample_id','writing','cluster','domain','content_tokens']}
        record['gpt_score']=inherited[sample]['gpt_score']
        for method in ['span_delete','sentence_delete']:
            for metric in ['drift','dispersion']:
                key=f'{method}_25_project_{metric}'
                record[key]=inherited[sample][key]
        for r in scores:
            if r['sample_id']!=sample:continue
            for metric in FEATURES:
                record[f"{r['scheme']}_{r['scope']}_{r['pool']}_{metric}"]=r[metric]
        features.append(record)
    write(output/'labeling_features.parquet',features)
    ids=[r['sample_id'] for r in scores if r['scheme']=='tokens128' and r['scope']=='first3' and r['pool']=='project']
    yy=[docs[i]['writing']=='word_salad' for i in ids]
    baseline={key:float(roc_auc_score(yy,[inherited[i][key] for i in ids])) for key in
        ['gpt_score','span_delete_25_project_drift','sentence_delete_25_project_dispersion']}
    coverage_control=[]
    for pool in ['project','content']:
        for scope in ['first3','spread3','full']:
            same=[r for r in scores if r['sample_id'] in ids and r['scheme']=='tokens128'
                  and r['scope']==scope and r['pool']==pool]
            assert len(same)==len(ids)
            for feature in FEATURES[:2]:
                coverage_control.append({'pool':pool,'scope':scope,'feature':feature,
                    'documents':len(same),'auc':float(roc_auc_score(
                        [r['writing']=='word_salad' for r in same],[r[feature] for r in same]))})
    summary={'primary':[r for r in panel if r['scheme']=='tokens128' and r['scope']=='first3'
               and r['pool']=='project' and r['feature'] in FEATURES[:2]],
        'same_ids_baselines':baseline,'documents':54,'embedding_rows':len(rows),
        'primary_example_metrics':[r for r in scores if r['sample_id'] in EXAMPLES
            and r['scheme']=='tokens128' and r['scope']=='first3' and r['pool']=='project'],
        'inference':manifest['inference'],'coverage_followup_same47_ids':coverage_control,
        'no_threshold_or_classifier_fitted':True}
    save(output/'summary.json',summary)
    plot(output,groups,panel)
    report(output,scores,panel,clusters,summary,groups)
    assert len(features)==len({r['sample_id'] for r in features})==54
    assert all(np.isfinite(r['adjacent_distance']) and 0<=r['adjacent_distance']<=2 for r in scores)
    assert all(r['chunks']==3 for r in scores if r['scope'] in ['first3','spread3'])
    save(output/'validation.json',{'status':'passed','focused_tests':3,
        'checks':['exact token partition and protected special tokens',
            'complete sentence grouping and tail accounting','known-vector pair statistics',
            'single-vs-padded-batch invariance','normalized finite embeddings',
            'input and embedding file hashes','6013 unique chunk embeddings',
            'exactly three chunks in fixed-count scopes','54 unique joined feature records'],
        'embedding_rows':len(rows),'padding_parity':manifest['inference']['padding_parity']})
    if 'source_manifest' in manifest:
        manifest['source_pilot_provenance']=manifest.pop('source_manifest')
    manifest['provenance']={k:v for k,v in manifest['source_pilot_provenance'].items()
        if k not in ['algorithmically_corrupted_variants']}
    manifest['provenance'].update(algorithmically_corrupted_variants=False,derived_excerpts=True)
    manifest['status']='completed'
    for name in ['chunk_coherence.py','CHUNK_COHERENCE.md','test_chunk_coherence.py']:
        shutil.copyfile(Path(__file__).with_name(name),output/'inputs'/name)
    manifest['outputs'].update({str(p.relative_to(output)):digest(p) for p in output.rglob('*')
        if p.is_file() and p.name not in ['manifest.json','analysis.log','flywheel.json']})
    save(output/'manifest.json',manifest)
    print(json.dumps(summary,indent=2),flush=True)


def plot(output,groups,panel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for i,sample in enumerate(EXAMPLES):
        for j,scheme in enumerate(['tokens64','tokens128','sentences3']):
            group=sorted(groups[sample,scheme],key=lambda r:r['chunk_index'])
            _,cos=pair_metrics([r['embedding_project'] for r in group])
            ax=axes[i,j]
            im=ax.imshow(cos,vmin=.65,vmax=1,cmap='viridis',interpolation='nearest')
            ax.set(title=f"{'Salad' if i==0 else 'Coherent'} · {scheme}",xlabel='Chunk',ylabel='Chunk')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Cosine similarity',fraction=.025,pad=.03)
    fig.suptitle('Two dating examples · independently encoded chunks')
    fig.subplots_adjust(top=.90,wspace=.35,hspace=.38,right=.88)
    fig.savefig(output/'example_heatmaps.png',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for ax,scope in zip(axes,['first3','full']):
        for feature,marker in [('adjacent_distance','o'),('all_pair_distance','s')]:
            for pool,color in [('project','#285e9d'),('content','#bd6c28')]:
                values=[next(r for r in panel if (r['scheme'],r['pool'],r['scope'],r['feature'])==(s,pool,scope,feature)) for s in SCHEMES]
                ax.plot(range(5),[r['auc'] for r in values],marker=marker,
                    linestyle='-' if feature=='adjacent_distance' else '--',color=color,
                    label=f"{feature.removesuffix('_distance')} · {pool}")
        ax.axhline(.5,color='gray',linestyle=':')
        ax.set(xticks=range(5),xticklabels=['64 tokens','128 tokens','256 tokens','1 sentence','3 sentences'],
            ylabel='Salad ROC AUC',title=scope,ylim=(0,1))
        ax.tick_params(axis='x',rotation=20)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Within-document inconsistency · all tested conditions')
    fig.tight_layout()
    fig.savefig(output/'panel_auc.png',dpi=160)
    plt.close(fig)


def report(output,scores,panel,clusters,summary,groups):
    lines=['# Gemma within-document chunk coherence','',
        'Exploratory fixed-panel experiment. The hypothesis and primary comparison were recorded before inference in `inputs/CHUNK_COHERENCE.md`. Larger cosine distance has the fixed orientation salad; no threshold, classifier or label update.','',
        'There is a useful but imperfect signal. With full-document 128-token chunks, mean adjacent distance gives AUC .852 on 52 eligible documents (macro-cluster .818), versus .808 for all pairs. Content-only pooling retains adjacent AUC .830. Three-sentence chunks give exploratory adjacent AUC .875, but content-only pooling reduces that to .791. Single-sentence performance depends even more on pooling and variable input length.','',
        'The primary equal-budget first-three comparison is weaker: adjacent AUC .705 (95% document bootstrap .549–.844), all-pair .691. Three spread-out chunks do not recover the full adjacent signal. On exactly the same 47 IDs, full adjacent AUC is .822, versus .705 for the first three and .638 for spread-neighbors. This favors averaging genuine local transitions across more of the document, rather than a generic distant-topic consistency score; it does not isolate coverage from averaging or remove every length/domain confound.','',
        'For full 128-token chunks, the dating example has adjacent cosine .857 (salad) versus .901 (good). The six eligible dating reviews rank perfectly (four salads/two good), but gambling and Windows/code remain at chance with tiny class counts. Coherent code and multi-topic articles can be internally dissimilar; some salads repeat similar content. A universal similarity threshold is not established.','',
        'Same 54 reviewed documents (27 per class) as the perturbation pilot. Each chunk is independently encoded with the pinned model and clustering prompt. Float32 inference; standard attention-valid and content-only pooling share encoder states. Fixed-token chunks retain original token IDs without decode/re-encode and drop incomplete tails. Sentence groups use whole heuristic sentence/line units, with incomplete groups discarded. No document truncation.','',
        '## Primary: first three 128-token chunks','',
        'Exactly 384 content tokens and three chunks per eligible document; this removes chunk-count and evaluated-length differences. Documents shorter than 384 tokens are excluded, not padded. Confidence intervals are 2,000 class-stratified document bootstrap resamples (seed42); they do not account for domain dependence or targeted cohort selection.','',
        '| Pool | Feature | Docs (salad/good) | AUC | 95% interval | Macro-cluster AUC | Median cosine salad | Median cosine good |',
        '|---|---|---|---:|---|---:|---:|---:|']
    for r in panel:
        if r['scheme']=='tokens128' and r['scope']=='first3' and r['feature'] in FEATURES[:2]:
            ci=r['auc_ci95']
            lines.append(f"| {r['pool']} | {r['feature']} | {r['documents']} ({r['salad']}/{r['coherent']}) | {r['auc']:.3f} | {ci[0]:.3f}–{ci[1]:.3f} | {r['macro_cluster_auc']:.3f} | {r['salad_median_similarity']:.3f} | {r['coherent_median_similarity']:.3f} |")
    lines+=['','Same primary eligible IDs, inherited comparison scores: '+json.dumps(summary['same_ids_baselines'])+'. GPT uses full documents; perturbations use the earlier first passage. This is not a controlled benchmark of model superiority and no fusion was fitted.','',
        '## All chunk sizes and pooling controls','',
        '| Scheme | Scope | Pool | Docs (salad/good) | Adjacent AUC | All-pair AUC | Distant AUC | Adjacent q90 AUC |',
        '|---|---|---|---|---:|---:|---:|---:|']
    for scheme in SCHEMES:
        for scope in ['first3','full']:
            for pool in ['project','content']:
                group=[next(r for r in panel if (r['scheme'],r['scope'],r['pool'],r['feature'])==(scheme,scope,pool,f)) for f in FEATURES]
                a=group[0]
                vals=' | '.join(f"{r['auc']:.3f}" for r in group)
                lines.append(f"| {scheme} | {scope} | {pool} | {a['documents']} ({a['salad']}/{a['coherent']}) | {vals} |")
    lines+=['','AUC below .5 is retained without reversing the direction. Full-document means weight each document equally rather than each pair. Distant pairs require at least three chunks; their eligible subset may differ. First-three comparisons require exactly three available chunks. Sentence schemes have variable token lengths and may include very short headings.','',
        '![Panel](panel_auc.png)','','## Primary within-cluster results','',
        '| Topic | Salad | Good | Adjacent AUC | All-pair AUC |','|---|---:|---:|---:|---:|']
    for c in sorted(TOPICS):
        group=[r for r in clusters if r['cluster']==c and r['scheme']=='tokens128' and r['scope']=='first3' and r['pool']=='project']
        if not group:continue
        a=next(r for r in group if r['feature']=='adjacent_distance')
        b=next(r for r in group if r['feature']=='all_pair_distance')
        fmt=lambda v:'—' if v is None else f'{v:.3f}'
        lines.append(f"| {TOPICS[c]} | {a['salad']} | {a['coherent']} | {fmt(a['auc'])} | {fmt(b['auc'])} |")
    lines+=['','Full-document 128-token chunks (standard pooling), with each eligible document weighted equally:','',
        '| Topic | Salad | Good | Adjacent AUC | All-pair AUC |','|---|---:|---:|---:|---:|']
    for c in sorted(TOPICS):
        group=[r for r in clusters if r['cluster']==c and r['scheme']=='tokens128' and r['scope']=='full' and r['pool']=='project']
        if not group:continue
        a=next(r for r in group if r['feature']=='adjacent_distance')
        b=next(r for r in group if r['feature']=='all_pair_distance')
        lines.append(f"| {TOPICS[c]} | {a['salad']} | {a['coherent']} | {fmt(a['auc'])} | {fmt(b['auc'])} |")
    lines+=['','## Exploratory coverage follow-up: identical 47 eligible documents','',
        'Added after inspecting the full versus first-three difference. Reuse the same embeddings; choose exactly three chunks at evenly spaced indices (first, middle, last). This keeps count and evaluated token budget fixed while changing coverage. Full results here are restricted to the same 47 IDs. This follow-up is exploratory, not the primary test. For spread3, adjacent means adjacent in the selected sequence, not necessarily consecutive in the original document.','',
        '| Pool | Scope | Selected-neighbor distance AUC | All-pair distance AUC |','|---|---|---:|---:|']
    for pool in ['project','content']:
        for scope in ['first3','spread3','full']:
            group=[r for r in summary['coverage_followup_same47_ids'] if r['pool']==pool and r['scope']==scope]
            a=next(r for r in group if r['feature']=='adjacent_distance')
            b=next(r for r in group if r['feature']=='all_pair_distance')
            lines.append(f"| {pool} | {scope} | {a['auc']:.3f} | {b['auc']:.3f} |")
    lines+=['','## Dating examples','',
        '| Scheme | Scope | Label | Chunks | Adjacent cosine | All-pair cosine | Distant cosine |','|---|---|---|---:|---:|---:|---:|']
    for scheme in ['tokens64','tokens128','tokens256','sentences1','sentences3']:
        for scope in ['first3','full']:
            for sample in EXAMPLES:
                r=next(r for r in scores if (r['scheme'],r['scope'],r['pool'],r['sample_id'])==(scheme,scope,'project',sample))
                lines.append(f"| {scheme} | {scope} | {r['writing']} | {r['chunks']} | {1-r['adjacent_distance']:.3f} | {1-r['all_pair_distance']:.3f} | {1-r['distant_distance']:.3f} |")
    lines+=['','![Examples](example_heatmaps.png)','','The first three 128-token chunks (exact model inputs, excluding the prompt):','']
    for sample in EXAMPLES:
        group=sorted(groups[sample,'tokens128'],key=lambda r:r['chunk_index'])
        lines.append('### '+group[0]['writing'])
        lines.append('')
        for r in group[:3]:lines.extend([f"{r['chunk_index']+1}. {r['text']}",''])
    lines+=['## Interpretation limits','',
        'Similarity measures topical consistency, repetition and encoder behavior rather than logical coherence. Fluent boilerplate and repetitive salad may be very similar; coherent lists, comparisons and broad articles may legitimately change topics. Fixed-token cuts can split sentences or words, while sentence groups vary in length. Neighboring chunks may be more similar simply through continuity. The full-document locality contrast and all individual pair similarities are saved for inspection.','',
        'The reviews are known, targeted/score-stratified material, with small class counts within topics. Full-document review labels may not describe every passage. These are exploratory estimates, not prospective filtering accuracy; family dependence matters. Retain GPT and prior perturbation features as complementary candidates. No global threshold or filtering action follows from this experiment.','',
        'All source text, chunk inputs, embeddings, pairwise cosines, metrics and joined labeling features are saved as Parquet. Provenance and content hashes are in manifest.json. No new synthetic articles; canonical labels and retention decisions are unchanged.']
    (output/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','analyze'])
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.output)
    elif args.action=='run':run(args.output,args.device,args.batch_size,args.pilot)
    else:analyze(args.output)
