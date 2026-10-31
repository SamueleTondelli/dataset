"""Matched-document E5 / EmbeddingGemma 2 clustering comparison."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import shutil
import time

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for key,name in [('HF_HOME','huggingface'),('MPLCONFIGDIR','matplotlib'),('NUMBA_CACHE_DIR','numba')]:
    os.environ.setdefault(key,str(ROOT/'artifacts/.cache'/name))
os.environ.setdefault('NUMBA_NUM_THREADS','4')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from embed_cluster import embed_checkpointed, embed_documents, file_hash
from refine_clusters import stability, summarize

MODEL='google/embeddinggemma-2'
REVISION='f9972ac22e696a105c482202646979e33e4b5a1e'
REFERENCE='intfloat/multilingual-e5-small'
REFERENCE_REVISION='614241f622f53c4eeff9890bdc4f31cfecc418b3'
PREFIX='task: clustering | query: '
SOURCE=ROOT/'artifacts/seo-filtering/ffn-v2-100k/retained/embeddings.parquet'
METHODS=('pca67_leaf20_5','umap10_seed42_leaf50_10','umap10_seed43_leaf50_10')


def now():return datetime.now(timezone.utc).isoformat()


def save(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temporary.replace(path)


def choose_rows(subsets,size,seed):
    if not 1<=size<=len(subsets):raise ValueError('Sample size exceeds source or is empty')
    if size==len(subsets):return np.arange(size)
    rng=np.random.default_rng(seed);names=sorted(set(subsets));selected=[]
    budgets=[size//len(names)+(i<size%len(names)) for i in range(len(names))]
    for name,n in zip(names,budgets):
        pool=np.flatnonzero(np.asarray(subsets)==name)
        if n>len(pool):raise ValueError('Not enough rows in an original source subset')
        selected.extend(rng.choice(pool,n,replace=False).tolist())
    return np.array(sorted(selected))


def prepare(args):
    args.run.mkdir(parents=True,exist_ok=False)
    table=pq.read_table(args.source)
    indices=choose_rows(table['subset'].to_pylist(),args.size,args.seed)
    sample=table.take(indices)
    for name in ['e5','gemma2','inputs']:(args.run/name).mkdir()
    pq.write_table(sample,args.run/'e5/embeddings.parquet',compression='zstd')
    pq.write_table(sample.drop(['embedding','chunks','tokens']),args.run/'samples.parquet',compression='zstd')
    shutil.copyfile(args.source.with_name('manifest.json'),args.run/'inputs/source_manifest.json')
    for path in [Path(__file__),ROOT/'experiments/seo/embed_cluster.py',ROOT/'experiments/seo/refine_clusters.py',ROOT/'pyproject.toml',ROOT/'uv.lock']:
        shutil.copyfile(path,args.run/'inputs'/path.name)
    model=json.loads(args.source.with_name('manifest.json').read_text())['model']
    if model['id']!=REFERENCE or model['revision']!=REFERENCE_REVISION:raise ValueError('Unexpected reference encoder')
    manifest={'status':'prepared','created_at':now(),'source':str(args.source.resolve()),'source_sha256':file_hash(args.source),
              'source_documents':len(table),'documents':len(sample),'seed':args.seed,
              'source_counts':dict(Counter(sample['subset'].to_pylist())),
              'sample_sha256':file_hash(args.run/'samples.parquet'),'e5_sha256':file_hash(args.run/'e5/embeddings.parquet'),
              'reference_model':model,'gemma_model':{'id':MODEL,'revision':REVISION,'license':'Apache-2.0','prefix':PREFIX,'dimension':768},
              'protocol':{'chunk_tokens':384,'chunk_tokenizer':REFERENCE,'chunk_tokenizer_revision':REFERENCE_REVISION,
                          'chunk_pooling':'attention-masked mean of final projected token states, including prompt; L2 normalize each chunk',
                          'document_pooling':'reference-token-weighted mean of chunk vectors, then L2 normalize',
                          'notes':['Identical document IDs, text, chunk boundaries and chunk aggregation weights in both encoders.',
                                   'Gemma uses its recommended clustering prompt; E5 retains the earlier query prompt.',
                                   'Both see all document text; no head/tail truncation.',
                                   'Gemma is evaluated at full 768D and E5 at its native 384D.',
                                   'The selected pool was previously retained by an E5-based FFN; conclusions are conditional on that selection.',
                                   'No E5 classifier is applied to Gemma vectors, and no new quality labels are assigned.',
                                   'The model card claims 100+ languages but does not list Italian-specific training coverage; this is an empirical Italian comparison.']}}
    save(args.run/'manifest.json',manifest)
    print(json.dumps({'documents':len(sample),'subsets':manifest['source_counts']}),flush=True)


def load_encoder(device):
    import torch
    from transformers import AutoConfig,AutoModel,AutoTokenizer
    cache=str(ROOT/'artifacts/.cache/huggingface/hub')
    dtype=torch.bfloat16 if device=='cuda' and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,cache_dir=cache)
    tokenizer.model_max_length=8192  # Released context window; tokenizer metadata has an unbounded sentinel.
    reference=AutoTokenizer.from_pretrained(REFERENCE,revision=REFERENCE_REVISION,cache_dir=cache,local_files_only=True)
    config=AutoConfig.from_pretrained(MODEL,revision=REVISION,cache_dir=cache)
    config.vision_config=None;config.audio_config=None
    model=AutoModel.from_pretrained(MODEL,revision=REVISION,config=config,cache_dir=cache,dtype=dtype,attn_implementation='sdpa').to(device).eval()
    torch.set_num_threads(4);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    return model,tokenizer,reference,str(dtype)


def embed(args,benchmark=False):
    import torch
    manifest=json.loads((args.run/'manifest.json').read_text())
    if file_hash(args.run/'samples.parquet')!=manifest['sample_sha256']:raise ValueError('Samples changed')
    table=pq.read_table(args.run/'samples.parquet')
    model,tokenizer,reference,dtype=load_encoder(args.device)
    options={'device':args.device,'batch_size':args.batch_size,'chunk_tokens':384,'prefix':PREFIX,'chunk_tokenizer':reference}
    if benchmark:
        subset=table.slice(0,min(64,len(table)))
        embed_documents(subset['embedding_text'].to_pylist()[:2],model,tokenizer,**options)
        if args.device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.monotonic();vectors,chunks,tokens=embed_documents(subset['embedding_text'].to_pylist(),model,tokenizer,**options)
        if args.device=='cuda':torch.cuda.synchronize()
        seconds=time.monotonic()-start
        result={'documents':len(subset),'chunks':int(chunks.sum()),'seconds':seconds,'documents_per_second':len(subset)/seconds,
                'estimated_sample_minutes':len(table)*seconds/len(subset)/60,'dtype':dtype,
                'peak_vram_gib':torch.cuda.max_memory_allocated()/2**30 if args.device=='cuda' else None,
                'dimension':vectors.shape[1],'finite':bool(np.isfinite(vectors).all())}
        save(args.run/'benchmark.json',result);print(json.dumps(result),flush=True);return
    manifest['status']='embedding';manifest['embedding_started_at']=now();save(args.run/'manifest.json',manifest)
    params={'sample_sha256':manifest['sample_sha256'],'model':MODEL,'revision':REVISION,'dtype':dtype,'batch_size':args.batch_size,
            'chunk_tokenizer':REFERENCE,'chunk_tokenizer_revision':REFERENCE_REVISION,'chunk_tokens':384,'prefix':PREFIX,
            'pooling':manifest['protocol']['document_pooling']}
    try:
        start=time.monotonic()
        vectors,chunks,tokens=embed_checkpointed(table,model,tokenizer,args.run/'checkpoints',params,**options)
        reference_stats=pq.read_table(args.run/'e5/embeddings.parquet',columns=['chunks','tokens'])
        np.testing.assert_array_equal(chunks,reference_stats['chunks'].to_numpy())
        np.testing.assert_array_equal(tokens,reference_stats['tokens'].to_numpy())
        result=table.append_column('embedding',pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()),vectors.shape[1]))
        result=result.append_column('chunks',pa.array(chunks)).append_column('tokens',pa.array(tokens))
        pq.write_table(result,args.run/'gemma2/embeddings.parquet',compression='zstd')
        manifest.update(status='embedded',embedding_finished_at=now(),embedding_seconds=time.monotonic()-start,
                        dtype=dtype,embedding_chunks=int(chunks.sum()),gemma_sha256=file_hash(args.run/'gemma2/embeddings.parquet'),
                        packages={name:version(name) for name in ['torch','transformers','pyarrow','numpy']})
        save(args.run/'gemma2/manifest.json',{'status':'completed','model':manifest['gemma_model']|{'pooling':manifest['protocol']['document_pooling']},
                                          'outputs':{'embeddings.parquet':manifest['gemma_sha256']}})
        save(args.run/'manifest.json',manifest);print('Saved verified Gemma embeddings.',flush=True)
    except BaseException as error:
        manifest.update(status='embedding_interrupted',error=f'{type(error).__name__}: {error}');save(args.run/'manifest.json',manifest);raise


def cluster(args):
    from sklearn.cluster import HDBSCAN
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits
    from pynndescent import NNDescent
    from umap import UMAP
    manifest=json.loads((args.run/'manifest.json').read_text())
    if manifest['status'] not in ['embedded','clustering_interrupted','clustering']:raise ValueError('Embeddings not ready')
    manifest['status']='clustering';manifest['clustering_started_at']=now()
    manifest['clustering_protocol']={'pca':{'dimensions':67,'solver':'full','whiten':False,'hdbscan_leaf':[20,5]},'umap':{'dimensions':10,'neighbors':30,'min_dist':0,'metric':'cosine','seeds':[42,43],'hdbscan_leaf':[50,10]},'original_neighbors':{'method':'NNDescent','metric':'cosine','neighbors_built':15,'neighbors_evaluated':10,'seed':42},'threads':4}
    save(args.run/'manifest.json',manifest)
    results=[];seeds=[];all_labels={};neighbors_by_encoder={};ids=None
    try:
        for encoder in ['e5','gemma2']:
            path=args.run/encoder/'embeddings.parquet'
            if file_hash(path)!=manifest['e5_sha256' if encoder=='e5' else 'gemma_sha256']:raise ValueError('Embedding file changed')
            table=pq.read_table(path)
            current_ids=table['sample_id'].to_pylist()
            if ids is None:ids=current_ids
            if current_ids!=ids:raise ValueError('Encoder rows differ')
            x=table['embedding'].combine_chunks().values.to_numpy().reshape(len(table),-1).copy()
            directory=args.run/encoder/'clustering';directory.mkdir(exist_ok=True)
            print(f'{encoder}: fitting PCA67 and original-space neighbors for {len(table):,} identical documents',flush=True)
            with threadpool_limits(limits=4):
                pca=PCA(n_components=67,svd_solver='full',whiten=False).fit(x.astype(np.float64))
                projected=pca.transform(x)
            index=NNDescent(x,n_neighbors=15,metric='cosine',random_state=42,n_jobs=4)
            neighbors=np.array([[j for j in row if j!=i][:10] for i,row in enumerate(index.neighbor_graph[0])])
            neighbors_by_encoder[encoder]=neighbors
            def fit_run(name,vectors,size,samples):
                run=directory/name;run.mkdir(exist_ok=True)
                if (run/'assignments.parquet').exists() and (run/'metrics.json').exists():
                    saved=pq.read_table(run/'assignments.parquet')
                    if saved['sample_id'].to_pylist()!=ids:raise ValueError('Cached clustering IDs differ')
                    result=json.loads((run/'metrics.json').read_text());labels=saved['cluster'].to_numpy()
                else:
                    start=time.monotonic()
                    with threadpool_limits(limits=4):model=HDBSCAN(min_cluster_size=size,min_samples=samples,cluster_selection_method='leaf',metric='euclidean',n_jobs=4,copy=True).fit(vectors)
                    labels=model.labels_
                    metrics,catalog,review=summarize(table,x,labels,model.probabilities_,neighbors,42)
                    result={'encoder':encoder,'method':name,'documents':len(table),'input_dimensions':x.shape[1],
                            'pca67_variance':float(pca.explained_variance_ratio_.sum()),'seconds':time.monotonic()-start,**metrics}
                    pq.write_table(pa.table({'sample_id':table['sample_id'],'cluster':labels,'probability':model.probabilities_}),run/'assignments.parquet',compression='zstd')
                    pq.write_table(pa.Table.from_pylist(catalog),run/'clusters.parquet',compression='zstd')
                    pq.write_table(pa.Table.from_pylist(review),run/'review.parquet',compression='zstd')
                    save(run/'metrics.json',result)
                all_labels[encoder,name]=labels;results.append(result);print(json.dumps(result),flush=True)
                pq.write_table(pa.Table.from_pylist(results),args.run/'comparison.parquet',compression='zstd')
            fit_run(METHODS[0],projected,20,5)
            for seed,method in zip([42,43],METHODS[1:]):
                path=directory/f'umap_seed{seed}.pkl'
                if path.exists():
                    with path.open('rb') as stream:reducer=pickle.load(stream)
                else:
                    print(f'{encoder}: fitting UMAP10 seed {seed}',flush=True)
                    reducer=UMAP(n_components=10,n_neighbors=30,min_dist=0,metric='cosine',random_state=seed,n_jobs=1).fit(x)
                    temporary=path.with_suffix('.tmp')
                    with temporary.open('wb') as stream:pickle.dump(reducer,stream,protocol=pickle.HIGHEST_PROTOCOL)
                    temporary.replace(path)
                fit_run(method,reducer.embedding_,50,10)
            metric,matches=stability(all_labels[encoder,METHODS[1]],all_labels[encoder,METHODS[2]])
            seeds.append({'encoder':encoder,**metric})
            pq.write_table(pa.Table.from_pylist(matches),directory/'seed_matches.parquet',compression='zstd')
        cross=[]
        for method in METHODS:
            metric,matches=stability(all_labels['e5',method],all_labels['gemma2',method])
            cross.append({'method':method,**metric})
            pq.write_table(pa.Table.from_pylist(matches),args.run/f'cross_model_matches_{method}.parquet',compression='zstd')
        overlap=np.array([len(set(a)&set(b))/10 for a,b in zip(neighbors_by_encoder['e5'],neighbors_by_encoder['gemma2'])])
        pq.write_table(pa.table({'sample_id':ids,'knn_overlap_fraction':overlap}),args.run/'neighbor_overlap.parquet',compression='zstd')
        pq.write_table(pa.Table.from_pylist(seeds),args.run/'seed_stability.parquet',compression='zstd')
        pq.write_table(pa.Table.from_pylist(cross),args.run/'cross_model_partition_changes.parquet',compression='zstd')
        manifest.update(status='clustered',results=results,seed_stability=seeds,cross_model=cross,mean_knn_overlap=float(overlap.mean()))
        save(args.run/'manifest.json',manifest)
    except BaseException as error:
        manifest.update(status='clustering_interrupted',error=f'{type(error).__name__}: {error}');save(args.run/'manifest.json',manifest);raise


def report(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    manifest=json.loads((args.run/'manifest.json').read_text())
    if manifest['status']!='clustered':raise ValueError('Paired clustering is not complete')
    output=args.run/'report';output.mkdir(exist_ok=False)
    original=ROOT/'artifacts/seo-embeddings/filtered-ffn-v2'
    source_catalog=ROOT/'artifacts/seo-embeddings/filtered-ffn-v2-comparison/cluster_catalog.parquet'
    old={r['sample_id']:r['cluster'] for r in pq.read_table(original/'joint/umap10_seed42_leaf50_10/assignments.parquet').to_pylist()}
    names={r['cluster']:r.get('description',r['description_from_largest_overlap']) for r in pq.read_table(source_catalog).to_pylist()}
    views={};assignments={};topics=[];family_tracking=[];review=[]
    from umap import UMAP
    for encoder in ['e5','gemma2']:
        table=pq.read_table(args.run/encoder/'embeddings.parquet',columns=['sample_id','embedding'])
        ids=table['sample_id'].to_pylist();old_labels=np.array([old.get(key,-2) for key in ids])
        x=table['embedding'].combine_chunks().values.to_numpy().reshape(len(table),-1).copy()
        directory=args.run/encoder/'clustering'
        with (directory/'umap_seed42.pkl').open('rb') as stream:reducer=pickle.load(stream)
        graph={}
        if hasattr(reducer,'_knn_indices'):
            if reducer._knn_indices.shape[0]!=len(x):raise ValueError('Display graph mismatch')
            graph={'precomputed_knn':(reducer._knn_indices,reducer._knn_dists,getattr(reducer,'_knn_search_index',None))}
        print(f'{encoder}: fitting independent 2D display',flush=True)
        display=UMAP(n_components=2,n_neighbors=30,min_dist=.1,metric='cosine',random_state=42,n_jobs=1,**graph).fit(x)
        xy=display.embedding_;views[encoder]=xy
        with (output/f'{encoder}_display.pkl').open('wb') as stream:pickle.dump(display,stream,protocol=pickle.HIGHEST_PROTOCOL)
        labels={}
        for method in METHODS:
            saved=pq.read_table(directory/method/'assignments.parquet')
            if saved['sample_id'].to_pylist()!=ids:raise ValueError('Report assignment IDs differ')
            labels[method]=saved['cluster'].to_numpy();assignments[encoder,method]=labels[method]
        pq.write_table(pa.table({'sample_id':ids,'umap_x':xy[:,0],'umap_y':xy[:,1],
                                 'pca_cluster':labels[METHODS[0]],'umap_cluster':labels[METHODS[1]],
                                 'old_full_e5_cluster':old_labels}),output/f'display_{encoder}.parquet',compression='zstd')
        catalog=pq.read_table(directory/METHODS[1]/'clusters.parquet').to_pylist()
        for r in catalog:
            mask=labels[METHODS[1]]==r['cluster'];counts=Counter(old_labels[mask].tolist())
            candidates=[(n,c) for c,n in counts.items() if c>=0]
            n,c=max(candidates,default=(0,-1))
            topics.append({'encoder':encoder,**r,'old_family':c,'topic_nomination':names.get(c,'No old assigned-family match'),
                           'old_family_fraction':n/int(mask.sum()),'old_noise_fraction':counts[-1]/int(mask.sum()),
                           'description_basis':'Member overlap with old full E5 fit, not a new quality label.'})
        source_review=pq.read_table(directory/METHODS[1]/'review.parquet').to_pylist()
        for family in [6,9]:
            inside=old_labels==family;counts=Counter(labels[METHODS[1]][inside].tolist())
            candidates=[(n,c) for c,n in counts.items() if c>=0]
            n,c=max(candidates,default=(0,-1))
            size=int((labels[METHODS[1]]==c).sum()) if c>=0 else 0
            family_tracking.append({'encoder':encoder,'old_full_e5_cluster':family,'description':names.get(family),
                                    'sampled_family_documents':int(inside.sum()),'best_cluster':int(c),'overlap':n,
                                    'cluster_size':size,'family_recall':n/int(inside.sum()) if inside.any() else 0.,
                                    'family_precision':n/size if size else 0.,'noise_documents':counts[-1]})
            seen=set()
            for r in source_review:
                if r['cluster']==c and r['sample_id'] not in seen:
                    review.append({'encoder':encoder,'tracked_old_family':family,**r});seen.add(r['sample_id'])
    pq.write_table(pa.Table.from_pylist(topics),output/'cluster_topics.parquet',compression='zstd')
    pq.write_table(pa.Table.from_pylist(family_tracking),output/'family_tracking.parquet',compression='zstd')
    pq.write_table(pa.Table.from_pylist(review),output/'focus_review.parquet',compression='zstd')
    fig,axes=plt.subplots(2,2,figsize=(13,11),layout='constrained')
    for row,encoder in enumerate(['e5','gemma2']):
        xy=views[encoder]
        for ax,method in zip(axes[row],METHODS[:2]):
            labels=assignments[encoder,method];noise=labels<0
            ax.scatter(*xy[noise].T,c='#d8dde0',s=2,alpha=.35,linewidths=0,rasterized=True)
            for label in sorted(set(labels)-{-1}):
                mask=labels==label
                ax.scatter(*xy[mask].T,c=[plt.get_cmap('turbo')((label*.61803398875)%1)],s=4,alpha=.75,linewidths=0,rasterized=True)
                ax.annotate(str(label),np.median(xy[mask],axis=0),fontsize=6,
                            bbox={'facecolor':'white','edgecolor':'none','alpha':.7,'pad':.5})
            title='E5-small (384D)' if encoder=='e5' else 'EmbeddingGemma 2 (768D)'
            ax.set(title=f'{title} · {method.split("_")[0]}\n{len(set(labels)-{-1})} clusters · {(labels>=0).mean():.1%} assigned',
                   xticks=[],yticks=[],xlabel='UMAP 1',ylabel='UMAP 2')
    fig.suptitle(f'Changing the encoder · identical {manifest["documents"]:,} Italian documents',fontweight='bold')
    fig.supxlabel('Each row has its own 2D display; axes and colors are local. Clustering uses PCA67 / UMAP10, never the 2D display.',fontsize=9)
    fig.savefig(output/'encoder_comparison.png',dpi=170);plt.close(fig)
    lines=['# E5 versus EmbeddingGemma 2 on matched Italian documents','',
           f"The paired experiment uses **{manifest['documents']:,} identical documents** sampled from the {manifest['source_documents']:,}-document E5-FFN-retained pool, with seed {manifest['seed']} and equal A/B source counts. Clustering is fitted afresh for each frozen encoder on this sample; the E5 10k result is the baseline, not the earlier 96k cluster count.",'',
           f"EmbeddingGemma 2 runs in bfloat16 on the RTX 3070, saves float32 vectors, and uses the official text-only backbone with full 768D output, revision `{REVISION}` and clustering task prefix. The [official model card](https://huggingface.co/google/embeddinggemma-2) specifies mean pooling, L2 normalization and bfloat16/float32 inference. E5 uses its existing 384D vectors at revision `{REFERENCE_REVISION}`.",'',
           '## Controlled protocol','',
           'Gemma receives exactly the same decoded text chunks as E5: 384 reference-E5 tokens per chunk, no document truncation. Both normalize each attention-masked mean-pooled chunk vector and then take the reference-token-weighted mean, followed by document L2 normalization. The Gemma backend includes its learned 512→768 projection and pools the prompt, following the released pooling configuration. Its tokenization and recommended task prefix necessarily differ. This controls chunk boundaries and weights; it does not test the benefit of Gemma’s longer context window.','',
           'Clustering settings are fixed across encoders: centered PCA67/full SVD/no whitening with HDBSCAN leaf 20/5; UMAP10/cosine/30 neighbors/min_dist=0/seeds 42 and 43 with HDBSCAN leaf 50/10. No classifier labels are used to fit or select a clustering.','',
           '## Clustering results','','| Encoder | Method | Clusters | Assigned | Original-space kNN agreement | PCA67 variance |','|---|---|---:|---:|---:|---:|']
    for r in manifest['results']:
        lines.append(f"| {r['encoder']} | {r['method']} | {r['clusters']} | {r['assigned_fraction']:.1%} | {r['original_knn_agreement_assigned']:.3f} | {r['pca67_variance']:.1%} |")
    lines+=['','## Seed stability','','| Encoder | Both assigned | ARI, both assigned | Weighted best Jaccard | Assigned mass with Jaccard ≥0.7 |','|---|---:|---:|---:|---:|']
    for r in manifest['seed_stability']:
        ari=f"{r['ari_both_assigned']:.3f}" if r['ari_both_assigned'] is not None else 'n/a'
        lines.append(f"| {r['encoder']} | {r['both_assigned_fraction']:.1%} | {ari} | {r['weighted_best_jaccard']:.3f} | {r['assigned_mass_jaccard_ge_0_7']:.1%} |")
    lines+=['','## Change between encoders','',f"Mean overlap between the two approximate original-space 10-neighbor sets is **{manifest['mean_knn_overlap']:.1%}**. This measures geometry change on the same IDs, not quality.",'',
            '| Method | Both assigned | Cross-encoder ARI | Weighted best Jaccard |','|---|---:|---:|---:|']
    for r in manifest['cross_model']:
        ari=f"{r['ari_both_assigned']:.3f}" if r['ari_both_assigned'] is not None else 'n/a'
        lines.append(f"| {r['method']} | {r['both_assigned_fraction']:.1%} | {ari} | {r['weighted_best_jaccard']:.3f} |")
    lines+=['','## Previously inspected residual families','',
            'Original family IDs refer to the full retained E5 run: 6 is mixed loan word salad/bank guidance, and 9 is casino/bookmaker promotion and spun scrapes. These are topic references, not quality ground truth.','',
            '| Encoder | Original family | Sampled documents | Best new cluster | Overlap | New cluster size |','|---|---:|---:|---:|---:|---:|']
    for r in family_tracking:lines.append(f"| {r['encoder']} | {r['old_full_e5_cluster']} | {r['sampled_family_documents']} | {r['best_cluster']} | {r['overlap']} | {r['cluster_size']} |")
    lines+=['','## Interpretation limits','', 'ARI uses only points assigned by both fits. Weighted best Jaccard is directional (E5→Gemma across encoders and seed 42→43 within an encoder), allows many-to-one matches, and is not a class-quality metric.','',
            'Cluster counts, compact plots and own-space neighbor agreement do not establish cleaner class separation. The encoders have different native dimensions, and PCA67 can retain different variance fractions. Cross-encoder disagreement is expected and is not by itself improvement. Compare representative/boundary/random archived examples and seed stability together.','',
            'This is a matched 10k pilot on an E5-conditioned pool. It does not describe all FineWeb2 or the full retained corpus. The E5 classifier cannot be reused on these Gemma vectors. The model card’s broad multilingual claim does not provide Italian-specific training coverage or quality guarantees; this experiment tests Italian text directly. No data was filtered again and no manual labels were changed.','']
    (output/'report.md').write_text('\n'.join(lines))
    shutil.copyfile(Path(__file__),args.run/'inputs/compare_gemma_final.py')
    for name in ['test_compare_gemma.py','test_embed_cluster.py']:
        shutil.copyfile(ROOT/'experiments/seo'/name,args.run/'inputs'/name)
    model_files=ROOT/'artifacts/seo-embeddings/gemma2-model'
    for name in ['README.md','config.json','modules.json','config_sentence_transformers.json','sentence_bert_config.json']:
        shutil.copyfile(model_files/name,args.run/'inputs'/('gemma2_'+name))
    manifest.update(status='completed',finished_at=now(),report_directory=str(output))
    manifest['packages'].update({name:version(name) for name in ['scikit-learn','umap-learn','pynndescent']})
    manifest['outputs']={str(p.relative_to(args.run)):file_hash(p) for p in args.run.rglob('*') if p.is_file() and p.name!='manifest.json'}
    save(args.run/'manifest.json',manifest)
    print(output/'report.md',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--size',type=int,default=10000);p.add_argument('--seed',type=int,default=42)
    for action in ['benchmark','embed']:
        p=sub.add_parser(action);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    sub.add_parser('cluster')
    sub.add_parser('report')
    for p in sub.choices.values():p.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='prepare':prepare(args)
    elif args.action=='cluster':cluster(args)
    elif args.action=='report':report(args)
    else:embed(args,benchmark=args.action=='benchmark')


if __name__=='__main__':main()
