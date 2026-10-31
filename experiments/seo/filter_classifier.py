"""Apply the frozen FFN by maximum logit and compare retained-set clustering."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import shutil

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from embed_cluster import file_hash
from refine_clusters import match_clusters, stability
from train_classifier import CLASSES, DEFAULT_EMBEDDINGS, load_model

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT/'artifacts/seo-classifier/ffn-v2/model.pt'
DEFAULT_ORIGINAL = ROOT/'artifacts/seo-embeddings/joint-100k'
DEFAULT_CATALOG = ROOT/'artifacts/seo-embeddings/joint-100k-labels/cluster_labels.parquet'
METHODS = ('pca67_leaf20_5', 'umap10_seed42_leaf50_10', 'umap10_seed43_leaf50_10')


def save_json(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def retention_mask(logits):
    logits = np.asarray(logits)
    if logits.ndim!=2 or logits.shape[1]!=len(CLASSES) or not np.isfinite(logits).all():
        raise ValueError('Expected finite logits with three ordered classes')
    assigned = logits.argmax(axis=1)
    return assigned, assigned==CLASSES.index('good_text')


def align_assignments(ids, path):
    rows=pq.read_table(path,columns=['sample_id','cluster']).to_pylist()
    lookup={r['sample_id']:r['cluster'] for r in rows}
    if len(lookup)!=len(rows):raise ValueError('Duplicate assignment IDs')
    if not set(ids)<=lookup.keys():raise ValueError('Missing clustering IDs')
    return np.array([lookup[key] for key in ids])


def apply_filter(args):
    args.output.mkdir(parents=True,exist_ok=False)
    inputs=args.output/'inputs';inputs.mkdir()
    embedding_manifest=json.loads(args.embeddings.with_name('manifest.json').read_text())
    training_manifest=json.loads(args.checkpoint.with_name('manifest.json').read_text())
    if training_manifest['status']!='completed':raise ValueError('Incomplete classifier run')
    if file_hash(args.checkpoint)!=training_manifest['outputs'][args.checkpoint.name]:raise ValueError('Checkpoint changed')
    if file_hash(args.embeddings)!=embedding_manifest['outputs'][args.embeddings.name]:raise ValueError('Embeddings changed')
    for source,name in [(Path(__file__),'filter_classifier.py'),(Path(__file__).with_name('train_classifier.py'),'train_classifier.py'),
                        (args.checkpoint.with_name('manifest.json'),'classifier_manifest.json'),
                        (args.embeddings.with_name('manifest.json'),'embedding_manifest.json'),
                        (args.checkpoint,'model.pt'),(ROOT/'uv.lock','uv.lock'),(ROOT/'pyproject.toml','pyproject.toml')]:
        shutil.copyfile(source,inputs/name)
    if args.limit:
        reader=pq.ParquetFile(args.embeddings)
        table=pa.Table.from_batches([next(reader.iter_batches(batch_size=args.limit))])
    else:table=pq.read_table(args.embeddings)
    if len(set(table['original_id'].to_pylist()))!=len(table) or len(set(table['sample_id'].to_pylist()))!=len(table):
        raise ValueError('Duplicate document/sample IDs')
    values=table['embedding'].combine_chunks()
    x=values.values.to_numpy().reshape(len(table),values.type.list_size).copy()
    model,saved=load_model(args.checkpoint,args.device,embedding_manifest['model'])
    if x.shape[1]!=saved['input_dim'] or not np.isfinite(x).all():raise ValueError('Invalid embedding vectors')
    with torch.inference_mode():
        logits=np.concatenate([model(batch).cpu().numpy() for batch in torch.as_tensor(x,device=args.device).split(4096)])
    assigned,keep=retention_mask(logits)
    shifted=logits-logits.max(1,keepdims=True);p=np.exp(shifted);p/=p.sum(1,keepdims=True)
    decisions=table.select(['sample_id','original_id','subset']).rename_columns(['sample_id','doc_id','subset'])
    decisions=decisions.append_column('prediction',pa.array([CLASSES[i] for i in assigned])).append_column('retained',pa.array(keep))
    for i,name in enumerate(CLASSES):
        decisions=decisions.append_column('logit_'+name,pa.array(logits[:,i])).append_column('p_'+name,pa.array(p[:,i]))
    pq.write_table(decisions,args.output/'decisions.parquet',compression='zstd')
    stats={}
    for name,mask in [('retained',keep),('rejected',~keep)]:
        subset=table.filter(pa.array(mask));directory=args.output/name;directory.mkdir()
        pq.write_table(subset,directory/'embeddings.parquet',compression='zstd')
        stats[name]={'documents':len(subset),'characters':int(pc.sum(pc.utf8_length(subset['text'])).as_py() or 0),
                     'subsets':dict(Counter(subset['subset'].to_pylist()))}
        save_json(directory/'manifest.json',{'status':'completed','model':embedding_manifest['model'],
                  'source_sha256':file_hash(args.embeddings),'classifier_sha256':file_hash(args.checkpoint),
                  'filter':'argmax raw logits; retained iff good_text; class order word_salad, legible_bad, good_text',
                  'result':stats[name], 'outputs':{'embeddings.parquet':file_hash(directory/'embeddings.parquet')},
                  'provenance':training_manifest.get('provenance')})
    manifest={'status':'completed','created_at':datetime.now(timezone.utc).isoformat(),
              'parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              'model':embedding_manifest['model'],'class_order':list(CLASSES),'classifier_seed':saved['seed'],
              'classifier_epoch':saved['epoch'],'rule':'argmax raw logits; retain good_text only; no confidence threshold or annotation overrides',
              'documents':len(table),'characters':int(pc.sum(pc.utf8_length(table['text'])).as_py()),
              'predictions':dict(Counter(CLASSES[i] for i in assigned)),'partitions':stats,
              'input_checksums':{str(p):file_hash(p) for p in [args.embeddings,args.checkpoint,args.checkpoint.with_name('manifest.json')]},
              'provenance':training_manifest.get('provenance'),
              'notes':['Predictions are model decisions, not replacement annotations.',
                       'Raw source rows, text and embeddings are preserved unchanged in the two disjoint partitions.',
                       'This is a model-conditioned subset, not independent evidence of corpus purity.']}
    manifest['outputs']={str(p.relative_to(args.output)):file_hash(p) for p in args.output.rglob('*') if p.is_file()}
    save_json(args.output/'manifest.json',manifest)
    print(json.dumps({'predictions':manifest['predictions'],'partitions':stats}),flush=True)


def compare(args):
    args.output.mkdir(parents=True,exist_ok=False)
    filtering=json.loads((args.filtered/'manifest.json').read_text())
    old_manifest=json.loads((args.original/'manifest.json').read_text())
    new_manifest=json.loads((args.clustering/'manifest.json').read_text())
    if new_manifest['status']!='completed':raise ValueError('Filtered clustering is not completed')
    selected=pq.read_table(args.filtered/'retained/embeddings.parquet',columns=['sample_id','subset','embedding'])
    ids=selected['sample_id'].to_pylist();decisions=pq.read_table(args.filtered/'decisions.parquet').to_pylist()
    all_ids=[r['sample_id'] for r in decisions];kept=np.array([r['retained'] for r in decisions])
    if [r['sample_id'] for r in decisions if r['retained']]!=ids:raise ValueError('Filtered row order differs')
    descriptions={r['cluster']:r for r in pq.read_table(args.catalog).to_pylist()}
    metrics=[];matches=[];catalog=[];removal=[];memberships={}
    for method in METHODS:
        original_path=args.original/'joint'/method/'assignments.parquet'
        old_all=align_assignments(all_ids,original_path);old=old_all[kept]
        new=align_assignments(ids,args.clustering/'joint'/method/'assignments.parquet')
        memberships[method]=new
        metric,m=stability(old,new);metrics.append({'method':method,'original_clusters_on_retained':len(set(old)-{-1}),
                                                  'original_assigned_fraction_on_retained':float((old>=0).mean()),**metric})
        matches.extend({'method':method,**r} for r in m)
        if method==METHODS[1]:
            for label in sorted(set(old_all)):
                inside=old_all==label;counts=Counter(r['prediction'] for r,b in zip(decisions,inside) if b)
                removal.append({'original_cluster':int(label),'description':descriptions.get(label,{}).get('label','Unassigned'),
                                'original_documents':int(inside.sum()),'retained_documents':int((inside&kept).sum()),
                                'removed_fraction':float((inside&~kept).sum()/inside.sum()),
                                'word_salad':counts['word_salad'],'legible_bad':counts['legible_bad'],'good_text':counts['good_text']})
            match_lookup={r['cluster']:r for r in match_clusters(new,old)}
            summaries=pq.read_table(args.clustering/'joint'/method/'clusters.parquet').to_pylist()
            for row in summaries:
                label=row['cluster'];inside=new==label;overlap=Counter(old[inside].tolist());top,n=overlap.most_common(1)[0]
                desc=descriptions.get(top,{}).get('label','Previously unassigned documents')
                match=match_lookup[label]
                catalog.append(row|{'description_from_largest_overlap':desc,'largest_overlap_original_cluster':int(top),
                                    'largest_overlap_fraction':n/int(inside.sum()),'original_noise_fraction':overlap[-1]/int(inside.sum()),
                                    'best_jaccard_original_cluster':match['matched_cluster'],'best_jaccard':match['jaccard'],
                                    'note':'Description transferred by member overlap; not a new manual quality label.'})
    for name,rows in [('partition_changes',metrics),('cluster_matches',matches),('removal_by_original_cluster',removal),('cluster_catalog',catalog)]:
        pq.write_table(pa.Table.from_pylist(rows),args.output/f'{name}.parquet',compression='zstd')
    if args.plot:
        os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'artifacts/.cache/numba'))
        os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'artifacts/.cache/matplotlib'))
        os.environ.setdefault('NUMBA_NUM_THREADS','4')
        from umap import UMAP
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        x=selected['embedding'].combine_chunks().values.to_numpy().reshape(len(selected),-1).copy()
        with (args.clustering/'joint/umap_seed42.pkl').open('rb') as f:previous=pickle.load(f)
        graph={}
        # Small smoke fits use exact distances and do not store an approximate graph.
        if hasattr(previous,'_knn_indices') and hasattr(previous,'_knn_dists'):
            if previous._knn_indices.shape[0]!=len(x):raise ValueError('Display neighbor graph row mismatch')
            graph={'precomputed_knn':(previous._knn_indices,previous._knn_dists,getattr(previous,'_knn_search_index',None))}
        print('Fitting retained-only 2D display...',flush=True)
        display=UMAP(n_components=2,n_neighbors=30,min_dist=.1,metric='cosine',random_state=42,n_jobs=1,**graph).fit(x)
        xy=display.embedding_
        with (args.output/'umap_display.pkl').open('wb') as f:pickle.dump(display,f,protocol=pickle.HIGHEST_PROTOCOL)
        pq.write_table(pa.table({'sample_id':selected['sample_id'],'umap_x':xy[:,0],'umap_y':xy[:,1],
                                 'pca_cluster':memberships[METHODS[0]],'umap_cluster':memberships[METHODS[1]]}),args.output/'display_points.parquet',compression='zstd')
        fig,axes=plt.subplots(1,2,figsize=(13,6),layout='constrained')
        for ax,method in zip(axes,METHODS[:2]):
            labels=memberships[method];noise=labels<0
            ax.scatter(*xy[noise].T,c='#d9dde0',s=1,alpha=.3,linewidths=0,rasterized=True)
            for label in sorted(set(labels)-{-1}):
                ax.scatter(*xy[labels==label].T,c=[plt.get_cmap('turbo')((label*.61803398875)%1)],s=2,alpha=.7,linewidths=0,rasterized=True)
            ax.set(title=f'{method}\n{len(set(labels)-{-1})} clusters · {(labels>=0).mean():.1%} assigned',xticks=[],yticks=[],xlabel='UMAP 1',ylabel='UMAP 2')
        fig.suptitle(f'Clustering after FFN argmax filtering · {len(ids):,} retained documents',fontweight='bold')
        fig.supxlabel('Fresh retained-only 2D UMAP is display only; clustering uses PCA67 / UMAP10. Colors are local groups, not quality.',fontsize=9)
        fig.savefig(args.output/'retained_clustering.png',dpi=170);plt.close(fig)
        old_display=pq.read_table(args.original.parent/'joint-100k-inspection/display_points.parquet')
        lookup={r['sample_id']:(r['umap_x'],r['umap_y']) for r in old_display.to_pylist()}
        old_xy=np.array([lookup[key] for key in all_ids]);pred=np.array([r['prediction'] for r in decisions])
        fig,ax=plt.subplots(figsize=(9,7),layout='constrained')
        for name,color in [('good_text','#cbd4cf'),('word_salad','#b54b40'),('legible_bad','#bf8d28')]:
            mask=pred==name;ax.scatter(*old_xy[mask].T,c=color,s=1 if name=='good_text' else 5,alpha=.3 if name=='good_text' else .8,linewidths=0,label=f'{name} ({mask.sum():,})',rasterized=True)
        ax.set(title='Filter decisions on the original 100k layout',xticks=[],yticks=[],xlabel='Original UMAP 1',ylabel='Original UMAP 2');ax.legend(markerscale=3)
        fig.savefig(args.output/'filter_impact.png',dpi=170);plt.close(fig)
    old_results={r['method']:r for r in old_manifest['results']};new_results={r['method']:r for r in new_manifest['results']}
    lines=['# Reclustering after the embedding FFN filter','',
           f"Retained **{filtering['partitions']['retained']['documents']:,} / {filtering['documents']:,}** documents by assigning the class with maximum raw logit and keeping only good text. Removed {filtering['predictions']['word_salad']:,} word-salad and {filtering['predictions']['legible_bad']:,} legible-bad predictions. No confidence threshold or annotation overrides were applied. Source text and vectors are unchanged.",'',
           'Refitted PCA67 and UMAP10 on the retained subset. PCA uses full SVD without whitening and HDBSCAN leaf 20/5. UMAP uses cosine, 30 neighbors, min_dist=0, seeds 42/43 and HDBSCAN leaf 50/10. Clustering uses reduced representations, not the raw 384D vectors. The separate 2D layout is for display.','',
           '| Method | Before clusters | After clusters | Before assigned | After assigned | Before kNN agreement | After kNN agreement |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for method in METHODS:
        a=old_results[method];b=new_results[method]
        lines.append(f"| {method} | {a['clusters']} | {b['clusters']} | {a['assigned_fraction']:.1%} | {b['assigned_fraction']:.1%} | {a['original_knn_agreement_assigned']:.3f} | {b['original_knn_agreement_assigned']:.3f} |")
    lines += ['', f"Before-filtering counts/rates above use the full 100k pool. Restricted to the same retained IDs, the original UMAP seed-42 fit has {metrics[1]['original_clusters_on_retained']} nonempty clusters and {metrics[1]['original_assigned_fraction_on_retained']:.1%} assigned. PCA67 retains {old_results[METHODS[0]]['retained_pca_variance']:.1%} variance before filtering and {new_results[METHODS[0]]['retained_pca_variance']:.1%} after refitting; the dimension is deliberately fixed."]
    lines+=['','## Partition agreement on retained IDs','','| Method | ARI, both assigned | Weighted best Jaccard | Original assigned mass with Jaccard ≥0.7 |','|---|---:|---:|---:|']
    for r in metrics:
        ari=f"{r['ari_both_assigned']:.3f}" if r['ari_both_assigned'] is not None else 'n/a'
        lines.append(f"| {r['method']} | {ari} | {r['weighted_best_jaccard']:.3f} | {r['assigned_mass_jaccard_ge_0_7']:.1%} |")
    lines+=['','The original assignments are restricted to the same retained IDs for this comparison. Cluster IDs are local and can change after refitting. Both-assigned ARI excludes noise; best matches can be many-to-one. Neither is a quality measure.','',
            f"Filtered-set UMAP seed stability: {json.dumps(new_manifest['stability'])}",'',
            '## Original families most affected','','| Original cluster | Previously reviewed description | Documents | Removed |','|---:|---|---:|---:|']
    for r in sorted((r for r in removal if r['original_cluster']>=0),key=lambda r:(-r['removed_fraction'],-r['original_documents']))[:20]:
        lines.append(f"| {r['original_cluster']} | {r['description']} | {r['original_documents']} | {r['removed_fraction']:.1%} |")
    lines+=['','## Residual families to inspect','','| Original cluster | Description | Originally | Retained | Best new UMAP cluster | Jaccard on retained IDs |','|---:|---|---:|---:|---:|---:|']
    residual_matches={r['cluster']:r for r in matches if r['method']==METHODS[1]}
    for r in removal:
        if r['original_cluster'] in [4,9,82,101,102,105,120,142]:
            match=residual_matches.get(r['original_cluster'],{})
            lines.append(f"| {r['original_cluster']} | {r['description']} | {r['original_documents']} | {r['retained_documents']} | {match.get('matched_cluster',-1)} | {match.get('jaccard',0):.3f} |")
    if (args.filtered/'residual_examples.parquet').exists():
        lines += ['', 'Eight targeted retained examples from the original review sets were inspected through full short texts or beginning/middle/end excerpts. They include legitimate bank copy alongside nonsensical loan SEO in the same old family. The loan-word-salad page from radioaltosuono.it received a good-text probability of 0.992; stitched/multilingual bookmaker pages received 0.772 and 0.909. These are concrete residual errors under this classifier, not estimates of how common errors are. Full archived evidence is in the filter run’s residual_examples.parquet. No annotations were changed.']
    lines+=['','## Interpretation limits','',
            'The retained subset is conditioned on this classifier, and some of these documents supplied training labels. Removing its predicted bad classes does not establish the purity of what remains. The classifier previously performed better on the familiar starter families than broader domain-assigned spam. Topic descriptions in the new catalog are transferred by document overlap; they are not new quality annotations. Original manual labels are preserved.','',
            'A changed cluster count or a cleaner-looking 2D plot is not evidence of better semantic separation. Use the original-space neighbor agreement, exact-ID membership changes, seed stability and archived review examples together.','']
    (args.output/'report.md').write_text('\n'.join(lines))
    shutil.copyfile(Path(__file__),args.output/'filter_classifier.py')
    manifest={'status':'completed','created_at':datetime.now(timezone.utc).isoformat(),
              'parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              'filtering':filtering['partitions'],'partition_agreement':metrics,
              'input_checksums':{str(p):file_hash(p) for p in [args.filtered/'manifest.json',args.original/'manifest.json',args.clustering/'manifest.json',args.catalog]},
              'outputs':{str(p.relative_to(args.output)):file_hash(p) for p in args.output.rglob('*') if p.is_file()}}
    save_json(args.output/'manifest.json',manifest)
    print(args.output/'report.md',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('filter');p.add_argument('--embeddings',type=Path,default=DEFAULT_EMBEDDINGS)
    p.add_argument('--checkpoint',type=Path,default=DEFAULT_MODEL);p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--limit',type=int,help='First rows for inference smoke only')
    p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('compare');p.add_argument('--filtered',type=Path,required=True);p.add_argument('--clustering',type=Path,required=True)
    p.add_argument('--original',type=Path,default=DEFAULT_ORIGINAL);p.add_argument('--catalog',type=Path,default=DEFAULT_CATALOG)
    p.add_argument('--plot',action='store_true');p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Output directory must be new')
    if args.action=='filter':
        if args.limit is not None and args.limit<1:parser.error('Limit must be positive')
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        apply_filter(args)
    else:compare(args)


if __name__=='__main__':main()
