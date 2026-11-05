"""Refit the frozen PCA67/UMAP10 clustering recipe on saved embeddings."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import shutil
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from compare_gemma import now, save, METHODS
from embed_cluster import file_hash
from refine_clusters import summarize, stability


def save_pickle(path, value):
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as stream: pickle.dump(value,stream,protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--embeddings', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int, help='Small smoke run only')
    p.add_argument('--plot', action='store_true')
    a = p.parse_args()
    for env, name in [('NUMBA_CACHE_DIR','numba'),('MPLCONFIGDIR','matplotlib')]:
        os.environ.setdefault(env, str(Path('artifacts/.cache')/name))
    os.environ.setdefault('NUMBA_NUM_THREADS', '4')
    from sklearn.cluster import HDBSCAN
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits
    from pynndescent import NNDescent
    from umap import UMAP
    source_manifest = json.loads(a.embeddings.with_name('manifest.json').read_text())
    source_hash = file_hash(a.embeddings)
    if source_manifest['outputs'][a.embeddings.name] != source_hash: raise ValueError('Embedding checksum changed')
    table = pq.read_table(a.embeddings)
    if a.limit: table = table.slice(0, a.limit)
    ids = table['sample_id'].to_pylist()
    if len(set(ids)) != len(ids): raise ValueError('Duplicate sample IDs')
    x = table['embedding'].combine_chunks().values.to_numpy().reshape(len(table), -1).copy()
    if not np.isfinite(x).all() or len(x) <= 67: raise ValueError('Invalid or insufficient vectors')
    a.output.mkdir(parents=True, exist_ok=True)
    params = {'source':str(a.embeddings.resolve()),'source_sha256':source_hash,'limit':a.limit,
              'pca':{'components':67,'solver':'full','whiten':False},
              'umap':{'components':10,'neighbors':30,'metric':'cosine','min_dist':0,'seeds':[42,43]},
              'hdbscan':{'selection':'leaf','pca':[20,5],'umap':[50,10]},'threads':4}
    path = a.output/'manifest.json'
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest['parameters'] != params: raise ValueError('Resume parameters differ')
    else:
        inputs = a.output/'inputs'; inputs.mkdir()
        for src in [Path(__file__),Path(__file__).with_name('refine_clusters.py'),Path('pyproject.toml'),Path('uv.lock')]:
            shutil.copyfile(src,inputs/src.name)
        shutil.copyfile(a.embeddings.with_name('manifest.json'),inputs/'embedding_manifest.json')
        manifest = {'status':'prepared','started_at':now(),'parameters':params,'model':source_manifest['model'],
                    'documents':len(table),'dimension':x.shape[1],
                    'notes':['All retained rows fitted jointly; source subsets retained as metadata.',
                             'Clustering uses PCA67 or UMAP10, never unreduced embedding vectors.',
                             'Separate 2D UMAP is display only; cluster IDs and colors are local.',
                             'No class labels are used in fitting; quality is not inferred from cluster count or geometry.']}
        save(path,manifest)
    try:
        manifest['status']='running'; save(path,manifest)
        pca_path=a.output/'pca.pkl'
        if pca_path.exists():
            with pca_path.open('rb') as stream: pca=pickle.load(stream)
        else:
            print(f'Fitting PCA67 on {len(x):,} rows, {x.shape[1]} dimensions',flush=True)
            with threadpool_limits(limits=4): pca=PCA(n_components=67,svd_solver='full',whiten=False).fit(x.astype(np.float64))
            save_pickle(pca_path,pca)
        with threadpool_limits(limits=4): projected=pca.transform(x)
        neighbor_path=a.output/'neighbors.parquet'
        if neighbor_path.exists():
            t=pq.read_table(neighbor_path)
            if t['sample_id'].to_pylist()!=ids: raise ValueError('Cached neighbor IDs differ')
            neighbors=t['neighbors'].combine_chunks().values.to_numpy().reshape(len(x),10)
        else:
            print('Finding original-space neighbors for diagnostics',flush=True)
            index=NNDescent(x,n_neighbors=15,metric='cosine',random_state=42,n_jobs=4)
            neighbors=np.array([[j for j in row if j!=i][:10] for i,row in enumerate(index.neighbor_graph[0])],dtype=np.int64)
            pq.write_table(pa.table({'sample_id':ids,'neighbors':pa.FixedSizeListArray.from_arrays(pa.array(neighbors.ravel()),10)}),neighbor_path,compression='zstd')
        results=[]; labels_by_method={}
        def fit(name,vectors,size,min_samples):
            directory=a.output/name; directory.mkdir(exist_ok=True)
            metrics_path=directory/'metrics.json'
            if metrics_path.exists():
                result=json.loads(metrics_path.read_text())
                t=pq.read_table(directory/'assignments.parquet')
                if t['sample_id'].to_pylist()!=ids: raise ValueError('Cached clustering IDs differ')
                labels=t['cluster'].to_numpy()
            else:
                print(f'Clustering {name}',flush=True); start=time.monotonic()
                with threadpool_limits(limits=4):
                    fitted=HDBSCAN(min_cluster_size=size,min_samples=min_samples,cluster_selection_method='leaf',metric='euclidean',n_jobs=4,copy=True).fit(vectors)
                labels=fitted.labels_
                metrics,catalog,review=summarize(table,x,labels,fitted.probabilities_,neighbors,42)
                result={'method':name,'documents':len(x),'retained_pca_variance':float(pca.explained_variance_ratio_.sum()),
                        'seconds':time.monotonic()-start,**metrics}
                pq.write_table(pa.table({'sample_id':ids,'cluster':labels,'probability':fitted.probabilities_}),directory/'assignments.parquet',compression='zstd')
                pq.write_table(pa.Table.from_pylist(catalog),directory/'clusters.parquet',compression='zstd')
                pq.write_table(pa.Table.from_pylist(review),directory/'review.parquet',compression='zstd')
                save(metrics_path,result)
            labels_by_method[name]=labels; results.append(result)
            manifest['results']=results; save(path,manifest)
            print(json.dumps(result),flush=True)
        fit(METHODS[0],projected,20,5)
        for seed,name in zip([42,43],METHODS[1:]):
            model_path=a.output/f'umap_seed{seed}.pkl'
            if model_path.exists():
                with model_path.open('rb') as stream: reducer=pickle.load(stream)
            else:
                print(f'Fitting UMAP10 seed {seed}',flush=True)
                reducer=UMAP(n_components=10,n_neighbors=30,min_dist=0,metric='cosine',random_state=seed,n_jobs=1).fit(x)
                save_pickle(model_path,reducer)
            fit(name,reducer.embedding_,50,10)
        metric,matches=stability(labels_by_method[METHODS[1]],labels_by_method[METHODS[2]])
        pq.write_table(pa.Table.from_pylist(matches),a.output/'seed_matches.parquet',compression='zstd')
        manifest['stability']=metric
        pq.write_table(pa.Table.from_pylist(results),a.output/'comparison.parquet',compression='zstd')
        if a.plot:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            with (a.output/'umap_seed42.pkl').open('rb') as stream: previous=pickle.load(stream)
            graph={}
            if hasattr(previous,'_knn_indices'):
                graph={'precomputed_knn':(previous._knn_indices,previous._knn_dists,getattr(previous,'_knn_search_index',None))}
            print('Fitting retained-only 2D display',flush=True)
            display=UMAP(n_components=2,n_neighbors=30,min_dist=.1,metric='cosine',random_state=42,n_jobs=1,**graph).fit(x)
            xy=display.embedding_
            save_pickle(a.output/'display.pkl',display)
            pq.write_table(pa.table({'sample_id':ids,'umap_x':xy[:,0],'umap_y':xy[:,1],
                                     'pca_cluster':labels_by_method[METHODS[0]],'umap_cluster':labels_by_method[METHODS[1]]}),a.output/'display_points.parquet',compression='zstd')
            fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
            for ax,name in zip(axes,METHODS[:2]):
                labels=labels_by_method[name]; noise=labels<0
                ax.scatter(*xy[noise].T,c='#d4d8dd',s=1,alpha=.3,linewidths=0,rasterized=True)
                for label in sorted(set(labels)-{-1}):
                    mask=labels==label
                    ax.scatter(*xy[mask].T,c=[plt.get_cmap('turbo')((label*.61803398875)%1)],s=2,alpha=.7,linewidths=0,rasterized=True)
                    center=np.median(xy[mask],axis=0)
                    ax.text(*center,str(label),fontsize=5,ha='center',va='center',bbox={'facecolor':'white','alpha':.6,'edgecolor':'none','pad':.3})
                ax.set(title=f'{name}\n{len(set(labels)-{-1})} clusters / {(labels>=0).mean():.1%} assigned',xticks=[],yticks=[])
            fig.suptitle(f'{len(table):,} retained documents · {manifest["model"]["id"]}',fontweight='bold')
            fig.supxlabel('Independent retained-only 2D display; clustering uses PCA67 / UMAP10. IDs and colors are local, not quality labels.',fontsize=9)
            fig.savefig(a.output/'clustering.png',dpi=180); plt.close(fig)
        manifest.update(status='completed',finished_at=now(),packages={name:version(name) for name in ['numpy','pyarrow','scikit-learn','umap-learn','pynndescent']})
        manifest['outputs']={str(p.relative_to(a.output)):file_hash(p) for p in a.output.rglob('*') if p.is_file() and p!=path}
        save(path,manifest)
    except BaseException as e:
        manifest.update(status='interrupted',error=f'{type(e).__name__}: {e}'); save(path,manifest); raise


if __name__=='__main__': main()
