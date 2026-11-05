"""Embed a complete frozen working pool with Gemma, reusing verified pilot rows."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from compare_gemma import load_encoder, now, save, MODEL, REVISION, PREFIX, REFERENCE, REFERENCE_REVISION
from embed_cluster import embed_checkpointed, file_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('artifacts/seo-embeddings/replication-embeddings-v2/embeddings.parquet'))
    p.add_argument('--reuse', type=Path, default=Path('artifacts/seo-embeddings/gemma2-10k/gemma2/embeddings.parquet'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--limit', type=int, help='Small smoke run only')
    a = p.parse_args()
    source_manifest = json.loads(a.source.with_name('manifest.json').read_text())
    reuse_manifest = json.loads(a.reuse.with_name('manifest.json').read_text())
    for path, meta in [(a.source, source_manifest), (a.reuse, reuse_manifest)]:
        if file_hash(path) != meta['outputs'][path.name]: raise ValueError('Input checksum changed')
    if source_manifest['model']['id'] != REFERENCE or source_manifest['model']['revision'] != REFERENCE_REVISION:
        raise ValueError('Unexpected reference tokenizer/embedding source')
    if reuse_manifest['model']['id'] != MODEL or reuse_manifest['model']['revision'] != REVISION or reuse_manifest['model']['prefix'] != PREFIX:
        raise ValueError('Incompatible reused encoder')
    source = pq.read_table(a.source)
    if a.limit: source = source.slice(0, a.limit)
    reuse = pq.read_table(a.reuse)
    ids = source['sample_id'].to_pylist()
    if len(set(ids)) != len(ids): raise ValueError('Duplicate source IDs')
    positions = {key: i for i, key in enumerate(ids)}
    reuse_positions = [i for i, key in enumerate(reuse['sample_id'].to_pylist()) if key in positions]
    reuse = reuse.take(pa.array(reuse_positions, type=pa.int64()))
    cached = {key: i for i, key in enumerate(reuse['sample_id'].to_pylist())}
    if len(cached) != len(reuse): raise ValueError('Duplicate reused IDs')
    for col in ('original_id', 'text', 'embedding_text', 'chunks', 'tokens'):
        left = source[col].take(pa.array([positions[key] for key in cached], type=pa.int64())).to_pylist()
        if left != reuse[col].to_pylist(): raise ValueError(f'Reused source text/stats mismatch: {col}')
    missing_indices = np.array([i for i, key in enumerate(ids) if key not in cached], dtype=np.int64)
    missing = source.take(missing_indices).drop(['embedding', 'chunks', 'tokens'])
    a.output.mkdir(parents=True, exist_ok=True)
    inputs = a.output / 'inputs'; inputs.mkdir(exist_ok=True)
    samples_path = a.output / 'missing_samples.parquet'
    params = {'source': str(a.source.resolve()), 'source_sha256': file_hash(a.source),
              'reuse': str(a.reuse.resolve()), 'reuse_sha256': file_hash(a.reuse),
              'limit': a.limit, 'batch_size': a.batch_size, 'device': a.device}
    manifest_path = a.output / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        previous = manifest['parameters']
        if previous != params:
            if ({k:v for k,v in previous.items() if k!='batch_size'} !=
                    {k:v for k,v in params.items() if k!='batch_size'}):
                raise ValueError('Resume parameters differ beyond batch size')
            if manifest['status']=='completed': raise ValueError('Completed output cannot change parameters')
            old_directory = a.output / manifest.get('checkpoint_directory','checkpoints')
            new_directory = a.output / f'checkpoints-batch{a.batch_size}'
            if new_directory.exists(): raise ValueError('Requested batch-size checkpoint directory already exists')
            old_metadata = json.loads((old_directory/'manifest.json').read_text())
            new_directory.mkdir()
            for name, expected in old_metadata['parts'].items():
                source_part = old_directory / name
                if file_hash(source_part)!=expected: raise ValueError('Reused checkpoint checksum changed')
                (new_directory/name).hardlink_to(source_part)
            checkpoint_parameters = old_metadata['parameters'] | {'batch_size':a.batch_size}
            save(new_directory/'manifest.json',{
                'parameters':checkpoint_parameters,'parts':old_metadata['parts'],
                'reused_checkpoint_source':{'path':str(old_directory),'manifest_sha256':file_hash(old_directory/'manifest.json'),
                                          'original_parameters':old_metadata['parameters']}})
            manifest.setdefault('execution_history',[]).append({
                'parameters':previous,'checkpoint_directory':str(old_directory),
                'completed_blocks':len(old_metadata['parts']),'previous_error':manifest.get('error'),
                'resumed_at':now()})
            manifest['parameters']=params
            manifest['checkpoint_directory']=new_directory.name
            manifest.pop('error',None)
            shutil.copyfile(__file__,inputs/f'embed_gemma_resume_batch{a.batch_size}.py')
            save(manifest_path,manifest)
        if manifest['status'] == 'completed': print('Already completed'); return
        if not pq.read_table(samples_path).equals(missing): raise ValueError('Resume sample rows differ')
    else:
        pq.write_table(missing, samples_path, compression='zstd')
        for path in [Path(__file__), Path(__file__).with_name('compare_gemma.py'), Path(__file__).with_name('embed_cluster.py'), Path('pyproject.toml'), Path('uv.lock')]:
            shutil.copyfile(path, inputs / path.name)
        shutil.copyfile(a.source.with_name('manifest.json'), inputs / 'source_manifest.json')
        shutil.copyfile(a.reuse.with_name('manifest.json'), inputs / 'reuse_manifest.json')
        manifest = {'status': 'prepared', 'started_at': now(), 'parameters': params,
                    'documents': len(source), 'reused_documents': len(reuse), 'new_documents': len(missing),
                    'subsets': dict(Counter(source['subset'].to_pylist())),
                    'model': reuse_manifest['model'],
                    'provenance': {'source_manifest': source_manifest, 'embedding_license': 'Apache-2.0'},
                    'protocol': 'Pinned Gemma clustering prefix and mean pooling; identical decoded 384-token E5 chunks and reference-token document weights as pilot; all text included.',
                    'missing_samples_sha256': file_hash(samples_path)}
        save(manifest_path, manifest)
    try:
        model, tokenizer, reference, dtype = load_encoder(a.device)
        manifest.update(status='embedding', dtype=dtype); save(manifest_path, manifest)
        checkpoint_params = params | {'sample_sha256': file_hash(samples_path), 'model': MODEL, 'revision': REVISION,
                                     'prefix': PREFIX, 'dtype': dtype, 'chunk_tokens': 384,
                                     'chunk_tokenizer': REFERENCE, 'chunk_tokenizer_revision': REFERENCE_REVISION,
                                     'pooling': manifest['model']['pooling']}
        print(f'Embedding {len(missing):,} new rows; reusing {len(reuse):,}; batch={a.batch_size}', flush=True)
        start = time.monotonic()
        vectors, chunks, tokens = embed_checkpointed(missing, model, tokenizer, a.output / manifest.get('checkpoint_directory','checkpoints'), checkpoint_params,
                                                     device=a.device, batch_size=a.batch_size, chunk_tokens=384,
                                                     prefix=PREFIX, chunk_tokenizer=reference)
        np.testing.assert_array_equal(chunks, source['chunks'].take(pa.array(missing_indices)).to_numpy())
        np.testing.assert_array_equal(tokens, source['tokens'].take(pa.array(missing_indices)).to_numpy())
        all_vectors = np.empty((len(source), 768), dtype=np.float32)
        all_vectors[missing_indices] = vectors
        cached_vectors = reuse['embedding'].combine_chunks().values.to_numpy().reshape(len(reuse), 768)
        for key, i in cached.items(): all_vectors[positions[key]] = cached_vectors[i]
        if not np.isfinite(all_vectors).all(): raise ValueError('Non-finite embeddings')
        np.testing.assert_allclose(np.linalg.norm(all_vectors, axis=1), 1, atol=2e-6)
        result = source.drop(['embedding']).append_column('embedding', pa.FixedSizeListArray.from_arrays(pa.array(all_vectors.ravel()), 768))
        pq.write_table(result, a.output / 'embeddings.parquet', compression='zstd')
        manifest.update(status='completed', finished_at=now(), new_embedding_seconds=time.monotonic()-start,
                        packages={name: version(name) for name in ('torch', 'transformers', 'numpy', 'pyarrow')})
        manifest['outputs'] = {str(path.relative_to(a.output)): file_hash(path) for path in a.output.rglob('*') if path.is_file() and path != manifest_path}
        save(manifest_path, manifest)
        print(json.dumps({k: manifest[k] for k in ('status','documents','reused_documents','new_documents','new_embedding_seconds')}), flush=True)
    except BaseException as e:
        manifest.update(status='interrupted', error=f'{type(e).__name__}: {e}'); save(manifest_path, manifest); raise


if __name__ == '__main__': main()
