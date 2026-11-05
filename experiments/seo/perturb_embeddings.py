"""Seeded Gemma semantic-stability pilot on archived writing reviews."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'artifacts/.cache/huggingface/hub'
MODEL = 'google/embeddinggemma-2'
REVISION = 'f9972ac22e696a105c482202646979e33e4b5a1e'
PREFIX = 'task: clustering | query: '
AUDIT = ROOT / 'artifacts/seo-filtering/gpt-cluster-distributions-v1/reviewed_scores.parquet'
REVIEW = ROOT / 'artifacts/seo-filtering/gemma2-cluster-distributions-v1'
OLD = ROOT / 'artifacts/seo-filtering/gemma2-cluster-score-audit-v1'
DEFAULT = ROOT / 'artifacts/seo-filtering/gemma-semantic-stability-v1'
METHODS = ['word_delete', 'span_delete', 'sentence_delete', 'mask_tokens', 'pad_hide']
RATES = [.1, .25, .5]
REPEATS = 8
EXAMPLES = ['replication:A:000_00000.parquet:152450', 'replication:B:001_00000.parquet:35840']


def save(path, obj):
    tmp = path.with_suffix('.partial.json')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path, compression='zstd')


def seed_for(*values):
    return int.from_bytes(hashlib.sha256(':'.join(map(str, (42, *values))).encode()).digest()[:8], 'big')


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=str(CACHE), local_files_only=True)


def sentences(text):
    # A frozen heuristic, including original line breaks; not a linguistic parser.
    return [' '.join(s.split()) for s in re.split(r'(?<=[.!?])\s+|[\r\n]+', text) if s.strip()]


def passage(text, tok, limit=384):
    parts = sentences(text)
    kept = []
    for part in parts:
        candidate = ' '.join(kept + [part])
        if len(tok.encode(candidate, add_special_tokens=False)) > limit:
            break
        kept.append(part)
    if kept:
        return ' '.join(kept), kept, False
    ids = tok.encode(' '.join(text.split()), add_special_tokens=False)[:limit]
    clipped = tok.decode(ids, skip_special_tokens=True)
    return clipped, sentences(clipped), True


def encode(text, tok):
    encoded = tok(PREFIX + text, return_offsets_mapping=True, return_special_tokens_mask=True)
    content = [int(end > len(PREFIX) and not special)
               for (_, end), special in zip(encoded['offset_mapping'], encoded['special_tokens_mask'])]
    return {'input_ids': encoded['input_ids'], 'attention_mask': encoded['attention_mask'],
            'content_mask': content}


def edit_text(text, parts, method, rate, rng, tok):
    words = text.split()
    count = min(len(words) - 1, max(1, round(len(words) * rate))) if rate else 0
    if method == 'word_delete':
        drop = set(rng.choice(len(words), count, replace=False).tolist())
        return ' '.join(w for i, w in enumerate(words) if i not in drop)
    if method == 'span_delete':
        start = int(rng.integers(0, len(words) - count + 1))
        return ' '.join(words[:start] + words[start + count:])
    if method != 'sentence_delete':
        raise ValueError(method)
    if not count or len(parts) < 2:
        return text
    weights = np.array([len(tok.encode(' ' + p, add_special_tokens=False)) for p in parts])
    target = weights.sum() * rate
    best_error, best = float('inf'), None
    # Random sentence subsets with approximately matched removed-token budgets.
    # Accept the first within3% of original; otherwise retain the best of128 draws.
    for _ in range(128):
        order = rng.permutation(len(parts))
        sums = np.cumsum(weights[order])[:-1]
        k = int(np.argmin(abs(sums - target))) + 1
        error = abs(float(sums[k-1]) - target)
        if error < best_error:
            best_error, best = error, set(order[:k].tolist())
        if error <= max(2, .03 * weights.sum()):
            break
    return ' '.join(p for i, p in enumerate(parts) if i not in best)


def make_variant(unit, method, rate, repeat, tok):
    base = encode(unit['text'], tok)
    # Mask and PAD use exactly the same selected token positions.
    rng = np.random.default_rng(seed_for(unit['unit_id'], rate, repeat,
                                         'tokens' if method in ['mask_tokens', 'pad_hide'] else method))
    text = unit['text']
    if method in ['mask_tokens', 'pad_hide']:
        encoded = {k: list(v) for k, v in base.items()}
        positions = np.flatnonzero(encoded['content_mask'])
        count = min(len(positions)-1, max(1, round(len(positions) * rate))) if rate else 0
        chosen = rng.choice(positions, count, replace=False)
        for i in chosen:
            encoded['input_ids'][i] = tok.mask_token_id if method == 'mask_tokens' else tok.pad_token_id
            encoded['content_mask'][i] = 0  # Alternate retained-content pooling.
            if method == 'pad_hide':
                encoded['attention_mask'][i] = 0
        removed = count / len(positions)
    else:
        text = edit_text(text, unit['sentences'], method, rate, rng, tok)
        encoded = encode(text, tok)
        removed = 1 - sum(encoded['content_mask']) / sum(base['content_mask'])
    assert sum(encoded['content_mask']) > 0
    return {'unit_id': unit['unit_id'], 'sample_id': unit['sample_id'], 'scope': unit['scope'],
            'writing': unit['writing'], 'cluster': unit['cluster'], 'method': method,
            'rate': rate, 'repeat': repeat, 'removed_fraction': removed,
            'within_budget': abs(removed-rate) <= .1, 'variant_text': text, **encoded}


def prepare(output):
    if output.exists():
        raise ValueError('Use a fresh output directory')
    tok = tokenizer()
    audit = [r for r in pq.read_table(AUDIT).to_pylist() if r['writing'] in ['word_salad', 'coherent']]
    paths = [folder / 'review_documents.parquet' for folder in [REVIEW, OLD, OLD/'fresh_transfer']]
    texts = {r['sample_id']: r for p in paths for r in pq.read_table(p).to_pylist()}
    lengths = {r['sample_id']: len(tok.encode(texts[r['sample_id']]['text'], add_special_tokens=False)) for r in audit}
    chosen = []
    for cluster in [4, 22, 56, 139, 148, 200, 204]:
        bad = sorted([r for r in audit if r['cluster'] == cluster and r['writing'] == 'word_salad'], key=lambda r:r['sample_id'])
        if cluster == 139:
            order = np.random.default_rng(seed_for(cluster)).permutation(len(bad))[:4]
            bad = [bad[i] for i in order]
        good = [r for r in audit if r['cluster'] == cluster and r['writing'] == 'coherent']
        count = min(len(bad), len(good))
        selected_good = []
        used_domains = set()
        for b in bad[:count]:
            candidates = [r for r in good if r not in selected_good]
            distinct = [r for r in candidates if r['domain'] not in used_domains]
            candidates = distinct or candidates
            g = min(candidates, key=lambda r:(abs(np.log(lengths[r['sample_id']]/lengths[b['sample_id']])), r['sample_id']))
            selected_good.append(g)
            used_domains.add(g['domain'])
        chosen += bad + selected_good
    # Coherent, diverse-topic comparison material; labels only, never GPT score.
    for cluster in [84, 245, 252]:
        good = sorted([r for r in audit if r['cluster'] == cluster and r['writing'] == 'coherent'], key=lambda r:r['sample_id'])
        draw = np.random.default_rng(seed_for('controls', cluster)).permutation(len(good))[:2]
        chosen += [good[i] for i in draw]
    assert len(chosen) == 54 and Counter(r['writing'] for r in chosen) == {'coherent':27,'word_salad':27}
    assert len({r['sample_id'] for r in chosen}) == len(chosen)
    assert set(EXAMPLES) <= {r['sample_id'] for r in chosen}
    units = []
    for sample_id in EXAMPLES:
        r = next(r for r in chosen if r['sample_id'] == sample_id)
        raw = texts[sample_id]['text']
        units.append({'unit_id': 'full-' + str(EXAMPLES.index(sample_id)), 'sample_id': sample_id,
            'scope': 'example_full', 'writing': r['writing'], 'cluster': r['cluster'], 'domain': r['domain'],
            'url': r['url'], 'text': ' '.join(raw.split()), 'sentences': sentences(raw),
            'original_text': raw, 'clipped_sentence': False})
    chosen.sort(key=lambda r:(r['sample_id'] not in EXAMPLES,
                               EXAMPLES.index(r['sample_id']) if r['sample_id'] in EXAMPLES else r['cluster'],r['sample_id']))
    for i, r in enumerate(chosen):
        raw = texts[r['sample_id']]['text']
        text, parts, clipped = passage(raw, tok)
        units.append({'unit_id': f'passage-{i:02}', 'sample_id': r['sample_id'], 'scope': 'panel_passage',
            'writing': r['writing'], 'cluster': r['cluster'], 'domain': r['domain'], 'url': r['url'],
            'text': text, 'sentences': parts, 'original_text': raw, 'clipped_sentence': clipped})
    output.mkdir(parents=True)
    (output/'inputs').mkdir()
    variants = []
    for unit in units:
        unit['content_tokens'] = sum(encode(unit['text'], tok)['content_mask'])
        variants.append({'unit_id':unit['unit_id'],'sample_id':unit['sample_id'],'scope':unit['scope'],
            'writing':unit['writing'],'cluster':unit['cluster'],'method':'original','rate':0.,'repeat':-1,
            'removed_fraction':0.,'within_budget':True,'variant_text':unit['text'], **encode(unit['text'],tok)})
        for method in METHODS:
            for rate in RATES:
                for repeat in range(REPEATS):
                    variants.append(make_variant(unit,method,rate,repeat,tok))
    write(output/'units.parquet',units)
    write(output/'variants.parquet',variants)
    shutil.copyfile(Path(__file__),output/'inputs'/Path(__file__).name)
    source_paths = [AUDIT,*paths,CACHE/'models--google--embeddinggemma-2/snapshots'/REVISION/'tokenizer_config.json',
                    CACHE/'models--google--embeddinggemma-2/snapshots'/REVISION/'config.json']
    manifest = {'status':'prepared','created_at':datetime.now(timezone.utc).isoformat(),'seed':42,
        'model':MODEL,'revision':REVISION,'prefix':PREFIX,'pad_id':tok.pad_token_id,'mask_id':tok.mask_token_id,
        'methods':METHODS,'rates':RATES,'repeats':REPEATS,'units':len(units),'variants':len(variants),
        'panel_documents':len(chosen),'panel_class_counts':dict(Counter(r['writing'] for r in chosen)),
        'panel_cluster_counts':{str(k):dict(Counter(r['writing'] for r in chosen if r['cluster']==k)) for k in sorted({r['cluster'] for r in chosen})},
        'selection':'All23 non-loan reviewed salads, seeded4 loan salads; within-cluster length-matched coherent controls where available, preferring distinct domains. Two coherent recipe/news/politics pages each. Includes both case-study samples. No selection by GPT/perturbation score.',
        'passages':'First complete heuristic sentence/line units up to384 Gemma content tokens; first-sentence overflow explicitly clipped and marked. Raw source texts preserved. Two full-doc case studies additional to54 passage units.',
        'hypothesis':'Prespecified orientation: larger original-to-variant cosine distance or pairwise variant dispersion indicates salad. All methods/rates/pooling controls reported; no fitted rejection threshold.',
        'pooling':['project: mean all attention-valid states, including prompt and visible MASK','retained_content: mean only retained content states; no prompt/special/hidden/masked positions'],
        'positions':'PAD holes keep original positions. Deletions compact positions. MASK positions remain attended. Prompt/BOS/EOS protected.',
        'sentence_budget':'128 random subset candidates; first within3% approximate removed-token budget, else closest. Report actual token removal; strict sensitivity accepts within10 percentage points and >=4 repeats.',
        'provenance':{'dataset':'HuggingFaceFW/fineweb-2','config':'ita_Latn','revision':'af9c13333eb981300149d5ca60a8e9d659b276b9','license':'ODC-By1.0/Common Crawl terms','encoder_license':'Apache-2.0','synthetic_articles':False,'algorithmically_corrupted_variants':True},
        'inputs':{str(p):digest(p) for p in source_paths},'parts':{},
        'source_files':{str(Path(__file__).relative_to(ROOT)):digest(Path(__file__))},
        'outputs':{name:digest(output/name) for name in ['units.parquet','variants.parquet']}}
    save(output/'manifest.json',manifest)
    print(json.dumps({'units':len(units),'variants':len(variants),'panel':manifest['panel_cluster_counts'],
        'pilot_lengths':[u['content_tokens'] for u in units[:4]],'max_length':max(len(v['input_ids']) for v in variants)}),flush=True)


def load_model(device):
    import torch
    from transformers import AutoConfig,AutoModel
    # Small cosine changes are the measured outcome: avoid bfloat16 batch/shape
    # roundoff observed in the pilot's padding-invariance check (~4e-5 drift).
    dtype = torch.float32
    config = AutoConfig.from_pretrained(MODEL,revision=REVISION,cache_dir=str(CACHE),local_files_only=True)
    config.vision_config=None
    config.audio_config=None
    model=AutoModel.from_pretrained(MODEL,revision=REVISION,config=config,cache_dir=str(CACHE),
        local_files_only=True,dtype=dtype,attn_implementation='sdpa').to(device).eval()
    return model,str(dtype)


def embed(model, rows, device):
    import torch
    from torch.nn import functional as F
    n=max(len(r['input_ids']) for r in rows)
    ids=torch.zeros((len(rows),n),dtype=torch.long,device=device)
    attention=torch.zeros_like(ids)
    content=torch.zeros_like(ids)
    for i,r in enumerate(rows):
        k=len(r['input_ids'])
        ids[i,:k]=torch.tensor(r['input_ids'],device=device)
        attention[i,:k]=torch.tensor(r['attention_mask'],device=device)
        content[i,:k]=torch.tensor(r['content_mask'],device=device)
    with torch.inference_mode():
        hidden=model(input_ids=ids,attention_mask=attention,
                     position_ids=torch.arange(n,device=device).unsqueeze(0)).last_hidden_state.float()
        result=[]
        for mask in [attention,content]:
            weights=mask.unsqueeze(-1)
            pooled=(hidden*weights).sum(1)/weights.sum(1)
            result.append(F.normalize(pooled,p=2,dim=-1).cpu().numpy())
    return result


def run(output,device,batch_size,limit):
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((output/'manifest.json').read_text())
    for name in ['units.parquet','variants.parquet']:
        assert digest(output/name)==manifest['outputs'][name]
    units=pq.read_table(output/'units.parquet').to_pylist()
    rows=pq.read_table(output/'variants.parquet').to_pylist()
    selected=units[:limit] if limit else units
    model,dtype=load_model(device)
    manifest.update(status='embedding',dtype=dtype,device=device,batch_size=batch_size)
    (output/'parts').mkdir(exist_ok=True)
    # Validate PAD masking and batch padding before interpreting any variation.
    base=next(r for r in rows if r['unit_id']==units[0]['unit_id'] and r['method']=='original')
    hole=next(r for r in rows if r['unit_id']==units[0]['unit_id'] and r['method']=='pad_hide' and r['rate']==.25)
    alt={**hole,'input_ids':list(hole['input_ids'])}
    for i,a in enumerate(alt['attention_mask']):
        if not a:alt['input_ids'][i]=100
    vectors=embed(model,[hole,alt],device)
    ignored=[float(np.dot(v[0],v[1])) for v in vectors]
    assert min(ignored)>.99999,ignored
    shorter=next(r for r in rows if r['unit_id']==units[0]['unit_id'] and r['method']=='word_delete' and r['rate']==.5)
    alone=embed(model,[shorter],device)
    batched=embed(model,[shorter,base],device)
    parity=[float(np.dot(a[0],b[0])) for a,b in zip(alone,batched)]
    assert min(parity)>.99999,parity
    manifest['masking_checks']={'masked_token_id_invariance_cosine':ignored,'single_vs_batch_cosine':parity}
    save(output/'manifest.json',manifest)
    started=time.monotonic()
    for unit in selected:
        name=f"parts/{unit['unit_id']}.parquet"
        path=output/name
        if name in manifest['parts']:
            assert digest(path)==manifest['parts'][name]
            continue
        group=sorted([r for r in rows if r['unit_id']==unit['unit_id']],key=lambda r:len(r['input_ids']))
        embedded=[]
        for start in range(0,len(group),batch_size):
            batch=group[start:start+batch_size]
            project,retained=embed(model,batch,device)
            for r,a,b in zip(batch,project,retained):
                assert np.isfinite(a).all() and np.isfinite(b).all()
                assert abs(np.linalg.norm(a)-1)<1e-5 and abs(np.linalg.norm(b)-1)<1e-5
                embedded.append({k:v for k,v in r.items() if k not in ['input_ids','attention_mask','content_mask','variant_text']}
                    | {'embedding_project':a.tolist(),'embedding_retained':b.tolist()})
        write(path,embedded)
        manifest['parts'][name]=digest(path)
        manifest['completed_units']=len(manifest['parts'])
        manifest['embedding_seconds']=manifest.get('previous_embedding_seconds',0)+time.monotonic()-started
        save(output/'manifest.json',manifest)
        print(f"Embedded {unit['unit_id']} ({len(manifest['parts'])}/{len(units)}), {time.monotonic()-started:.1f}s",flush=True)
    manifest.update(status='pilot_completed' if limit else 'completed',
        packages={p:version(p) for p in ['torch','transformers','numpy','pyarrow']})
    manifest['previous_embedding_seconds']=manifest['embedding_seconds']
    if device=='cuda':manifest['peak_gpu_bytes']=max(manifest.get('peak_gpu_bytes',0),torch.cuda.max_memory_allocated())
    save(output/'manifest.json',manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run'])
    p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--limit-units',type=int)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.output)
    else:run(a.output,a.device,a.batch_size,a.limit_units)
