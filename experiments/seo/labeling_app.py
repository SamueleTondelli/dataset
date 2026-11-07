"""Local domain/document annotation for the frozen joint 100k experiment."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import hashlib
import ipaddress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import secrets
import shutil
import threading
from urllib.parse import parse_qs, urlsplit
import uuid

import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .embed_cluster import file_hash
else:
    from embed_cluster import file_hash


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKSPACE = ROOT / 'artifacts/seo-labeling/joint-100k'
CLASSES = ('word_salad', 'legible_bad', 'good_text')
RUBRIC = {
    'word_salad': 'Nonsense, broken language, keyword soup or unrelated fragments stitched together.',
    'legible_bad': 'Readable SEO/spam, unwanted promotion (including steroid sales), or low-value templated copy. Judge substance and purpose, not topic alone.',
    'good_text': 'Useful coherent articles, discussions, documentation, reference material or other substantive text. Commercial or controversial topics are not automatically bad.',
}


def registrable_domain(host, rules):
    """Apply the pinned Public Suffix List, including wildcard/exception rules."""
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    labels = host.split('.')
    matches = [1]
    for i in range(len(labels)):
        suffix = '.'.join(labels[i:])
        if '!' + suffix in rules:
            size = len(labels) - i - 1
            break
        if suffix in rules:
            matches.append(len(labels) - i)
        if i > 0 and '*.' + suffix in rules:
            matches.append(len(labels) - i + 1)
    else:
        size = max(matches)
    return '.'.join(labels[-(size + 1):])


def utc():
    return datetime.now(timezone.utc).isoformat()


def stable_number(seed, value):
    return int.from_bytes(hashlib.sha256(f'{seed}:{value}'.encode()).digest()[:8], 'big')


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.flush(); os.fsync(stream.fileno())
    commit_file(tmp, path)


def commit_file(tmp, path):
    os.replace(tmp, path)
    directory=os.open(path.parent,os.O_RDONLY)
    try: os.fsync(directory)
    finally: os.close(directory)


def atomic_parquet(path, table):
    tmp = path.with_suffix('.tmp')
    pq.write_table(table, tmp, compression='zstd')
    with tmp.open('rb') as stream: os.fsync(stream.fileno())
    commit_file(tmp, path)


def prepare(args):
    args.workspace.mkdir(parents=True, exist_ok=False)
    samples = pq.read_table(args.samples, columns=['sample_id', 'original_id', 'subset']).to_pylist()
    assignments = pq.read_table(args.assignments).to_pylist()
    if [r['sample_id'] for r in samples] != [r['sample_id'] for r in assignments]:
        raise ValueError('Sample/assignment IDs or order differ')
    pool = {r['original_id']: r | {'cluster': a['cluster']} for r, a in zip(samples, assignments)}
    if len(pool) != len(samples): raise ValueError('Working-pool document IDs must be unique')
    psl = args.psl.read_text()
    rules = set()
    for line in psl.splitlines():
        line = line.strip()
        if not line or line.startswith('//'): continue
        prefix = '!' if line.startswith('!') else '*.' if line.startswith('*.') else ''
        rules.add(prefix + line[len(prefix):].encode('idna').decode('ascii'))
    files = sorted(args.baseline.glob('*.parquet'))
    if not files: raise ValueError('No source files')
    seen, found = set(), set()
    path = args.workspace / 'documents.parquet'
    tmp = path.with_suffix('.tmp')
    writer = None
    try:
        for source in files:
            with pq.ParquetFile(source) as reader:
                for batch in reader.iter_batches(batch_size=2000, columns=['id', 'url', 'text']):
                    rows = []
                    for row in batch.to_pylist():
                        key = row['id']
                        if key in seen: raise ValueError(f'Duplicate source ID: {key}')
                        seen.add(key)
                        host = (urlsplit(row['url']).hostname or '').lower().rstrip('.').removeprefix('www.').encode('idna').decode('ascii')
                        if not host: raise ValueError('Empty source hostname')
                        group = registrable_domain(host, rules)
                        info = pool.get(key)
                        if info: found.add(key)
                        rows.append({'doc_id': key, 'sample_id': info['sample_id'] if info else None,
                                     'url': row['url'], 'text': row['text'], 'domain': host,
                                     'split_group': group, 'split': 'evaluation' if stable_number(args.seed, group)/2**64 < args.holdout else 'train',
                                     'in_pool': info is not None, 'subset': info['subset'] if info else None,
                                     'cluster': info['cluster'] if info else -2})
                    schema = pa.schema([('doc_id',pa.string()),('sample_id',pa.string()),('url',pa.string()),('text',pa.string()),
                                        ('domain',pa.string()),('split_group',pa.string()),('split',pa.string()),('in_pool',pa.bool_()),
                                        ('subset',pa.string()),('cluster',pa.int64())])
                    table = pa.Table.from_pylist(rows, schema=schema)
                    if writer is None: writer = pq.ParquetWriter(tmp, schema, compression='zstd')
                    writer.write_table(table, row_group_size=2000)
        if found != pool.keys(): raise ValueError('Working-pool IDs missing from the baseline')
    finally:
        if writer: writer.close()
    os.replace(tmp, path)
    shutil.copyfile(args.labels, args.workspace/'clusters.parquet')
    shutil.copyfile(args.psl, args.workspace/'public_suffix_list.dat')
    atomic_json(args.workspace/'rubric.json', RUBRIC)
    manifest = {'status':'prepared','created_at':utc(),'seed':args.seed,'holdout_fraction':args.holdout,
                'sample_per_stratum':args.sample_per_stratum,'working_documents':len(pool),'context_documents':len(seen),
                'domain_scope':'normalized hostname; www variants combined; labels apply within this frozen corpus',
                'split_scope':'registrable domain, including the pinned Public Suffix List private section',
                'input_checksums':{str(p):file_hash(p) for p in [args.samples,args.assignments,args.labels,args.psl,*files]},
                'data_sha256':file_hash(path),'classes':list(CLASSES)}
    manifest['fingerprint'] = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    atomic_json(args.workspace/'manifest.json', manifest)
    store = Store(args.workspace)
    store.make_sample(args.sample_per_stratum)
    print(json.dumps({'workspace':str(args.workspace),'working_documents':len(pool),'context_documents':len(seen)},indent=2))


class Store:
    def __init__(self, workspace):
        self.workspace = Path(workspace)
        self.manifest = json.loads((self.workspace/'manifest.json').read_text())
        self.path = self.workspace/'documents.parquet'
        table = pq.read_table(self.path, columns=['doc_id','sample_id','url','domain','split_group','split','in_pool','subset','cluster'])
        self.rows = table.to_pylist()
        self.docs = {r['doc_id']: r | {'row':i} for i,r in enumerate(self.rows)}
        self.pool = [r['doc_id'] for r in self.rows if r['in_pool']]
        self.domains = defaultdict(list); self.counts = defaultdict(Counter)
        for r in self.rows:
            self.domains[r['domain']].append(r['doc_id'])
            if r['in_pool']: self.counts[r['cluster']][r['domain']] += 1
        self.clusters = {r['cluster']:r for r in pq.read_table(self.workspace/'clusters.parquet').to_pylist()}
        self.starts = []; offset=0
        with pq.ParquetFile(self.path) as reader:
            for i in range(reader.num_row_groups):
                self.starts.append(offset); offset += reader.metadata.row_group(i).num_rows
        self.lock = threading.RLock(); self.state={}; self.last_action=None; self.version=None
        self.labels_path = self.workspace/'labels.parquet'
        with self.transaction():
            if not self.labels_path.exists():
                # Import existing decisions once. Keep the old files unchanged.
                for path in sorted((self.workspace/'annotations').glob('*.parquet')):
                    for event in pq.read_table(path).to_pylist():
                        if event['data_fingerprint'] != self.manifest['fingerprint']:
                            raise ValueError('Annotation/source fingerprint mismatch')
                        self.state[event['kind'],event['target']] = event
                self.persist()

    @contextmanager
    def transaction(self):
        with self.lock, (self.workspace/'.annotations.lock').open('a+') as stream:
            fcntl.flock(stream,fcntl.LOCK_EX)
            try:
                self.refresh(); yield
            except Exception:
                self.version=None  # Reload committed state after an unsuccessful save.
                raise
            finally: fcntl.flock(stream,fcntl.LOCK_UN)

    def refresh(self):
        if not self.labels_path.exists(): return
        stat=self.labels_path.stat(); version=(stat.st_ino,stat.st_mtime_ns,stat.st_size)
        if version==self.version: return
        metadata=pq.read_metadata(self.labels_path).metadata
        saved=json.loads(metadata[b'review_state'])
        if saved['data_fingerprint'] != self.manifest['fingerprint']:
            raise ValueError('Annotation/source fingerprint mismatch')
        self.state={(r['kind'],r['target']):r for r in saved['decisions']}
        self.last_action=saved.get('last_action'); self.version=version

    def persist(self):
        plan={r['doc_id']:r for r in pq.read_table(self.workspace/'sample_queue.parquet').to_pylist()} if (self.workspace/'sample_queue.parquet').exists() else {}
        rows=[]
        for key in self.pool:
            row=self.docs[key]; result=self.resolved(row); selected=result.pop('annotation')
            rows.append({k:row[k] for k in ('doc_id','sample_id','domain','split_group','split','cluster')} | result |
                        {'reviewer':selected['reviewer'] if selected else None,
                         'note':selected['note'] if selected else None,
                         'timestamp':selected['timestamp'] if selected else None,
                         'annotation_id':selected['event_id'] if selected else None,
                         'inclusion_probability':plan.get(key,{}).get('inclusion_probability'),
                         'sampling_weight':plan.get(key,{}).get('sampling_weight')})
        # Current scope decisions and one undo slot travel with the document labels.
        # A single atomic file is sufficient to save and resume the complete review.
        saved={'data_fingerprint':self.manifest['fingerprint'],'decisions':list(self.state.values()),
               'last_action':self.last_action,'label_precedence':'document > domain > cluster',
               'rubric':self.rubric()[0]}
        table=pa.Table.from_pylist(rows).replace_schema_metadata({b'review_state':json.dumps(saved).encode()})
        atomic_parquet(self.labels_path,table)
        self.version=None

    def rubric(self):
        value = json.loads((self.workspace/'rubric.json').read_text())
        return value, hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

    def decision(self, kind, target):
        return self.state.get((kind,str(target)))

    def annotate(self, kind, target, decision, reviewed_ids=(), reviewer='user', note=''):
        if kind not in ('cluster','domain','document'): raise ValueError('Unknown annotation kind')
        if decision not in (*CLASSES,'mixed','unsure','skip','clear'): raise ValueError('Unknown decision')
        target = str(target)
        if kind=='cluster' and int(target) not in self.clusters: raise ValueError('Unknown cluster')
        if kind=='domain' and target not in self.domains: raise ValueError('Unknown domain')
        if kind=='document' and target not in self.docs: raise ValueError('Unknown document')
        if kind=='domain' and decision in CLASSES and not reviewed_ids:
            raise ValueError('Open at least one archived page before labeling a domain')
        for key in reviewed_ids:
            if key not in self.docs: raise ValueError('Unknown reviewed document')
            row = self.docs[key]
            if kind=='domain' and row['domain']!=target: raise ValueError('Review document belongs to another domain')
            if kind=='cluster' and row['cluster']!=int(target): raise ValueError('Review document belongs to another cluster')
        if kind=='document' and list(reviewed_ids)!=[target]: raise ValueError('Document labels require their own review ID')
        event = {'event_id':str(uuid.uuid4()),'timestamp':utc(),'kind':kind,'target':target,'decision':decision,
                 'label':decision if decision in CLASSES else None,'reviewer':reviewer,'note':note,'reviewed_ids':list(reviewed_ids),
                 'rubric_sha256':self.rubric()[1],'data_fingerprint':self.manifest['fingerprint']}
        with self.transaction():
            previous=self.decision(kind,target)
            self.state[kind,target]=event
            self.last_action={'event':event,'previous':previous}
            self.persist()
        return event

    def undo(self, event_id):
        with self.transaction():
            if not self.last_action or self.last_action['event']['event_id']!=event_id:
                raise ValueError('Undo target is no longer the latest action; reload first')
            event=self.last_action['event']; previous=self.last_action['previous']
            key=(event['kind'],event['target'])
            if previous: self.state[key]=previous
            else: self.state.pop(key,None)
            self.last_action=None
            self.persist()
            return previous or event | {'decision':'clear','label':None}

    @lru_cache(maxsize=8)
    def text_group(self, group):
        with pq.ParquetFile(self.path) as reader: return reader.read_row_group(group,columns=['text'])

    def document(self, key):
        row=self.docs[key]; group=bisect_right(self.starts,row['row'])-1
        text=self.text_group(group)['text'][row['row']-self.starts[group]].as_py()
        label=self.resolved(row)
        return {k:v for k,v in row.items() if k!='row'} | {'text':text,'current':self.decision('document',key),
                'cluster_description':self.clusters.get(row['cluster'],{}).get('label','Unassigned / outside working pool'),
                'effective_label':label['label']}

    def domain(self, domain, focus=-1, round_number=0, exclude=()):
        all_ids=self.domains[domain]
        ids=[key for key in all_ids if key not in set(exclude)]; rng=random.Random(stable_number(self.manifest['seed'],f'{domain}:{round_number}'));rng.shuffle(ids)
        groups=defaultdict(list)
        for key in ids: groups[self.docs[key]['cluster']].append(key)
        selected=[]
        if groups[focus]: selected.append(groups[focus].pop())
        for cluster in sorted(groups,key=lambda c: -len(groups[c])):
            if groups[cluster] and len(selected)<3: selected.append(groups[cluster].pop())
        for key in ids:
            if len(selected)==3: break
            if key not in selected: selected.append(key)
        pool=[self.docs[key] for key in all_ids if self.docs[key]['in_pool']]
        return {'domain':domain,'context_count':len(all_ids),'working_count':len(pool),
                'training_count':sum(r['split']=='train' for r in pool),
                'cluster_counts':dict(Counter(str(r['cluster']) for r in pool)),
                'current':self.decision('domain',domain),'documents':[self.document(key) for key in selected]}

    def domain_queue(self, cluster='all', top=5, reviewed=False):
        if not 1<=top<=100: raise ValueError('Top N must be between 1 and 100')
        nominations={}
        clusters=sorted(c for c in self.counts if c>=0) if cluster=='all' else [int(cluster)]
        total=covered=0
        for c in clusters:
            seed=self.decision('cluster',c)
            if seed and seed['label'] and cluster=='all': continue
            ranked=[]
            for domain,n in self.counts[c].most_common():
                row=self.docs[self.domains[domain][0]]
                if row['split']!='train': continue
                total+=n; ranked.append((domain,n))
            for rank,(domain,n) in enumerate(ranked[:top],1):
                covered+=n
                current=self.decision('domain',domain)
                if not reviewed and current and current['decision']!='clear': continue
                if domain not in nominations:
                    nominations[domain]={'domain':domain,'cluster_count':n,'focus':c,'rank':rank,'nominated_clusters':[],
                                         'working_count':sum(self.docs[key]['in_pool'] for key in self.domains[domain]),'current':current}
                nominations[domain]['nominated_clusters'].append(c)
        rows=sorted(nominations.values(),key=lambda r:(-r['working_count'],r['domain']))
        return {'items':rows,'coverage':covered/total if total else 0,'covered_documents':covered,'candidate_documents':total,
                'note':'Coverage within selected training clusters; ranked before hiding reviewed domains.'}

    def make_sample(self, per_stratum):
        if not 1<=per_stratum<=10000: raise ValueError('Sampling budget must be 1–10000 per stratum')
        rows=[]
        for split in ('train','evaluation'):
            for stratum in ('clustered','unclustered'):
                ids=[key for key in self.pool if self.docs[key]['split']==split and (self.docs[key]['cluster']>=0)==(stratum=='clustered')]
                random.Random(stable_number(self.manifest['seed'],split+stratum)).shuffle(ids)
                fraction=self.manifest['holdout_fraction'] if split=='evaluation' else 1-self.manifest['holdout_fraction']
                n=min(len(ids),max(1,round(per_stratum*fraction))) if ids else 0
                for rank,key in enumerate(ids[:n]):
                    rows.append({'doc_id':key,'split':split,'stratum':stratum,'rank':rank,
                                 'inclusion_probability':n/len(ids),'sampling_weight':len(ids)/n})
        atomic_parquet(self.workspace/'sample_queue.parquet',pa.Table.from_pylist(rows))
        atomic_json(self.workspace/'sampling.json',{'per_stratum':per_stratum,'created_at':utc(),'seed':self.manifest['seed'],
                    'method':'seeded uniform sampling without replacement within split × clustered/unclustered strata; expansion takes a longer prefix'})
        with self.transaction(): self.persist()

    def document_queue(self, split='train', stratum='all', reviewed=False):
        rows=pq.read_table(self.workspace/'sample_queue.parquet').to_pylist()
        return [r | {'domain':self.docs[r['doc_id']]['domain'],'current':self.decision('document',r['doc_id'])}
                for r in sorted(rows,key=lambda r:(r['rank'],r['stratum']))
                if r['split']==split and (stratum=='all' or r['stratum']==stratum)
                and (reviewed or not self.decision('document',r['doc_id']) or self.decision('document',r['doc_id'])['decision']=='clear')]

    def resolved(self, row):
        selected=None
        for kind,target in [('document',row['doc_id']),('domain',row['domain']),('cluster',row['cluster'])]:
            event=self.decision(kind,target)
            if not event or event['decision']=='clear': continue
            # Unsure/mixed/skip deliberately leaves the document without a class.
            selected=event
            break
        return {'label':selected['label'] if selected else None,
                'decision':selected['decision'] if selected else None,
                'source':selected['kind'] if selected else None,'annotation':selected}

    def status(self):
        counts=Counter(); signal=Counter()
        for event in self.state.values():
            if event['decision']!='clear': counts[event['kind']]+=1;signal[event['decision']]+=1
        return {'working_documents':len(self.pool),'context_documents':len(self.rows),'annotations':dict(counts),
                'decisions':dict(signal),'clusters':list(self.clusters.values()),'rubric':self.rubric()[0],
                'sampling':json.loads((self.workspace/'sampling.json').read_text()),
                'domain_scope':self.manifest['domain_scope'],'holdout_fraction':self.manifest['holdout_fraction'],
                'last_event':self.last_action['event']['event_id'] if self.last_action else None}

    def export(self):
        with self.transaction():
            self.persist()
            return {'file':str(self.labels_path),'rows':len(self.pool),
                    'labeled':sum(bool(self.resolved(self.docs[key])['label']) for key in self.pool)}


def serve(args):
    store=Store(args.workspace)
    if file_hash(store.path)!=store.manifest['data_sha256']: raise ValueError('Prepared dataset changed')
    token=secrets.token_urlsafe(24)
    html=(Path(__file__).with_suffix('.html')).read_text().replace('__TOKEN__',token)
    class Handler(BaseHTTPRequestHandler):
        def reply(self, value, status=200, content_type='application/json'):
            data=(json.dumps(value,ensure_ascii=False) if content_type=='application/json' else value).encode()
            self.send_response(status);self.send_header('Content-Type',content_type+'; charset=utf-8')
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)

        def do_GET(self):
            parsed=urlsplit(self.path);q={k:v[0] for k,v in parse_qs(parsed.query).items()}
            try:
                with store.lock:
                    store.refresh()
                    if parsed.path in ('/','/domains','/documents'): return self.reply(html,content_type='text/html')
                    if parsed.path=='/api/status': return self.reply(store.status())
                    if parsed.path=='/api/domains': return self.reply(store.domain_queue(q.get('cluster','all'),int(q.get('top',5)),q.get('reviewed')=='true'))
                    if parsed.path=='/api/domain': return self.reply(store.domain(q['domain'],int(q.get('focus',-1)),int(q.get('round',0)),json.loads(q.get('exclude','[]'))))
                    if parsed.path=='/api/documents': return self.reply(store.document_queue(q.get('split','train'),q.get('stratum','all'),q.get('reviewed')=='true'))
                    if parsed.path=='/api/document': return self.reply(store.document(q['id']))
                    if parsed.path=='/health': return self.reply({'ok':True})
                    return self.reply({'error':'Not found'},404)
            except (ValueError,KeyError) as error: self.reply({'error':str(error)},400)

        def do_POST(self):
            if self.headers.get('X-Review-Token')!=token: return self.reply({'error':'Invalid review token'},403)
            origin=self.headers.get('Origin')
            if origin and origin not in (f'http://127.0.0.1:{args.port}',f'http://localhost:{args.port}'): return self.reply({'error':'Origin rejected'},403)
            length=int(self.headers.get('Content-Length','0'))
            if length>65536 or self.headers.get('Content-Type','').split(';')[0]!='application/json': return self.reply({'error':'Expected bounded JSON body'},400)
            try:
                value=json.loads(self.rfile.read(length))
                if self.path=='/api/label':
                    return self.reply(store.annotate(value['kind'],value['target'],value['decision'],value.get('reviewed_ids',[]),
                                       reviewer='user',note=value.get('note','')))
                if self.path=='/api/undo': return self.reply(store.undo(value['event_id']))
                if self.path=='/api/sample':
                    with store.lock: store.make_sample(int(value['per_stratum']))
                    return self.reply({'ok':True})
                if self.path=='/api/rubric':
                    rubric=value['rubric']
                    if set(rubric)!=set(CLASSES) or not all(isinstance(v,str) and 1<=len(v)<=4000 for v in rubric.values()): raise ValueError('Invalid rubric')
                    with store.lock: atomic_json(store.workspace/'rubric.json',rubric)
                    return self.reply({'ok':True})
                if self.path=='/api/export': return self.reply(store.export())
                return self.reply({'error':'Not found'},404)
            except (ValueError,KeyError,TypeError) as error: self.reply({'error':str(error)},400)

        def log_message(self, format, *values):
            pass
    # One serving process per workspace; annotation writes also take a separate file lock.
    with (args.workspace/'.server.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
        print(f'Domain review: http://127.0.0.1:{args.port}/domains\nDocument review: http://127.0.0.1:{args.port}/documents',flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
        finally: server.server_close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,default=DEFAULT_WORKSPACE)
    sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare')
    p.add_argument('--samples',type=Path,default=ROOT/'artifacts/seo-embeddings/gemma2-100k/embeddings.parquet')
    p.add_argument('--assignments',type=Path,default=ROOT/'artifacts/seo-embeddings/joint-100k/joint/umap10_seed42_leaf50_10/assignments.parquet')
    p.add_argument('--labels',type=Path,default=ROOT/'artifacts/seo-embeddings/joint-100k-labels/cluster_labels.parquet')
    p.add_argument('--baseline',type=Path,default=ROOT/'artifacts/fineweb2/raw-baseline-1b-replication/data')
    p.add_argument('--psl',type=Path,default=DEFAULT_WORKSPACE/'public_suffix_list.dat')
    p.add_argument('--seed',type=int,default=20261029)
    p.add_argument('--holdout',type=float,default=.2)
    p.add_argument('--sample-per-stratum',type=int,default=200)
    p=sub.add_parser('serve');p.add_argument('--port',type=int,default=8765)
    p=sub.add_parser('seed-clusters');p.add_argument('--label',choices=CLASSES,required=True);p.add_argument('--clusters',type=int,nargs='+',required=True)
    p.add_argument('--note',required=True)
    p.add_argument('--evidence',type=Path,help='Reviewed source documents, with cluster and original_id columns')
    p.add_argument('--reviewer',default='user')
    sub.add_parser('export')
    args=parser.parse_args()
    if args.action=='prepare':
        if not 0<args.holdout<1: parser.error('Holdout fraction must be between 0 and 1')
        prepare(args)
    elif args.action=='serve': serve(args)
    elif args.action=='seed-clusters':
        store=Store(args.workspace)
        evidence=pq.read_table(args.evidence).to_pylist() if args.evidence else []
        for c in args.clusters:
            reviewed=[r['original_id'] for r in evidence if r['cluster']==c]
            store.annotate('cluster',c,args.label,reviewed,reviewer=args.reviewer,note=args.note)
        print(f'Saved labels for {len(args.clusters)} clusters; no manual domain/document labels created.')
    else: print(json.dumps(Store(args.workspace).export(),indent=2))


if __name__=='__main__': main()
