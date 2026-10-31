"""Focused checks for label propagation, migration and save/resume."""

from argparse import Namespace
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

from labeling_app import Store, prepare


class LabelingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); baseline=self.root/'source';baseline.mkdir()
        source=[]; samples=[]; assignments=[]
        for domain in range(20):
            for i in range(4):
                key=f'{domain}:{i}'
                source.append({'id':key,'url':f'https://site{domain}.example.test/{i}',
                               'text':f'Full archived text {key}\n<script>not executable</script>'})
                if i<3:
                    samples.append({'original_id':key,'sample_id':'sample:'+key,'subset':'A' if i%2 else 'B'})
                    assignments.append({'sample_id':'sample:'+key,'cluster':0 if i%2 else -1,'probability':.8 if i%2 else 0.})
        # Independent row-group boundaries exercise the random-access text lookup.
        pq.write_table(pa.Table.from_pylist(source[:37]),baseline/'a.parquet',row_group_size=7)
        pq.write_table(pa.Table.from_pylist(source[37:]),baseline/'b.parquet',row_group_size=9)
        for name,rows in [('samples',samples),('assignments',assignments),('clusters',[{'cluster':0,'label':'Fixture topic'}])]:
            pq.write_table(pa.Table.from_pylist(rows),self.root/f'{name}.parquet')
        (self.root/'psl.dat').write_text('test\n')
        self.workspace=self.root/'workspace'
        prepare(Namespace(workspace=self.workspace,samples=self.root/'samples.parquet',assignments=self.root/'assignments.parquet',
                          labels=self.root/'clusters.parquet',baseline=baseline,psl=self.root/'psl.dat',seed=9,holdout=.2,sample_per_stratum=10))
        self.store=Store(self.workspace)
        # The fixture deliberately shares a registrable domain. Override the split
        # for scope tests; the actual hash grouping is checked separately below.
        for row in self.store.rows: row['split']='train'
        for row in self.store.docs.values(): row['split']='train'

    def test_domain_propagation_document_override_abstention_and_replay(self):
        s=self.store; domain='site0.example.test'; key='0:0'
        s.annotate('cluster',0,'word_salad',reviewer='assistant')
        s.annotate('domain',domain,'good_text',['0:0','0:1','0:3'])
        self.assertEqual(s.resolved(s.docs[key])['label'],'good_text')
        self.assertEqual(s.resolved(s.docs['0:1'])['label'],'good_text')
        event=s.annotate('document','0:1','legible_bad',['0:1'])
        self.assertEqual(s.resolved(s.docs['0:1'])['label'],'legible_bad')
        s.undo(event['event_id']);self.assertIsNone(s.decision('document','0:1'))
        self.assertEqual(s.resolved(s.docs['0:1'])['label'],'good_text')
        s.annotate('document',key,'unsure',[key]);self.assertIsNone(s.resolved(s.docs[key])['label'])
        replay=Store(self.workspace)
        self.assertEqual(replay.decision('domain',domain)['label'],'good_text')
        self.assertEqual(replay.decision('document',key)['decision'],'unsure')

    def test_stage1_labels_apply_to_all_members_without_strength_classes(self):
        s=self.store; row=s.docs['0:1'];row['split']='evaluation'
        s.annotate('cluster',0,'word_salad',reviewer='assistant')
        self.assertEqual(s.resolved(row)['label'],'word_salad')
        s.annotate('domain',row['domain'],'good_text',['0:0'])
        self.assertEqual(s.resolved(row)['label'],'good_text')
        s.annotate('document','0:1','legible_bad',['0:1'])
        self.assertEqual(s.resolved(row)['label'],'legible_bad')

    def test_raw_context_text_and_no_repeat_expansion(self):
        s=self.store; first=s.domain('site0.example.test',0)
        self.assertEqual(first['context_count'],4);self.assertEqual(first['working_count'],3)
        self.assertEqual(len(first['documents']),3)
        ids=[r['doc_id'] for r in first['documents']]
        rest=s.domain('site0.example.test',0,1,ids)['documents']
        self.assertEqual(len(rest),1);self.assertFalse(set(ids)&{r['doc_id'] for r in rest})
        self.assertEqual(s.document('19:3')['text'],'Full archived text 19:3\n<script>not executable</script>')

    def test_sample_expansion_preserves_prefix_and_weights(self):
        s=self.store;s.make_sample(10);a=pq.read_table(self.workspace/'sample_queue.parquet').to_pylist()
        s.make_sample(20);b=pq.read_table(self.workspace/'sample_queue.parquet').to_pylist()
        self.assertTrue({r['doc_id'] for r in a} <= {r['doc_id'] for r in b})
        self.assertEqual(len(b),len({r['doc_id'] for r in b}))
        for r in b:self.assertAlmostEqual(r['sampling_weight']*r['inclusion_probability'],1)

    def test_invalid_class_wrong_domain_and_stale_undo_rejected(self):
        s=self.store
        with self.assertRaises(ValueError):s.annotate('domain','site0.example.test','bad',['0:0'])
        with self.assertRaises(ValueError):s.annotate('domain','site0.example.test','good_text',[])
        with self.assertRaises(ValueError):s.annotate('domain','site0.example.test','good_text',['1:0'])
        a=s.annotate('document','0:0','good_text',['0:0'])
        s.annotate('document','0:1','good_text',['0:1'])
        with self.assertRaises(ValueError):s.undo(a['event_id'])

    def test_single_label_file_and_save_resume_undo(self):
        s=self.store;s.annotate('domain','site0.example.test','word_salad',['0:0'])
        event=s.annotate('document','0:1','good_text',['0:1'])
        result=s.export();table=pq.read_table(result['file']);rows=table.to_pylist()
        self.assertEqual(Path(result['file']),self.workspace/'labels.parquet')
        self.assertEqual(len(rows),60)
        lookup={r['doc_id']:r for r in rows}
        self.assertEqual(lookup['0:0']['label'],'word_salad')
        self.assertEqual(lookup['0:1']['label'],'good_text')
        self.assertEqual(lookup['0:1']['source'],'document')
        self.assertFalse({'strength','weak_label','weak_conflict','training_eligible'} & set(table.column_names))
        self.assertFalse((self.workspace/'annotations').exists())
        resumed=Store(self.workspace)
        self.assertEqual(resumed.status()['last_event'],event['event_id'])
        resumed.undo(event['event_id'])
        self.assertEqual(Store(self.workspace).resolved(s.docs['0:1'])['label'],'word_salad')

    def test_legacy_annotations_imported_once_without_loss(self):
        s=self.store
        cluster=s.annotate('cluster',0,'word_salad',reviewer='assistant')
        domain=s.annotate('domain','site0.example.test','good_text',['0:0'])
        document=s.annotate('document','0:1','legible_bad',['0:1'])
        # Stand in for the previous workspace format, preserving all review kinds.
        s.labels_path.unlink()
        old=self.workspace/'annotations';old.mkdir()
        for i,event in enumerate([cluster,domain,document]):
            pq.write_table(pa.Table.from_pylist([event]),old/f'{i}.parquet')
        migrated=Store(self.workspace)
        self.assertEqual(migrated.resolved(migrated.docs['0:0'])['label'],'good_text')
        self.assertEqual(migrated.resolved(migrated.docs['0:1'])['label'],'legible_bad')
        self.assertEqual(migrated.resolved(migrated.docs['1:1'])['label'],'word_salad')
        self.assertEqual(len(migrated.state),3)
        migrated.annotate('document','0:1','good_text',['0:1'])
        self.assertEqual(Store(self.workspace).resolved(migrated.docs['0:1'])['label'],'good_text')
        self.assertEqual(len(list(old.glob('*.parquet'))),3)

    def test_failed_save_does_not_replace_committed_labels(self):
        s=self.store
        s.annotate('document','0:0','good_text',['0:0'])
        saved=s.labels_path.read_bytes()
        with patch('labeling_app.atomic_parquet',side_effect=OSError('Disk full')):
            with self.assertRaises(OSError):
                s.annotate('document','0:0','word_salad',['0:0'])
        self.assertEqual(s.labels_path.read_bytes(),saved)
        s.refresh()
        self.assertEqual(s.resolved(s.docs['0:0'])['label'],'good_text')

    def test_registrable_group_split_is_stable(self):
        s=Store(self.workspace)
        self.assertEqual(len({r['split'] for r in s.rows}),1)
        self.assertEqual(len({r['split_group'] for r in s.rows}),1)

    @unittest.skipUnless(os.environ.get('RUN_LOCAL_HTTP_TESTS')=='1','local sockets optional')
    def test_http_token_validation_label_and_undo_in_fixture_only(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        process=subprocess.Popen([sys.executable,str(Path(__file__).with_name('labeling_app.py')),'--workspace',str(self.workspace),'serve','--port',str(port)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        self.addCleanup(lambda:process.stderr.close())
        base=f'http://127.0.0.1:{port}'
        try:
            for _ in range(100):
                try:
                    with urllib.request.urlopen(base+'/health',timeout=1):break
                except (OSError,urllib.error.URLError):time.sleep(.05)
            else:self.fail('Fixture server did not start')
            with urllib.request.urlopen(base+'/documents') as response:html=response.read().decode()
            token=re.search("const token='([^']+)'",html).group(1)
            body=json.dumps({'kind':'document','target':'0:0','decision':'good_text','reviewed_ids':['0:0']}).encode()
            request=urllib.request.Request(base+'/api/label',body,{'Content-Type':'application/json'})
            with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
            self.assertEqual(error.exception.code,403)
            request.add_header('X-Review-Token',token)
            with urllib.request.urlopen(request) as response:event=json.load(response)
            self.assertEqual(event['reviewer'],'user')
            request=urllib.request.Request(base+'/api/undo',json.dumps({'event_id':event['event_id']}).encode(),{'Content-Type':'application/json','X-Review-Token':token})
            with urllib.request.urlopen(request) as response:restored=json.load(response)
            self.assertEqual(restored['decision'],'clear')
        finally:
            process.terminate();process.wait(timeout=10)


if __name__=='__main__':unittest.main()
