"""Live scalar cadence, partial writes, bounded readers, and read-only HTTP API."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

from llm_training.monitoring.live import LiveLog, settings
from llm_training.monitoring.server import Tail, Run, Dashboard, make_server


class MonitoringTests(unittest.TestCase):
    def fixture(self, path):
        path.mkdir()
        metadata = {'run_name':path.name,'status':'running','description':'fixture',
                    'parameter_count':100,'model_config':{'context_length':4},
                    'training_config':{'batch_size':2,'eval_every':10,'grad_clip':1},
                    'start_step':10,'tokens_before_start':80,'tokens_per_update':8}
        (path/'metadata.json').write_text(json.dumps(metadata))
        (path/'metrics.csv').write_text('step,train_loss,val_loss,elapsed_seconds,tokens_processed,tokens_per_second,learning_rate\n10,,4.5,0,0,,\n20,3.8,4.0,2,80,40,0.001\n')
        return metadata

    def test_tail_retries_partial_lines_rotation_and_retention(self):
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'live.jsonl'
            path.write_bytes(b'{"step":1,"train_loss":4}\n{"step":2')
            reader=Tail(path,limit=2)
            self.assertEqual(len(reader.read()),1)
            with path.open('ab') as f:f.write(b',"train_loss":3}\n')
            self.assertEqual([r['step'] for r in reader.read()],[1,2])
            with path.open('ab') as f:f.write(b'{"step":3,"train_loss":2}\n')
            self.assertEqual([r['step'] for r in reader.read()],[2,3])
            path.write_text('{"step":0}\n')
            self.assertEqual([r['step'] for r in reader.read()],[0])
            path.unlink()
            self.assertFalse(reader.read())

    def test_payload_resumed_tokens_channels_and_samples(self):
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'run';self.fixture(path)
            (path/'statistics.jsonl').write_text(json.dumps({'step':20,'interval':{'gradient_norm_mean':2},
                  'tensors':{'embedding':{'shape':[8,4],'weight_rms':.2,'update_rms':.01}}})+'\n')
            (path/'samples.txt').write_text('hello <script>literal text</script>')
            payload=Run(path,limit=20).payload(['tensors.embedding.update_rms'])
            self.assertEqual(payload['records']['eval'][-1]['total_tokens'],160)
            self.assertEqual(payload['records']['stats'][0]['tensors.embedding.update_rms'],.01)
            self.assertNotIn('tensors.embedding.weight_rms',payload['records']['stats'][0])
            self.assertIn('tensors.embedding.weight_rms',payload['channels'])
            self.assertNotIn('tensors.embedding.shape',payload['channels'])
            self.assertIn('<script>',payload['samples'])  # Client renders samples using textContent.
            (path/'metadata.json').write_text('{')
            # Cached valid metadata survives an in-progress metadata rewrite.
            run=Run(path,20);run.metadata=payload['metadata']
            self.assertEqual(run.payload()['metadata']['description'],'fixture')

    def test_live_records_total_tokens_and_disabled_logging(self):
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'run';metadata=self.fixture(path)
            with LiveLog(path,metadata) as log:
                self.assertEqual(log.every,10)
                log.record(20,3.2,{'tokens_processed':80,'elapsed_seconds':2,'tokens_per_second':40},.001,2)
            row=json.loads((path/'live.jsonl').read_text())
            self.assertEqual(row['tokens_processed_total'],160)
            self.assertEqual(row['clip_scale'],.5)
            disabled=Path(temporary)/'disabled';disabled.mkdir()
            with LiveLog(disabled,{**metadata,'monitoring_config':{'every':0}}) as log:
                log.record(1,1,{})
            self.assertFalse((disabled/'live.jsonl').exists())
            for value in (-1,True,1.5):
                with self.assertRaises(ValueError):settings({'monitoring':{'every':value}})

    def test_branch_lineage_snapshot_ancestors_fork_cutoffs_and_changed_batch(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            def create(name,start,base,tpu,steps,source=None):
                path=root/name;path.mkdir()
                metadata={'start_step':start,'tokens_before_start':base,'tokens_per_update':tpu,
                          'model_config':{'context_length':4},'training_config':{'batch_size':tpu//4},
                          'resumed_from':str(source) if source else None}
                (path/'metadata.json').write_text(json.dumps(metadata))
                (path/'metrics.csv').write_text('step,train_loss,val_loss,tokens_processed\n'+
                    ''.join(f'{step},4,4,{(step-start)*tpu}\n' for step in steps))
                return path
            grand=create('grand',0,0,8,[0,10,20,30])
            parent=create('parent',10,80,8,[10,20,30],grand/'checkpoints/step-00010/checkpoint.json')
            child=create('child',20,160,16,[20,21,30],parent/'stable-checkpoint.json')
            dashboard=Dashboard(root);registered=dashboard.discover()
            result=dashboard.payload(registered['child'],registered,ancestors=True)
            self.assertEqual(result['lineage'],{'parent_id':'parent','parent_available':True,'fork_step':20,'fork_tokens':160})
            self.assertEqual([r['id'] for r in result['ancestors']],['parent','grand'])
            self.assertEqual([r['step'] for r in result['ancestors'][0]['records']['eval']],[10,20])
            self.assertEqual([r['step'] for r in result['ancestors'][1]['records']['eval']],[0,10])
            self.assertEqual(result['records']['eval'][1]['total_tokens'],176)
            self.assertEqual(dashboard.payload(registered['child'],registered)['ancestors'],[])
            single=Dashboard(root,run=child)
            self.assertEqual(set(single.discover()),{'child','parent','grand'})
            # Missing/archived parent and cycles report status without following arbitrary paths.
            metadata=json.loads((grand/'metadata.json').read_text())
            metadata['resumed_from']=str(root/'archived/checkpoint.json')
            (grand/'metadata.json').write_text(json.dumps(metadata))
            missing=dashboard.payload(registered['grand'],registered,ancestors=True)
            self.assertFalse(missing['lineage']['parent_available'])
            metadata['resumed_from']=str(child/'checkpoint.json')
            (grand/'metadata.json').write_text(json.dumps(metadata))
            cycle=dashboard.payload(registered['child'],registered,ancestors=True)
            self.assertIn('cycle',cycle['lineage_warning'])

    def test_tensor_overview_selects_metric_and_pooling_inputs(self):
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'run';self.fixture(path)
            (path/'statistics.jsonl').write_text(json.dumps({'step':20,'tensors':{
                'blocks.0.attention.qkv.weight':{'elements':32,'weight_rms':.2,
                   'update_rms':.01,'relative_update':.05,'gradient_rms':.4},
                'blocks.1.mlp.weight':{'elements':64,'weight_rms':.1,
                   'update_rms':.02,'relative_update':.2}}})+'\n')
            run=Run(path,limit=20)
            row=run.payload(tensor_metric='relative_update')['records']['stats'][0]
            self.assertEqual(row['tensors.blocks.1.mlp.weight.relative_update'],.2)
            self.assertEqual(row['tensors.blocks.0.attention.qkv.weight.elements'],32)
            self.assertIn('tensors.blocks.0.attention.qkv.weight.update_rms',row)
            self.assertNotIn('tensors.blocks.0.attention.qkv.weight.gradient_rms',row)
            self.assertFalse(any(k.startswith('tensors.') for k in
                run.payload(tensor_metric='invalid')['records']['stats'][0]))

    def test_http_reads_only_registered_runs_and_refreshes(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);path=root/'run';self.fixture(path)
            server=make_server(root,port=0)
            worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
            base=f'http://127.0.0.1:{server.server_port}'
            try:
                def get(url):
                    with urlopen(base+url,timeout=5) as response:return json.load(response)
                self.assertEqual(get('/api/runs')[0]['id'],'run')
                self.assertEqual(get('/api/run?id=run')['records']['eval'][-1]['step'],20)
                self.assertEqual(get('/api/run?id=run&ancestors=1')['ancestors'],[])
                with (path/'metrics.csv').open('a') as f:f.write('30,3.5,3.7,4,160,40,0.001\n')
                self.assertEqual(get('/api/run?id=run')['records']['eval'][-1]['step'],30)
                with self.assertRaises(HTTPError) as error:get('/api/run?id=../other')
                self.assertEqual(error.exception.code,404)
                with urlopen(base+'/',timeout=5) as response:
                    self.assertIn(b'Training monitor',response.read())
                with urlopen(base+'/parameters.mjs',timeout=5) as response:
                    self.assertIn(b'summarizeTensors',response.read())
                with urlopen(base+'/branches.mjs',timeout=5) as response:
                    self.assertIn(b'continuationPoints',response.read())
            finally:
                server.shutdown();server.server_close();worker.join(timeout=5)


if __name__=='__main__':unittest.main()
