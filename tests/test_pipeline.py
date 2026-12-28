"""Small offline tests for orchestration and communication. Never start a full fit."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import hashlib
import json
import struct
import sys
import numpy as np

from tools.common import BASE,job_files,parse_manifest,validate
from tools.plan import jobs
sys.path.insert(0,str(BASE/'E8c'))
import wire
from verify_wire import independent_read,verify_heads
from frozen import interval_bound
from fractions import Fraction as F

class PacketTests(TestCase):
    def test_bits_and_offsets(self):
        rng=np.random.default_rng(4141)
        for n,w in [(3,1),(5,1),(21,3),(21,4),(21,5)]:
            for b in range(17):
                a=rng.integers(0,2**b,size=(4,n,w),dtype=np.uint16)
                msg=wire.send(a,b)
                self.assertTrue(np.array_equal(a,wire.receive(msg,n,w,b)))
                size=8+(n*w*b+7)//8
                self.assertEqual(len(msg),4*size)
                for i in range(4):
                    self.assertEqual(independent_read(msg[i*size:(i+1)*size],n,w,b),a[i].tolist())
    def test_reject_bad_frames(self):
        msg=wire.send(np.array([[[0],[1],[1]]]),1)
        self.assertEqual(msg,b'GS\x01\x03\x01\x01\x00\x01\x60')
        for broken in (msg[:-1],msg+b'\x00',msg[:-1]+b'\x61',b'GZ'+msg[2:],msg+msg[:-1]+b'\x61'):
            with self.assertRaises(ValueError):wire.receive(broken,3,1,1)
        with self.assertRaises(ValueError):wire.send(np.array([[[2]]]),1)
        with self.assertRaises(ValueError):wire.receive(msg,1,3,1)
    def test_double(self):
        x=np.array([[[.125,-.125,-0.0,1.0]]])
        p=wire.send(x,64)
        self.assertEqual(p[8:],struct.pack('>4d',.125,-.125,-0.,1.))
        self.assertEqual(wire.receive(p,1,4,64).tobytes(),x.tobytes())
        with self.assertRaises(ValueError):wire.send(x*np.nan,64)
    def test_21_depth_caps(self):
        verify_heads()
    def test_quantization_bound(self):
        self.assertEqual(interval_bound('1/2',64),F(1,101))
        self.assertLessEqual(interval_bound('1/2',7),F(1,100))
        self.assertGreater(interval_bound('1/2',6),F(1,100))
        self.assertEqual(interval_bound('0',1),F(1,101))

class RunnerTests(TestCase):
    def test_all_paths_and_modes(self):
        for calibration,pilot in [(True,False),(False,False),(False,True)]:
            plan=jobs(pilot,calibration)
            reg={h.name:h for h in plan}
            self.assertEqual('Server10_A' in reg,not calibration)
            self.assertEqual(sum(j.gpu for j in plan),int(pilot))
            self.assertIn('E8c_audit',reg)
            self.assertIn('C1_replay',reg)
            self.assertIn('C2_extra_replay',reg['C2_A'].after)
            owned=[p for j in plan for p in j.outputs]
            self.assertEqual(len(owned),len(set(owned)))
            for j in plan:
                cwd=BASE/('C2' if j.cwd.startswith('@') else j.cwd)
                if j.argv[0].endswith('.py'):self.assertTrue((cwd/j.argv[0]).is_file())
    def test_read_only_protocols(self):
        sets=json.loads((BASE/'C2/protocol_locks.json').read_text())
        for i,folder in enumerate(('C2/protocols','panel10')):
            d=BASE/folder
            self.assertEqual({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in d.glob('*.json')},sets[i])
            for p in d.glob('*.json'):
                s=json.loads(p.read_text())['seeds']
                self.assertEqual(s,[82021,82022,82023] if not i else list(range(93101,93111)))
        def normalized(path):
            v=json.loads(path.read_text())
            for k in ('id','seeds','scope'):v.pop(k,None)
            if path.stem=='B':
                for k in ('validation_seed','test_seed'):v['b2'].pop(k)
            return v
        for p in (BASE/'panel10').glob('*.json'):
            self.assertEqual(normalized(p),normalized(BASE/'C2/protocols'/p.name))
    def test_integrity(self):
        j=next(k for k in jobs() if k.name=='E8a')
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'logs').mkdir()
            logs=['logs/E8a.1.json','logs/E8a.1.stderr.log']
            for p in logs:(root/p).write_text('test')
            rec=dict(outputs=[],status='passed',argv=list(j.argv),cwd=j.cwd,logs=logs,files=job_files(root,j,logs))
            validate(root,j,rec)
            (root/logs[0]).write_text('changed')
            with self.assertRaises(RuntimeError):validate(root,j,rec)
        for p in ('/outside','a/../b','../file','a\\b'):
            with self.assertRaises(RuntimeError):parse_manifest('0'*64+'  '+p)
    def test_pilot_registry(self):
        from tools.pilot_grid import cases
        all_cases=[job for _,group in cases() for job in group]
        self.assertEqual(len({x[-1] for x in all_cases}),336)
