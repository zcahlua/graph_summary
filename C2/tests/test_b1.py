import unittest
import sys
import tempfile
from pathlib import Path
from fractions import Fraction as F

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import support as u
import b1

class TestB1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=u.b_settings()
        cls.jobs=b1.design(cls.cfg)
    def test_heads(self):
        a=u.base.tree()
        v=[0]*21
        cs=[tuple(v)]
        for _ in range(3):
            v=tuple((v[i],tuple(sorted(v[j] for j in a[i].nonzero().flatten().tolist()))) for i in range(21))
            cs.append(v)
        def valid(t,L):return len(set(zip(cs[L],t)))==len(set(cs[L]))
        for s,name,L,Fwidth in [(3,'plus',3,3),(3,'four',3,4),(3,'degree',1,5),
                                (3,'two',2,4),(1,'two',2,3),(3,'swap',3,4)]:
            t=u.roles(s,name)
            self.assertTrue(valid(t,L))
            self.assertEqual(u.header(s,name)['structural_width'],Fwidth)
            if name=='four':
                self.assertEqual(len(set(t)),4)
                self.assertFalse(valid(t,2))
    def test_load_and_replay(self):
        cfg={**self.cfg['b1'],'reset_after':4,'record':[0,4,9],'steps':9}
        for job in [self.jobs[i] for i in (0,1,2,5,15)]:
            result,states=b1.fit(job,cfg)
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'x.pt'
                u.store_states(p,states)
                states=u.states_from(p)
                tail,s=b1.fit(job,cfg,states[4])
            self.assertTrue(u.identical(s[9],states[9]))
            self.assertEqual(result[-1],tail[-1])
            self.assertEqual(result[-1]['adam_steps'],5 if job['policy']=='restart' else 9)
    def test_floor(self):
        j=self.jobs[0]
        codec=b1.fresh(j)
        with torch.no_grad():
            for p,x in zip((codec.E,codec.D,codec.b),u.core.project(3)):
                p.copy_(x)
        info=b1.assess(j,codec,full=True)
        self.assertTrue(info['impl_pass'])
        self.assertEqual(F(info['certificate']['message']['exact']),F(1,101))
        bad=b1.assess(dict(j,head='swap'),codec)
        self.assertFalse(bad['role_pass'])
        self.assertGreater(bad['best_box_given_E'],0)
    def test_calendar(self):
        self.assertEqual(u.rate(.003,'cosine',0,4000),.003)
        self.assertAlmostEqual(u.rate(.003,'cosine',2000,4000),.0015)
        self.assertEqual(u.rate(.003,'restart',401,4000),.003)
        self.assertEqual(len(self.jobs),16*len(self.cfg['seeds']))
