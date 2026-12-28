import sys
import unittest
from unittest.mock import patch
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import heads
import support as u
import stage_a as a

class TestHeads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=heads.config()
        cls.graph=u.base.tree()
        cls.jobs=a.design(cls.cfg,u.read(u.ROOT/'checks/A_probe.json'))[:18]

    def test_probe_roundtrip(self):
        self.assertEqual(heads.probe(self.cfg),u.read(u.ROOT/"checks/A_probe.json"))

    def test_no_answers_in_box_and_sample(self):
        with patch.object(u.base,'views',side_effect=AssertionError('oracle views')), \
             patch.object(a.ref,'supervised_edges',side_effect=AssertionError('conflict graph')), \
             patch.object(a.ref,'templates',side_effect=AssertionError('templates')), \
             patch.object(u.base,'structural_score',side_effect=AssertionError('budget scoring')):
            for job in self.jobs:
                if job['method'] in ('box','sample') and 'table' not in job['model']:
                    a.fit(job,self.cfg,self.graph,until=2)

    def test_scale_and_symmetry(self):
        for seed in self.cfg['seeds']:
            model=heads.build('gnn',self.graph,seed)
            y=model(self.graph)
            self.assertLessEqual(float(y.detach().abs().max()),5.)
            p=torch.randperm(21,generator=u.data.generator(seed))
            self.assertTrue(torch.equal(y[p],model(self.graph[p][:,p])))
            idx=u.base.views(self.graph)
            for h in idx.unique():
                rows=y[idx==h]
                self.assertTrue(torch.equal(rows,rows[0].expand_as(rows)))
            gate=heads.gate(y,.3,.15,u.data.generator(seed))
            self.assertTrue(torch.equal(gate,torch.nn.functional.one_hot(gate.argmax(1),5).to(u.DT)))
            self.assertEqual(len(set(zip(idx.tolist(),gate.argmax(1).tolist()))),17)

    def test_replay_with_rng(self):
        for job in self.jobs:
            original,trace=a.fit(job,self.cfg,self.graph,until=5)
            part,_=a.fit(job,self.cfg,self.graph,until=2)
            tail,tr=a.fit(job,self.cfg,self.graph,saved=part[2],until=5)
            self.assertTrue(u.identical(original[5],tail[5]))
            self.assertTrue(torch.equal(trace[2:],tr))

    def test_surrogates(self):
        p=torch.full((21,5),.2,dtype=u.DT)
        self.assertAlmostEqual(heads.diversity_penalty(p).item(),1.)
        edges=a.ref.supervised_edges(self.graph)
        for name,count in [('plus',0),('swap',6),('leaf',1),('shared',53)]:
            z=torch.nn.functional.one_hot(torch.tensor(u.roles(3,name)),5).to(u.DT)
            v,coeff=a.family_cost(z,edges,'all')
            self.assertAlmostEqual(float(v),count/53)
            self.assertAlmostEqual(float(coeff.sum()),1.)
            val,w=a.family_cost(z,edges,'cycle')
            self.assertGreaterEqual(float(val),float(v))
            self.assertEqual(w.tolist(),[0.,1.,0.])
        # Temperature alone does not change any hard selection.
        x=torch.randn(21,5,generator=u.data.generator(1),dtype=u.DT)
        z=heads.gate(x,.2,1.,u.data.generator(145))
        self.assertTrue(torch.equal(z,heads.gate(x,2.,1.,u.data.generator(145))))
