"""Independent and negative controls for the seven-step E8b protocol."""
import tempfile
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from unittest import TestCase, mock

import numpy as np
import torch
from torch.nn import functional as fn

import a3_box as base
import e8b_a as A
import e8b_b as B
import e8b_data as data
import e8b_exact as exact
import e8b_report as report
import audit_calibration as independent
import diagnose_e8b as ctrl
import e8b_run as run
import verify_e8b as checks


class Protocol(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=run.settings()
        cls.a=base.tree()
        cls.t=B.controls()['plus']
        cls.m=B.task(3)

    def test_locked_design(self):
        a,b=run.design(self.cfg)
        self.assertEqual((len(a),len(b)),(15,48))
        self.assertEqual(sum(not x['projection'] for x in b),39)
        self.assertEqual({x['a_id'] for x in b if x['a_id']},{x['id'] for x in a})
        r={'id':'x','status':'valid','seed':2,'roles':[0]*21,'codec':42,'width':5}
        self.assertEqual(set(run.freeze(r)),{'id','seed','status','roles'})
        r['status']='invalid'
        self.assertNotIn('roles',run.freeze(r))
        self.assertIsNone(report.ratio(0,0)['fraction'])
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileExistsError):
                run.main(Path(d))

    def test_panels_are_disjoint(self):
        a,b=[data.panel(self.cfg['panels'],s) for s in ('validation','test')]
        self.assertEqual((len(a[0]),len(b[0])),(256,1444))
        self.assertEqual(len(set(b[1])),6)
        union=torch.cat((a[0],b[0]))
        self.assertEqual(union.shape,(1700,21,5))
        self.assertTrue(union.abs().max()<=1)
        self.assertEqual(len(union.unique(dim=0)),1700)

    def test_collision_rule(self):
        z=torch.tensor([[0.],[-0.],[1e-14]],dtype=base.DT)
        y=torch.tensor([1.,1.04,1.1],dtype=base.DT).reshape(3,1,1)
        c=data.message_groups(z,y)
        self.assertEqual((c['messages'],c['largest_group']),(2,2))
        self.assertAlmostEqual(c['best_common_percent'],100/51,places=12)
        self.assertTrue(data.message_groups(z[[0,2]],y[[0,2]])['degenerate'])

    def test_task_arm_has_no_structural_oracle(self):
        cfg={**self.cfg['a'],'steps':3}
        with mock.patch.object(base,'views',side_effect=AssertionError('c3')), \
             mock.patch.object(base,'structural_score',side_effect=AssertionError('scores')), \
             mock.patch.object(A,'supervised_edges',side_effect=AssertionError('edges')), \
             mock.patch.object(A,'templates',side_effect=AssertionError('templates')):
            for arm in ('A3_box','A3_sample'):
                A.fit(arm,self.a,21,cfg)
        for method,arm in [('gnn','A3_box'),('lookup','A3_lookup')]:
            ref,c,_=base.fit(method,self.a,23,3)
            net,d,_=A.fit(arm,self.a,23,cfg)
            for u,v in zip([*ref.parameters(),*c.parameters()],[*net.parameters(),*d.parameters()]):
                self.assertTrue(torch.equal(u,v))

    def test_hard_sample_equivalent_to_deployed_path(self):
        u=data.mixed(data.generator(50),64)
        t=torch.tensor(self.t)
        g=fn.one_hot(t,5).to(base.DT)
        codec=base.Codecs(40)
        value=A.sampled_task(g,codec,self.m,u)
        y=1.02+.02*(self.m@u)
        pred=codec.predict(self.m,t,1.02+.02*u)
        self.assertAlmostEqual(value.item(),A.sample_loss(pred,y).item(),places=11)
        self.assertLessEqual(value.item(),codec.loss(self.m,g).item()+1e-12)

    def test_three_objectives(self):
        edges=A.supervised_edges(self.a)
        for name,n in [('plus',0),('swap',6),('leaf',1),('shared',53)]:
            t=B.controls()[name]
            z=fn.one_hot(torch.tensor(t),5).to(base.DT)
            self.assertEqual(A.structural_loss(z,edges,'A1').item(),float(name=='shared'))
            self.assertEqual(A.structural_loss(z,edges,'A2').item(),n/53)
        check=checks.audit_st()
        self.assertLess(check['softmax_pullback_abs_error'],1e-12)
        self.assertEqual(check['conditional_moves']['A1']['moves'],476)

    def test_smooth_codec_gradient(self):
        g=fn.one_hot(torch.tensor(self.t),5).to(base.DT)
        codec=base.Codecs(716)
        # Break sign ties deliberately for a differentiable local check.
        with torch.no_grad():
            codec.b.copy_(torch.randn(5,5,generator=data.generator(919),dtype=base.DT)*.034)
        params=tuple(codec.parameters())
        grad=torch.autograd.grad(codec.loss(self.m,g),params)
        for p,dp in zip(params,grad):
            direction=torch.randn(p.shape,generator=data.generator(910),dtype=base.DT)
            direction/=direction.norm()
            with torch.no_grad():
                orig=p.clone()
                p.copy_(orig+1.e-6*direction)
                a=codec.loss(self.m,g)
                p.copy_(orig-1.e-6*direction)
                b=codec.loss(self.m,g)
                p.copy_(orig)
            self.assertAlmostEqual(float((dp*direction).sum()),float((a-b)/2e-6),places=7)

    def test_rank_and_kernel_bounds(self):
        for d in (3,4,5):
            eye=np.eye(5)[:d]
            rank,r,q,lam=exact.local_message(eye)
            self.assertEqual(rank,d)
            self.assertEqual(r,[0]*d+[1]*(5-d))
            self.assertEqual(exact.local_message(np.zeros_like(eye))[:2],(0,[1]*5))
        # A genuinely mixed coordinate and a dependent row. Recover the tight
        # kernel radius 1/2, not a binary coordinate-omission count.
        e=[[2,1,0,0,0],[0,0,1,0,0],[4,2,0,0,0]]
        rank,r,q,lam=exact.local_message(e)
        self.assertEqual((rank,r),(2,[F(1,2),1,0,1,1]))
        self.assertEqual(exact.local_message(e[::-1])[1],r)

    def test_message_matching_witnesses(self):
        for d in (3,4,5):
            E=base.Codecs(32,d).E.tolist()
            m,D,b=exact.message_bound(3,self.t,E)
            k=m['coordinate']
            for i in range(5):
                q=list(map(F,m['kernel'][i]))
                lo,hi=[-z for z in q],q.copy()
                lo[k],hi[k]=F(-1),-1+2*q[k]
                for e in exact.rational2(E[i]):
                    self.assertEqual(exact.dot(e,lo),exact.dot(e,hi))
            val=exact.affine_bound(3,self.t,E,D,b)
            self.assertAlmostEqual(m['percent'],val['percent'],places=9)
            if d==5:
                self.assertEqual(m['exact'],'0')

    def test_exact_maximum_vs_all_signs(self):
        rng=np.random.default_rng(981)
        for d in (3,4,5):
            E=rng.normal(size=(5,d,5))
            D=rng.normal(size=(5,5,d))
            b=rng.normal(size=(5,5))
            exact_worst=exact.affine_bound(3,self.t,E,D,b)
            # Independent exhaustive 32 sign vectors; no slope sorting.
            w,den=exact.masses(3,self.t)
            w=w/den
            R=D@E-np.eye(5)
            best=0.
            for j,s in product(range(5),(-1,1)):
                signs=np.asarray(list(product((-1,1),repeat=5)))
                v=R[:,j,j]
                others=np.delete(R[:,j],j,axis=1)
                numerator=(np.abs(others).sum(1)+s*b[:,j]+s*v*signs)@w.T
                maximum=(numerator/(51+signs@w.T)).max()
                best=max(best,maximum)
            self.assertAlmostEqual(best*100,exact_worst['percent'],places=11)

    def test_fixed_controls_and_mixed_thresholds(self):
        expected={1:('1/101','3/203','1/101','1/51'),
                  3:('1/101','1/61','7/607','1/51')}
        for s in (1,3):
            for t,ratio in zip(B.controls().values(),expected[s]):
                self.assertEqual(exact.role_bound(s,t,3)['exact'],ratio)
        for target in (self.t,B.controls()['shared']):
            for d in (3,4,5):
                c=base.Codecs(78,d)
                E,D,b=[v.detach().numpy() for v in (c.E,c.D,c.b)]
                for s in (1,3):
                    val=exact.affine_bound(s,target,E,D,b)
                    ref=base.exact_certificate(self.a,target,c,s)
                    self.assertEqual(ref['passes'],val['passes'])
                    gate=fn.one_hot(torch.tensor(target),5).to(base.DT)
                    bound=c.bounds(B.task(s),gate).amax().item()
                    self.assertAlmostEqual(ref['max_signed_excess'],bound,places=11)

    def test_two_freezes_and_tampering(self):
        cfg={**self.cfg['b'],'fit_steps':2,'read_steps':2}
        panels={'test':(data.mixed(data.generator(88),32),['test']*32)}
        r,state,msg=B.run(3,3,self.t,33,cfg,panels)
        row={**r,'s':3,'width':3,'seed':33}
        for k,v in B.replay(row,state,msg,panels,cfg).items():
            self.assertEqual(v,r[k])
        self.assertEqual(r['parameters'],{'codec':175,'affine':100,'neural':745})
        msg['test'][0,0,2]+=1e-12
        with self.assertRaisesRegex(ValueError,'message mismatch'):
            B.replay(row,state,msg,panels,cfg)

    def test_stage_b_has_no_warm_start_or_head_training(self):
        cfg={**self.cfg['b'],'fit_steps':2,'read_steps':2}
        with mock.patch.object(base,'StructuralGNN',side_effect=AssertionError('A path')), \
             mock.patch.object(A,'fit',side_effect=AssertionError('A optimizer')):
            (e,d,b),_=B.retrain(self.m,torch.tensor(self.t),3,20,cfg)
            h=data.signature(e)
            B.fit_readers(e,torch.tensor(self.t),self.m,20,cfg)
            self.assertEqual(h,data.signature(e))
            self.assertFalse(torch.equal(e,base.Codecs(10_000_000+20).E))
        self.assertFalse(e.requires_grad)

    def test_exact_relu_compiler_and_label_capacity(self):
        model,idx,sizes=ctrl.construct(self.a)
        self.assertEqual(sizes,[4,12,17])
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.zero_()
            for pos,val in enumerate(self.t):
                model.head.weight[val,int(idx[pos])]=1.
        self.assertEqual(model(self.a).argmax(1).tolist(),list(self.t))

    def test_independent_certificate_rejects_bad_row(self):
        E,D,b=B.project(3)
        net=B.readers(3,531,self.cfg['b'])
        cert,_,_=B.certificates(3,torch.tensor(self.t),E,D,b,net)
        weights={'E':E.numpy(),'D':D.numpy(),'b':b.numpy(),
                 'affine.w':net['affine'].w.detach().numpy(),
                 'affine.b':net['affine'].b.detach().numpy()}
        r={'roles':self.t,'certificate':cert,'width':3}
        independent.certify(r,weights,*independent.aggregation(3))
        cert['message']['kernel'][0][0]='2'
        with self.assertRaisesRegex(ValueError,'kernel'):
            independent.certify(r,weights,*independent.aggregation(3))
