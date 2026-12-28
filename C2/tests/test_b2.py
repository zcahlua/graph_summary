import sys
import unittest
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations,product
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import support as u
import b2
import relu_exact as rx


class B2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=u.b_settings()
        cls.b=cls.cfg['b2']
        cls.jobs=b2.design(cls.cfg)
        cls.m=u.core.task(3)

    def test_message_streams(self):
        job=self.jobs[1]
        E,t=b2.source(job,None)
        config={**self.b,'steps':8,'record':[0,4,8]}
        states,logs,h=b2.train(job,config,E,t,'decay')
        rest,_,_=b2.train(job,config,E,t,'decay',saved=states[4])
        self.assertTrue(u.identical(states[8],rest[8]))
        hashes=[]
        for recipe in ('flat','fast','margin'):
            other,_,code=b2.train(job,config,E,t,recipe)
            hashes.append(code)
            self.assertTrue(u.identical(states[0]['models'],other[0]['models']))
        self.assertEqual(len(set(hashes+[h])),1)
        z=b2.panels(self.b)
        self.assertEqual([len(x) for x,_ in z.values()],[256,2599])
        self.assertTrue(torch.equal(z['test'][0][-1155:],-z['test'][0][-2310:-1155]))

    def test_projection_bounds(self):
        for tag,expected in [('project_shared5','0'),('project_plus3','1/101'),
                            ('project_swap3','1/61'),('project_swap4','1/101'),('project_shared3','1/51')]:
            job=next(j for j in self.jobs if j['source']==tag)
            E,t=b2.source(job,None)
            z,_,_=u.exact.message_bound(3,t.tolist(),E.tolist())
            self.assertEqual(z['exact'],expected)
        self.assertEqual(sum(len(j['readers'])*len(j['recipes']) for j in self.jobs),39*len(self.cfg['seeds']))

    def test_interior_max(self):
        # f(u)=u + 1.5 * (1 - |u_0|) in coordinate 0. All corners
        # are exact, yet at the interior peak the relative error is 1.5/51.
        n=u.core.Reader(5,16,1)
        E=torch.eye(5,dtype=u.DT).repeat(5,1,1)
        I=E[0]
        with torch.no_grad():
            for p in n.parameters(): p.zero_()
            n.w[:,:5]=I; n.w[:,5:10]=-I
            n.v[:,:,:5]=I; n.v[:,:,5:10]=-I
            n.c[:,0]=1.5
            n.v[:,0,0]-=1.5; n.v[:,0,5]-=1.5
        res=rx.max_error(3,(0,)*21,E,n)
        self.assertEqual(F(res['exact']),F(1,34))
        self.assertEqual(res['input_by_role'][0][0],'0')
        self.assertFalse(res['passes'])

    def test_relu_implements_affine(self):
        for d in (3,4,5):
            c=u.base.Codecs(39,d)
            t=u.roles(3,'plus')
            n=u.core.Reader(d,16,1)
            with torch.no_grad():
                for p in n.parameters(): p.zero_()
                I=torch.eye(d,dtype=u.DT)
                n.w[:,:d]=I; n.w[:,d:2*d]=-I
                n.v[:,:,:d]=c.D; n.v[:,:,d:2*d]=-c.D
                n.c[:,2]=.03
            expected=u.exact.affine_bound(3,t,c.E.tolist(),c.D.tolist(),n.c.tolist())
            actual=rx.max_error(3,t,c.E,n)
            self.assertEqual(actual['exact'],expected['exact'])

    def test_independent_intersections(self):
        # Different path: enumerate all sets of five active constraints of
        # [cube faces + planes], solve directly using rational Gauss-Jordan.
        H=[(2,-3,1,0,1),(0,2,-1,5,2),(-1,1,0,0,0),(3,2,1,6,7)]
        b=[-2,1,0,3]
        A=H+list(map(tuple,np.eye(5,dtype=int).tolist()))*2
        rhs=[-v for v in b]+[-1]*5+[1]*5
        wanted=set()
        for comb in combinations(range(len(A)),5):
            inv=u.exact.inverse([[F(x) for x in A[i]] for i in comb])
            if inv is not None:
                values=tuple(u.exact.dot(row,[rhs[i] for i in comb]) for row in inv)
                if max(map(abs,values))<=1:
                    wanted.add(values)
        actual={tuple(F(x,d) for x in pt) for d,pt in rx.vertices(H,b,5)}
        self.assertEqual(wanted,actual)

    def test_constant_reader(self):
        E=torch.zeros(5,3,5,dtype=u.DT)
        n=u.core.Reader(3,16,7253)
        with torch.no_grad():
            for p in n.parameters():p.zero_()
        out=rx.max_error(3,(0,)*21,E,n)
        self.assertEqual(F(out['exact']),F(1,50))

    def test_relation_to_panel(self):
        job=self.jobs[1]
        E,t=b2.source(job,None)
        nets=b2.make_models(job,self.b)
        panels=b2.panels(self.b)
        z={k:u.core.encode(E,t,x) for k,(x,_) in panels.items()}
        s=b2.measured(nets['relu'],self.m,t,panels,z)
        r=b2.exact_reader(E,t,nets['relu'])
        self.assertLessEqual(s['test']['max_percent'],r['percent']+1e-10)
        self.assertEqual(s['test']['message_hash'],u.data.signature(z['test']))
