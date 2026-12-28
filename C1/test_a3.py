"""Isolated CPU tests. Run python -B -m unittest -v test_a3."""
from fractions import Fraction as F
from unittest import TestCase, mock
import torch
import torch.nn.functional as fn
import a3_box as mod
import verify_structure as ref


def projection(swapped=False, bias=0.0):
    codec=mod.Codecs(9)
    with torch.no_grad():
        for i in range(5):
            p={0:2,2:0}.get(i,i) if swapped else i
            omit={2*p%5,(2*p+1)%5}
            codec.E[i].copy_(torch.eye(5,dtype=mod.DT)[[j for j in range(5) if j not in omit]])
            codec.D[i].copy_(codec.E[i].T)
            codec.b[i].zero_()
            codec.b[i,sorted(omit)]=bias
    return codec


class CheckA3(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        self.a=mod.tree()
        self.m=mod.operator(self.a)
        self.plus=list(map(int,ref.PLUS))

    def test_graph_and_scores(self):
        g=ref.tree()
        self.assertEqual([set(r.nonzero().flatten().tolist()) for r in self.a],g)
        self.assertEqual(mod.views(self.a).unique().numel(),17)
        self.assertTrue(torch.allclose(self.m.sum(1),torch.ones(21,dtype=mod.DT)))
        for t,w in [(self.plus,3),(list(ref.swap_endpoints(tuple(self.plus))),4),([0]*21,5)]:
            s=mod.structural_score(self.a,t)
            self.assertTrue(s['view_consistent'])
            self.assertEqual([s['by_task'][h]['pairs'] for h in ['H','H1','H3']],[45,20,53])
            self.assertEqual(s['by_task']['H3']['width'],w)
        bad=self.plus.copy()
        bad[-1]=1
        self.assertFalse(mod.structural_score(self.a,bad)['view_consistent'])

    def test_box_against_explicit_extremizers(self):
        t=torch.tensor(self.plus)
        codec=mod.Codecs(131)
        with torch.no_grad():
            codec.b.normal_(0,.1)
            eye=torch.eye(5,dtype=mod.DT)
            residual=(codec.D@codec.E)[t]-eye
            preds=[]
            for s in [-1,1]:
                u=(2*s*residual-.02*eye).sign().transpose(0,1)
                x=1.02+.02*u
                y=self.m@x
                pred=codec.predict(self.m,t,x)
                excess=s*(pred-y)/.01-y
                preds.append(torch.stack([excess[j,:,j] for j in range(5)],dim=-1))
            actual=codec.bounds(self.m,fn.one_hot(t,5).to(mod.DT))
            self.assertTrue(torch.allclose(actual,torch.stack(preds).amax(0),atol=1e-12,rtol=0))
            exact=mod.exact_certificate(self.a,self.plus,codec)
            self.assertAlmostEqual(actual.max().item(),exact['max_signed_excess'],places=11)

    def test_projection_certificate(self):
        for b in [-1/101,0]:
            codec=projection(bias=b)
            result=mod.exact_certificate(self.a,self.plus,codec)
            self.assertTrue(result['passes'])
            self.assertAlmostEqual(result['max_signed_excess'],0. if b==0 else -1/101,places=11)
            bad=list(ref.swap_endpoints(tuple(self.plus)))
            self.assertFalse(mod.exact_certificate(self.a,bad,codec)['passes'])

    def test_counterexample(self):
        good=list(map(int,'010121232340110111134'))
        bad=good.copy()
        bad[11]=2
        codec=projection(swapped=True)
        for t,w,n in [(good,3,F(334799,645120)),(bad,4,F(18817,43008))]:
            score=mod.structural_score(self.a,t)
            self.assertTrue(score['view_consistent'])
            self.assertEqual(score['by_task']['H3']['width'],w)
            hard=fn.one_hot(torch.tensor(t),5).to(mod.DT)
            self.assertAlmostEqual(codec.loss(self.m,hard).item(),float(n),places=12)

    def test_hard_forward_and_surrogate(self):
        logits=mod.StructuralGNN()(self.a)
        gate=mod.hard_gate(logits,1.,torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(gate,fn.one_hot(gate.argmax(1),5).to(mod.DT)))
        c=mod.views(self.a)
        for i in c.unique():
            block=gate[c==i]
            self.assertTrue(torch.equal(block,block[0].expand_as(block)))
        loss=mod.Codecs(62).loss(self.m,gate)
        grad=torch.autograd.grad(loss,logits)[0]
        self.assertTrue(torch.isfinite(grad).all() and grad.norm()>0)
        self.assertTrue(torch.allclose(grad.sum(1),torch.zeros(21,dtype=mod.DT),atol=1e-12))

    def test_identical_view_logits_before_sampling(self):
        c=mod.views(self.a)
        for seed in range(12):
            torch.manual_seed(seed)
            gnn=mod.StructuralGNN()
            logits=gnn(self.a)
            perm=torch.randperm(21)
            self.assertTrue(torch.equal(logits[perm],gnn(self.a[perm][:,perm])))
            for i in c.unique():
                rows=logits[c==i]
                self.assertTrue(torch.equal(rows,rows[0].expand_as(rows)))

    def test_no_oracle_training_and_replay(self):
        with mock.patch.object(mod,'views',side_effect=AssertionError('unexpected view access')), \
             mock.patch.object(mod,'structural_score',side_effect=AssertionError('label access')):
            m,c,tr=mod.fit('gnn',self.a,17,2)
            m2,c2,tr2=mod.fit('gnn',self.a,17,2)
        self.assertEqual(tr,tr2)
        for a,b in zip([*m.parameters(),*c.parameters()],[*m2.parameters(),*c2.parameters()]):
            self.assertTrue(torch.equal(a,b))
        self.assertTrue(mod.evaluate('gnn',self.a,m,c)['valid'])
        self.assertEqual(sum(p.numel() for p in m.parameters()),7589)
        self.assertEqual(sum(p.numel() for p in c.parameters()),175)
        l,c,_=mod.fit('lookup',self.a,17,2)
        self.assertEqual(sum(p.numel() for p in l.parameters()),85)
        self.assertTrue(mod.evaluate('lookup',self.a,l,c)['valid'])
