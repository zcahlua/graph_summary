from pathlib import Path
import sys
import unittest
import tempfile
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import support as u
import b1
import transfer
import upper
import relu_exact
import frozen_encoder as frozen
import saturation_audit as sat


class TestLink(unittest.TestCase):
    def setUp(self):
        self.cfg=u.b_settings()

    def test_normalized_handoff(self):
        x=[1,2,3,1,4]
        y=[4,1,0,4,2]
        self.assertEqual(transfer.normalize(x),transfer.normalize(y))
        self.assertNotEqual(transfer.normalize(x),transfer.normalize([4,1,0,1,2]))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'h.json'
            u.save(p,dict(id='label',seed=3,roles=[1]*21,canonical=[0]*21,loss=0))
            with self.assertRaisesRegex(ValueError,'unexpected'):
                transfer.design(Path(d))

    def test_step_equivalence(self):
        cfg={**self.cfg['b1'],'steps':12,'record':[0,6,12]}
        j=b1.design(self.cfg)[0]
        clone=dict(roles=list(u.roles(3,'plus')),seed=j['seed'])
        run=transfer.retrain(clone,cfg)
        _,ref=b1.fit(j,cfg,score=False)
        for k in ['models','optimizers']:
            self.assertTrue(u.identical(run[12][k],ref[12][k]))
        self.assertTrue(u.identical(transfer.retrain(clone,cfg,saved=run[6])[12],run[12]))

    def test_counterfactual(self):
        heads=frozen.legal_assignments()
        n,d=u.exact.rational_operator(3)
        W=n@frozen.np.eye(5,dtype=frozen.np.int64)[heads]
        E=u.core.project(3)[0]
        self.assertEqual(frozen.check_bank(E,heads,(W,d))['feasible_assignments'],40)
        E[:]=E[0].clone()
        self.assertEqual(frozen.check_bank(E,heads,(W,d))['feasible_assignments'],0)
        self.assertEqual(sat.masks_and_cycles()['usable_supports'],1440)

    def test_upper_rejects_wrong_ratio(self):
        t=[0]*21
        E=torch.zeros(5,3,5,dtype=u.DT)
        net=u.core.Reader(3,16,24).eval()
        with torch.no_grad():
            for p in net.parameters():p.zero_()
        cert=relu_exact.max_error(3,t,E,net)
        upper.certify_relu(*u.exact.rational_operator(3),t,E,net,cert)
        for x in ('1/100','3/100'):
            with self.assertRaisesRegex(ArithmeticError,'tight upper bound'):
                upper.certify_relu(*u.exact.rational_operator(3),t,E,net,dict(cert,exact=x))
