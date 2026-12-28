import sys
from pathlib import Path
from itertools import product
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import b2_diagnostic as d
import b2
import support as u

class TestProduct(unittest.TestCase):
    def test_direct_product(self):
        # Tiny two-node protocol. Check all 3^2 mixtures of the batch.
        x=torch.rand(3,2,5,dtype=u.DT,generator=u.data.generator(72))*2-1
        y=torch.randn(3,2,5,dtype=u.DT,generator=u.data.generator(90))
        m=torch.tensor([[0.5,0.5],[.25,.75]],dtype=u.DT)
        for eta in (.009,.01):
            direct=d.cartesian(y,x,m,eta)
            full=lambda v: torch.stack([torch.stack([v[i,0],v[j,1]]) for i,j in product(range(3),repeat=2)])
            all_cases=b2.sample_loss(1.02+.02*(m@full(y)),1.02+.02*(m@full(x)),eta)
            self.assertAlmostEqual(direct.item(),all_cases.item(),places=10)
