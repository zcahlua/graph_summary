"""Small fixed-graph Y3 experiment. No target roles, conflict edges or structural
scores are passed to fit(). GNN and precomputed-view lookup are separate arms.
Requires PyTorch. All computations use CPU float64. No model download.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as fn

DT = torch.float64
K = 5
LABELS = ('gnn', 'lookup')


def tree():
    edges = [(i, i+1) for i in range(9)]
    n = 10
    for v, d in enumerate(map(int, '2343424232')):
        for _ in range(d - 2 + int(v in (0, 9))):
            edges.append((v, n))
            n += 1
    a = torch.zeros((n, n), dtype=DT)
    for u,v in edges:
        a[u,v] = a[v,u] = 1.
    return a


def operator(a):
    p = a / a.sum(1, keepdim=True)
    return (torch.eye(len(a), dtype=DT) + p @ p @ p) / 2


def views(a):
    """For the separate lookup reference and post-training checks ONLY."""
    prev = [0]*len(a)
    neighbors = [r.nonzero().flatten().tolist() for r in a]
    for _ in range(3):
        ids = {}
        keys = [(prev[v], tuple(sorted(prev[i] for i in nbr))) for v,nbr in enumerate(neighbors)]
        prev = [ids.setdefault(key, len(ids)) for key in keys]
    return torch.tensor(prev, dtype=torch.long)


class RowLinear(nn.Linear):
    def forward(self, x):
        # BLAS may reduce identical rows in different orders near a tile edge.
        # Exact equality matters when sampling tied Gumbel noise.
        return (x[:,None,:]*self.weight[None,:,:]).sum(-1)+self.bias


class StructuralGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(RowLinear(dim,32), nn.ReLU(), RowLinear(32,32))
            for dim in [2,64,64]])
        self.head = RowLinear(32,K)
        self.to(DT)

    def forward(self,a):
        x = a.new_ones(len(a),1)
        for layer in self.layers:
            # A sum with a canonical summation order for each local channel.
            terms = a[:,:,None]*x[None,:,:]
            pooled = terms.transpose(1,2).sort(dim=-1).values.contiguous().sum(-1)
            x = layer(torch.cat((x,pooled), dim=1))
        return self.head(x)


class Lookup(nn.Module):
    def __init__(self,a):
        super().__init__()
        self.register_buffer('index',views(a))
        self.logits = nn.Parameter(.05*torch.randn(int(self.index.max())+1,K,dtype=DT))

    def forward(self,a):
        return self.logits[self.index]


def hard_gate(logits, tau, generator):
    """Straight-through Gumbel, tied only for exactly identical logit vectors.
    No WL IDs. Noise correlation is an explicit training choice. At evaluation
    use plain argmax. Temperature changes the surrogate, not the hard draw.
    """
    unique, inverse = torch.unique(logits.detach(), dim=0, return_inverse=True)
    noise = -torch.empty_like(unique).exponential_(generator=generator).log()
    noisy = logits + noise[inverse]
    soft = (noisy/tau).softmax(-1)
    hard = fn.one_hot(noisy.argmax(-1),K).to(DT)
    return hard + (soft - soft.detach())


class Codecs(nn.Module):
    def __init__(self,seed,width=3):
        super().__init__()
        if width not in (3,4,5):
            raise ValueError('expected width 3, 4 or 5')
        gen = torch.Generator().manual_seed(seed)
        q = torch.linalg.qr(torch.randn(K,5,width,generator=gen,dtype=DT)).Q
        self.E = nn.Parameter(q.transpose(1,2).contiguous().clone())
        self.D = nn.Parameter(q.clone())
        self.b = nn.Parameter(torch.zeros(K,5,dtype=DT))

    def bounds(self, m, gate):
        # U in [-1,1]^(21x5); x=1.02+.02 U. Reconstruct 1.02+.02(DE U+b).
        # Max over U of sigma*(yhat-y)/.01 - y, separately per output/sign.
        # Take row norms BEFORE gate selection. Hard forward is exact.
        # The soft backward differentiates a weighted sum of per-role bounds.
        eye = torch.eye(5,dtype=DT)
        residual = self.D @ self.E - eye
        weights = m @ gate
        branches = []
        for s in (-1,1):
            d = 2*s*self.b + (2*s*residual-.02*eye).abs().sum(-1)
            branches.append(weights @ d - 1.02)
        return torch.stack(branches).amax(0)

    def loss(self, m, gate):
        r = self.bounds(m,gate).relu().square()
        return (r.mean()+r.amax())/2

    def predict(self,m,roles,x):
        # Independent deployment path. Only the d coordinates of z cross.
        u = (x-1.02)/.02
        z = torch.einsum('vij,...vj->...vi',self.E[roles],u)
        rec = torch.einsum('vij,...vj->...vi',self.D[roles],z)+self.b[roles]
        return m @ (1.02+.02*rec)


def exact_certificate(a,t,codec,steps=3):
    """Evaluate hard head with exact dyadic stored parameters, rational public
    constants and real arithmetic. This is not a hardware roundoff guarantee."""
    if steps not in (1,3):
        raise ValueError('unsupported operator')
    E,D,b = [p.detach().tolist() for p in (codec.E,codec.D,codec.b)]
    h = [[j for j,v in enumerate(r) if v] for r in a.tolist()]
    weights = []
    for v in range(len(h)):
        row = [F(int(i==v)) for i in range(len(h))]
        for _ in range(steps):
            row = [sum((row[i]/len(h[i]) for i in ns),F(0)) for ns in h]
        weights.append([(p+int(i==v))/2 for i,p in enumerate(row)])
    best = None
    for sign in [-1,1]:
        for j in range(5):
            d = []
            for k in range(K):
                z = 2*sign*F(b[k][j])
                for q in range(5):
                    x = sum(F(D[k][j][i])*F(E[k][i][q]) for i in range(len(E[k])))-int(j==q)
                    z += abs(2*sign*x-F(int(j==q),50))
                d.append(z)
            for v,w in enumerate(weights):
                score=sum(p*d[k] for p,k in zip(w,t))-F(51,50)
                if best is None or score>best[0]:
                    best=(score,v,j,sign)
    score,v,j,s=best
    return dict(passes=score<=0, max_signed_excess=float(score), exact=str(score),
                worst_row=v, coordinate=j, sign=s)


def structural_score(a,t):
    """Independent, post-freeze structural score. One edge per unordered pair."""
    if len(t)!=len(a) or any(type(k)!=int or not 0<=k<K for k in t):
        raise ValueError('invalid role vector')
    c=views(a).tolist()
    cons=len(set(zip(c,t)))==len(set(c))
    dist3=(a@a@a)>0
    pair=list(combinations(range(len(a)),2))
    h3=[(i,j) for i,j in pair if dist3[i,j]]
    deg=a.sum(1)
    graphs={'H':[e for e in h3 if max(deg[e[0]],deg[e[1]])>1],
            'H1':[(i,j) for i,j in pair if a[i,j]],'H3':h3}
    scores={}
    for name,edges in graphs.items():
        q={tuple(sorted((t[i],t[j]))) for i,j in edges}
        mono=sum(t[i]==t[j] for i,j in edges)
        tri=any(set(combinations(z,2))<=q for z in combinations(range(K),3))
        info=dict(pairs=len(edges), separated=len(edges)-mono, quotient=sorted(q),
                  loops=bool(mono), triangle=tri, budget_feasible=not mono and not tri)
        if name!='H':
            info['width']=5 if mono else 4 if tri else 3
            info['excess_over_B3']=info['width']-3
            info['assignment_gap_L3K5']=info['width']-3
        scores[name]=info
    return dict(roles=t,used=len(set(t)),view_consistent=cons,by_task=scores)


def fit(kind,a,seed,steps):
    """Optimization sees only the public tree and known task. No scoring callbacks."""
    if kind not in LABELS or steps<1:
        raise ValueError('unknown arm or invalid step budget')
    torch.manual_seed(seed)
    model = StructuralGNN() if kind=='gnn' else Lookup(a)
    codec = Codecs(10_000_000+seed)
    noise = torch.Generator().manual_seed(20_000_000+seed)
    opt = torch.optim.Adam([dict(params=model.parameters(),lr=.001),
                            dict(params=codec.parameters(),lr=.003)])
    m = operator(a)
    trace=[]
    for i in range(steps):
        tau = 1.5*(.3/1.5)**(i/max(1,steps-1))
        opt.zero_grad(set_to_none=True)
        logits=model(a)
        gates=hard_gate(logits,tau,noise)
        loss=codec.loss(m,gates)
        loss.backward()
        norm=nn.utils.clip_grad_norm_([*model.parameters(),*codec.parameters()],1.,error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite task loss')
        if i in (0,steps-1) or (i+1)%100==0:
            trace.append(dict(step=i+1,tau=tau,pre_update_sampled_loss=loss.item(),
                              pre_clip_grad_norm=norm.item(),sampled_roles=int(gates.argmax(1).unique().numel())))
        opt.step()
    return model.eval(),codec.eval(),trace


@torch.no_grad()
def evaluate(kind,a,model,codec):
    logits=model(a)
    if not torch.isfinite(logits).all():
        raise FloatingPointError('non-finite final logits')
    t=logits.argmax(1)
    # Relabeling the public graph must commute with the learned assignment.
    gen=torch.Generator().manual_seed(407)
    permutation_ok=True
    for _ in range(16):
        idx=torch.randperm(len(a),generator=gen)
        perm=a[idx][:,idx]
        if kind=='gnn':
            new_logits=model(perm)
            permutation_ok &= torch.equal(new_logits,logits[idx])
            other=new_logits.argmax(1)
        else:
            # Same table transported with view identities, never with node IDs.
            new=views(perm)
            old=model.index[idx]
            if len(set(zip(new.tolist(),old.tolist())))!=len(set(new.tolist())):
                permutation_ok=False
            if len(set(new.tolist()))!=len(set(old.tolist())):
                permutation_ok=False
            mapping=torch.empty_like(old)
            mapping[new]=old
            other=model.logits[mapping[new]].argmax(1)
        permutation_ok &= torch.equal(t[idx],other)
    g=fn.one_hot(t,K).to(DT)
    result=structural_score(a,t.tolist())
    gap=logits.topk(2,dim=1).values
    result.update(permutation_ok=permutation_ok,valid=permutation_ok and result['view_consistent'],
                  min_logit_gap=(gap[:,0]-gap[:,1]).min().item())
    if codec is None:
        return result
    cert=exact_certificate(a,t.tolist(),codec)
    score=codec.bounds(operator(a),g).max().item()
    if abs(score-cert['max_signed_excess'])>1e-9*(1+abs(score)):
        raise ArithmeticError('analytical vs exact arithmetic mismatch')
    if cert['passes'] and not result['by_task']['H3']['budget_feasible']:
        raise ArithmeticError('inconsistent feasibility and codec certificate')
    return {**result,
            'final_hard_box_loss':codec.loss(operator(a),g).item(),
            'temporary_affine_certificate':cert}


def write(path,data):
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write(chr(10))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--seeds',type=int,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True,help='new output directory')
    p.add_argument('--stage',choices=['smoke','exploratory'],required=True)
    args=p.parse_args()
    if args.steps<1 or len(set(args.seeds))!=len(args.seeds) or not all(0<=s<10_000_000 for s in args.seeds):
        p.error('positive steps and distinct seeds in [0, 10000000) required')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True,exist_ok=False)
    write(args.out/'config.json',dict(stage=args.stage,seeds=args.seeds,steps=args.steps,arms=LABELS,
          torch=str(torch.__version__),python=sys.version.split()[0],dtype='float64',device='cpu',
          selection='last deterministic argmax',gate='ST Gumbel, shared for identical logits',
          tau=[1.5,.3],lr=[.001,.003],optimizer='Adam',clip=1.,task='TA_Y3',L=3,K=5,B=3,rho=.01))
    rows=[]
    for s in args.seeds:
        for kind in LABELS:
            start=time.perf_counter()
            row=dict(seed=s,arm=kind,stage=args.stage)
            stem=kind+'_'+str(s)
            try:
                a=tree()
                model,codec,trace=fit(kind,a,s,args.steps)
                row.update(evaluate(kind,a,model,codec))
                row['role_parameters']=sum(z.numel() for z in model.parameters())
                row['codec_parameters']=sum(z.numel() for z in codec.parameters())
                torch.save({'model':model.state_dict(),'codec':codec.state_dict()},args.out/(stem+'.pt'))
                write(args.out/(stem+'_trace.json'),trace)
            except Exception as exc:
                traceback.print_exc()
                row.update(valid=False,error=repr(exc))
            row['seconds']=time.perf_counter()-start
            rows.append(row)
            write(args.out/(stem+'.json'),row)
    stats={}
    for kind in LABELS:
        valid=[r for r in rows if r['arm']==kind and r['valid']]
        heads=[r['by_task']['H3'] for r in valid]
        proper=[z for z in heads if not z['loops']]
        stats[kind]=dict(planned=len(args.seeds),valid=len(valid),invalid=len(args.seeds)-len(valid),
                        fully_separated=len(proper),failed_among_separated=sum(z['triangle'] for z in proper),
                        structure_pass=sum(z['budget_feasible'] for z in heads),
                        affine_pass=sum(r['temporary_affine_certificate']['passes'] for r in valid))
    pairs={k:0 for k in ('both','gnn_only','lookup_only','neither','invalid')}
    for u,v in zip(rows[::2],rows[1::2]):
        if not (u['valid'] and v['valid']):
            pairs['invalid']+=1
            continue
        good=[z['by_task']['H3']['budget_feasible'] for z in (u,v)]
        pairs[['neither','gnn_only','lookup_only','both'][int(good[0])+2*int(good[1])]]+=1
    summary=dict(stage=args.stage,arms=stats,paired_structure=pairs)
    write(args.out/'summary.json',summary)
    print(json.dumps(summary,indent=2))
    if pairs['invalid']:
        raise SystemExit(1)

if __name__=='__main__':
    main()
