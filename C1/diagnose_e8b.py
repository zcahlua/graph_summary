"""Post-calibration positive controls. Does not edit or select C1 results."""
import argparse
import json
from pathlib import Path
from itertools import permutations
from random import Random

import torch
import torch.nn.functional as fn

import a3_box as base
import e8b_b as B
from e8b_data import load, mixed, generator, read_arrays, restore, signature
from e8b_exact import affine_bound, check, message_bound
from e8b_run import settings
from verify_run import verify_manifest


@torch.no_grad()
def construct(a):
    """Compile distinct integer local signatures into one-hot hidden states.

    An integer threshold step uses two consecutive ReLU hinges, so m observed
    signatures need only 2(m-1) hidden units. No supplied labels at inference.
    """
    net=base.StructuralGNN()
    rng=Random(1227)
    x=a.new_ones(len(a),1)
    sizes=[]
    for layer in net.layers:
        first,_,second=layer
        design=torch.cat((x,a@x),dim=1)
        signatures,inverse=design.unique(dim=0,return_inverse=True)
        m=len(signatures)
        check(2*(m-1)<=len(first.bias),'insufficient hinges')
        for _ in range(1000):
            w=torch.tensor([rng.randint(-512,512) for _ in range(design.shape[1])],dtype=base.DT)
            keys=signatures@w
            if keys.unique().numel()==m:
                break
        else:
            raise ValueError('projection collision')
        order=keys.argsort().tolist()
        for p in layer.parameters():
            p.zero_()
        second.bias[order[0]]=1
        for j in range(m-1):
            before,after=order[j],order[j+1]
            threshold=keys[after]
            first.weight[2*j]=w
            first.weight[2*j+1]=w
            first.bias[2*j]=1-threshold
            first.bias[2*j+1]=-threshold
            second.weight[after,2*j]=second.weight[before,2*j+1]=1
            second.weight[after,2*j+1]=second.weight[before,2*j]=-1
        x=layer(design)
        check(torch.equal(x,fn.one_hot(inverse,32).to(base.DT)),'not exact lookup')
        sizes.append(m)
    check(sizes==[4,12,17],'view counts')
    return net,x.argmax(1),sizes


@torch.no_grad()
def constructive_check(a,reference):
    net,idx,sizes=construct(a)
    net.head.bias.zero_()
    successes=0
    cases=[]
    for record in reference['transfer']['rows']:
        roles=list(map(int,record['roles']))
        cases.append(roles)
        swapped=roles.copy()
        swapped[0],swapped[9]=swapped[9],swapped[0]
        cases.append(swapped)
    for t in cases:
        net.head.weight.zero_()
        for v,k in enumerate(t):
            net.head.weight[k,int(idx[v])]=1.
        result=base.evaluate('gnn',a,net,None)
        check(result['valid'] and result['roles']==t,'constructed head mismatch')
        successes+=int(result['by_task']['H3']['budget_feasible'])
    check(successes==4,'wrong number of Y3 successes')
    return dict(layers=sizes,hinges=[2*(n-1) for n in sizes],exactly_reproduced=len(cases),
                valid_for_Y3=successes,permutations_each=16)


def explicit_labels(a,seed):
    torch.manual_seed(seed)
    net=base.StructuralGNN()
    target=torch.tensor(B.controls()['plus'])
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    start=None
    for i in range(600):
        opt.zero_grad(set_to_none=True)
        loss=fn.cross_entropy(net(a),target)
        if i==0:
            start=loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    net.eval()
    info=base.evaluate('gnn',a,net,None)
    check(info['valid'],'label control inconsistent')
    return dict(seed=seed,correct=int((torch.tensor(info['roles'])==target).sum()),
                start=start,end=fn.cross_entropy(net(a),target).item(),
                feasible=info['by_task']['H3']['budget_feasible'],roles=info['roles'])


@torch.no_grad()
def existing_head(a,out,record,reference):
    seed=record['seed']
    arm=record['arm']
    model=base.Lookup(a) if arm=='A3_lookup' else base.StructuralGNN()
    arrays=read_arrays(out/'weights'/(record['id']+'.npz'))
    restore(model,arrays,'head.')
    logits=model(a)
    check(logits.argmax(1).tolist()==record['roles'],'wrong frozen roles')
    grouped,idx=logits.unique(dim=0,return_inverse=True)
    prob=grouped.softmax(1)
    edges=(a@a@a>0).triu(1).nonzero().tolist()
    expected=sum(1-float(prob[idx[u]]@prob[idx[v]]) if idx[u]!=idx[v] else 0. for u,v in edges)
    # Under the actual ST sampler group identical logits once. Distinct groups
    # draw independently. Temperature does not change the noisy hard argmax.
    assignments=set()
    group_ids=idx.tolist()
    for row in reference['successes']:
        t=list(map(int,row['roles']))
        if len(set(zip(group_ids,t)))!=len(grouped):
            continue
        unique=[t[group_ids.index(i)] for i in range(len(grouped))]
        for renaming in permutations(range(5)):
            assignments.add(tuple(renaming[k] for k in unique))
    log_prob=None
    if assignments:
        alt=torch.tensor(sorted(assignments))
        logp=grouped.log_softmax(1)
        terms=logp[torch.arange(len(grouped)),alt].sum(1)
        log_prob=float(torch.logsumexp(terms,0)/torch.log(torch.tensor(10.,dtype=base.DT)))
    return dict(seed=seed,arm=arm,distinct_logits=len(grouped),argmax_roles=record['used'],
                clean_separated=record['by_task']['H3']['separated'],
                mean_separated_if_resampled=expected,feasible_labelings=len(assignments),
                log10_feasible_probability_if_resampled=log_prob)


@torch.no_grad()
def embed_relu(D,b,t,m,z):
    d=D.shape[-1]
    reader=B.Reader(d,16,0)
    for param in reader.parameters():
        param.zero_()
    I=torch.eye(d,dtype=base.DT)
    reader.w[:,:d]=I
    reader.w[:,d:2*d]=-I
    reader.v[:,:,:d]=D
    reader.v[:,:,d:2*d]=-D
    reader.c.copy_(b)
    actual=reader(z,t,m)
    ref=B.receive(D,b,t,m,z)
    gap=float((actual-ref).abs().max())
    check(gap<1e-11,'paired ReLU embedding differs from affine predictor')
    return actual,gap


def fit_ols_on_messages(m,z,y):
    """All nodes use one role. Only public M, actual Z and task labels enter."""
    X=(m@z).reshape(-1,z.shape[-1])
    design=torch.cat((X,torch.ones(len(X),1,dtype=base.DT)),dim=1)
    target=((y-1.02)/.02).reshape(-1,5)
    fitted=torch.linalg.lstsq(design,target,driver='gelsd')
    check(fitted.rank.item()==z.shape[-1]+1,'inactive-column or rank error')
    W=fitted.solution[:-1].T.unsqueeze(0).repeat(5,1,1)
    b=fitted.solution[-1].repeat(5,1)
    return W,b


@torch.no_grad()
def reader_controls(out,config):
    u=read_arrays(out/'inputs.npz')['test']
    diffs=[]
    ols=[]
    for p in sorted((out/'B').glob('*.json')):
        row=load(p)
        w=read_arrays(out/'weights'/(p.stem+'.npz'))
        z=read_arrays(out/'messages'/(p.stem+'.npz'))['test']
        check(signature(z)==row['panels']['test']['message_sha256'],'message changed')
        t=torch.tensor(row['roles'])
        m=B.task(row['s'])
        _,D,b=message_bound(row['s'],row['roles'],w['E'].tolist())
        pred,gap=embed_relu(torch.from_numpy(D),torch.from_numpy(b),t,m,z)
        target=1.02+.02*(m@u)
        err=float(((pred-target).abs()/target).amax())*100
        check(abs(err-row['panels']['test']['readers']['analytic']['max_percent'])<1e-9,
              'analytic arm mismatch')
        diffs.append(gap)
        if row['width']!=5:
            continue
        check(len(set(row['roles']))==1,'expected shared roles')
        utr=mixed(generator(70_000_000+row['seed']),config['b']['batch'])
        ztr=B.encode(w['E'],t,utr)
        W,bias=fit_ols_on_messages(m,ztr,1.02+.02*(m@utr))
        pred,gap=embed_relu(W,bias,t,m,z)
        value=affine_bound(row['s'],row['roles'],w['E'].tolist(),W.tolist(),bias.tolist())
        ols.append(dict(id=row['id'],full_domain_percent=value['percent'],
                        test_relu_percent=100*float(((pred-target).abs()/target).amax()),
                        passes=value['passes'],relu_gap=gap))
    check(len(ols)==6 and len(diffs)==48,'missing units')
    return dict(paired_relu_embeddings=len(diffs),max_prediction_discrepancy=max(diffs),ols=ols)


def run(out):
    config=settings()
    verify_manifest(out)
    ref=load(Path(__file__).parent/'checks/structure.json')
    a=base.tree()
    return dict(post_hoc=True,source='unchanged c1 weights and data',
                capacity=constructive_check(a,ref),
                with_explicit_role_labels=[explicit_labels(a,s) for s in config['seeds']],
                frozen_heads=[existing_head(a,out,load(f),ref) for f in sorted((out/'A').glob('*.json'))],
                readers=reader_controls(out,config))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    print(json.dumps(run(parser.parse_args().directory),indent=2,allow_nan=False))
