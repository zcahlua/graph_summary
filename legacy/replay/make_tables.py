"""Build the manuscript's pilot tables with Python + NumPy. All values are percentages."""
from pathlib import Path
import argparse, csv, math
from collections import Counter, defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_pilot import DATA, FAMS, MODES, read, powers16

def build():
    runs=read('records.csv')
    raw=defaultdict(list)
    for row in runs:
        raw[(row['family'],row['mode'],int(row['width']))].append(row)
    def rdata(f,mode,k):
        allf=FAMS if f=='pool' else [f]
        r=[row for fam in allf for row in raw[(fam,mode,k)]]
        assert len(r)==3*len(allf)
        means=sum(float(x['mean']) for x in r)/len(r)
        maxima=[max(float(x['maximum']) for x in r if int(x['seed'])==s) for s in (0,1,2)]
        return [100*a for a in [means]+maxima]
    def txt(y):return f"{y:,.2f}"
    labels=dict(zip(FAMS+('pool',),['Mixture','Dirichlet 0.1','Dirichlet 1','Dirichlet 10','Box','Multiscale','Matched','All seven']))
    method=dict(zip(MODES,['Shared','Center','Separate','Wide shared','Moments','Full input']))
    out={}
    for i,(f,g) in enumerate([('mixture','dir01'),('dir1','dir10'),('box','multiscale'),('matched','pool')]):
        tab=[r'\begin{center}',r'\small\renewcommand{\arraystretch}{1.16}' if i<2 else r'\small\renewcommand{\arraystretch}{1.05}',r'\begin{tabular*}{.99\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}',r'\toprule',
        r'&& \multicolumn{4}{c}{'+labels[f]+r'} & \multicolumn{4}{c}{'+labels[g]+r'}\\',
        r'\cmidrule(lr){3-6}\cmidrule(l){7-10}',
        r'Design & $w$ & Mean & Max 0 & Max 1 & Max 2 & Mean & Max 0 & Max 1 & Max 2\\']
        for width in [1,4,16,33]:
            tab.append(r'\midrule')
            for m in (MODES[:-1] if width<33 else MODES[-1:]):
                tab.append(' & '.join([method[m],str(width)]+[txt(v)for family in (f,g)for v in rdata(family,m,width)])+r'\\')
        tab.extend([r'\bottomrule',r'\end{tabular*}',r'\end{center}'])
        out[f'runs{i+1}.tex']='\n'.join(tab)
    tab=[]
    for d in [10,20,40,80,None]:
        q=[x for x in read('matched.csv') if d is None or int(x['d'])==d]
        counts=Counter((int(y['obstruction_K33']),int(y['obstruction_prism'])) for y in q)
        tab.append(' & '.join(map(str,[d if d else 'Total',len(q),counts[1,0],counts[0,1],counts[1,1],counts[0,0]]))+r'\\')
    out['topology.tex']='\n'.join(tab)
    tab=[];marks=[]
    for l,f in enumerate(FAMS):
        with np.load(DATA/(f+'.npz'),allow_pickle=False)as d:
            logh,_=powers16(d['test_p'],d['w'],True)
            analytic=100*abs(np.expm1(logh-(d['test_y']+d['reference']))).max()
        y=rdata(f,'powers',16)
        tab.append(' & '.join([labels[f]]+[txt(v) for v in y]+[f"{analytic:.6f}"])+r'\\')
        marks.append(r'\readoutrow{'+labels[f]+'}{'+str(l)+'}{'+'}{'.join(f"{math.log10(v):.7f}" for v in [analytic]+y[1:])+'}')
    out['readouts.tex']='\n'.join(tab)
    out['marks.tex']='\n'.join(marks)
    e1=[x for x in read("minimax.csv") if x["graph"]=="K3" and x["mode"]=="shared" and x["bits"]=="1"]
    tab=[]
    for d in (8,16):
        samples=sorted((int(x["amplitude"]),float(x["error"])*100)for x in e1 if int(x["d"])==d)
        assert [a for a,b in samples]==[1,3,10,30]
        tab.append(' & '.join(['$K_3$',str(d)]+['$'+f'{x:.8f}'+r'\%$' for _,x in samples])+r'\\')
    out['triangle.tex']='\n'.join(tab)
    tab=[]
    for fam in FAMS:
        line=[labels[fam]]
        for width in (1,4,16):
            def mset(method):
                return {int(v['seed']):float(v['mean']) for v in raw[fam,method,width]}
            a,b=mset('role'),mset('shared')
            vals=[(a[k]-b[k])*100 for k in (0,1,2)]
            line.append(f"$"+f"{sum(vals)/3:+.3f}"+f"$ ({sum(v<0 for v in vals)})")
        tab.append(' & '.join(line)+r'\\')
    out['contrast.tex']='\n'.join(tab)
    errors=defaultdict(list)
    for f in FAMS:
        with np.load(DATA/(f+'.npz'),allow_pickle=False) as a:
            w=a['w']; q=a['flags']
            rev={tuple(u):j for j,u in enumerate(w)}
            b=q[[rev[y,x]for x,y in w]]
            masks=[q==0,q==2,(q==2)&(b==2),w.sum(1)<=16,w.sum(1)==2]
            assert [int(x.sum())for x in masks]==[393,112,12,120,1]
            assert int(((q==2)&(b==0)).sum())==86
            for m in MODES:
                for seed in [0,1,2]:
                    key=f"{m}_{33 if m=='full'else 16}_{seed}"
                    e=abs(np.expm1(a[key].astype(float)*a['sigma']+a['mu']-a['test_y']))
                    errors[m].append([100*e[:,j].mean()for j in masks])
    out['slices.tex']='\n'.join(' & '.join([method[m]]+[txt(y) for y in np.mean(errors[m],axis=0)])+r'\\' for m in MODES)
    return out

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--create',type=Path)
    g.add_argument('--check',type=Path)
    x=p.parse_args()
    if x.create:x.create.mkdir(parents=True,exist_ok=False)
    for name,s in build().items():
        if x.check:
            if (x.check/name).read_text().strip()!=s.strip():
                raise SystemExit('Mismatch: '+name)
            print('Verified',name)
        else:(x.create/name).write_text(s+'\n')
