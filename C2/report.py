"""Create a local human-readable result viewer from C2 records. Standard library only."""
from pathlib import Path
from collections import defaultdict
from html import escape
import math
import json
import csv
import argparse


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def rows(p):
    with p.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def val(x):
    return float(x)


def pct(x):
    x=val(x)
    return f'{x:.5f}%' if abs(x-1)>.00005 else f'1% {x-1:+.2g} pp'


def status(flag):
    return '<span class="ok">通过</span>' if flag=='True' else '<span class="fail">超线</span>'


def grid(headers,data):
    line=''.join('<th>'+escape(h)+'</th>' for h in headers)
    body=''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in data)
    return '<div class="grid"><table><thead><tr>'+line+'</tr></thead><tbody>'+body+'</tbody></table></div>'


def figure(records,policy,seeds):
    """Two prespecified cases, three seeds, identical axis range across panels."""
    W,H=1260,710
    vals=[float(r[k]) for r in records if r['source'].startswith(('Y3_plus3_', 'Y3_swap4_')) for k in ('role_pct','msg_pct','impl_pct')]
    bottom=min(.90,math.floor(min(vals)*10)/10)
    top=max(3.,math.ceil(max(vals)*2)/2)
    s=[f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg" role="img">',
       '<title>Worst-case relative error at fixed roles, T_A, three-step aggregation</title>',
       '<rect width="100%" height="100%" fill="#ffffff"/>']
    ink='#142d40'
    muted='#536978'
    colors=['#7251a4','#007d77','#ce6122']
    def text(x,y,t,size=16,anchor='start',color=ink,bold=False):
        s.append(f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" fill="{color}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(t))}</text>')
    def line(x,y,x2,y2,c,weight=1,pattern=''):
        dash=f'stroke-dasharray="{pattern}"' if pattern else ''
        s.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{weight}" {dash}/>')
    title={'flat':'constant learning rate','restart':'Adam reset at step 400','cosine':'cosine decay'}[policy]
    text(28,34,'Fixed roles  /  Three-step aggregation',25,bold=True)
    text(1228,32,'B1   ·   '+title,17,'end',muted)
    labels=['Best at fixed roles','Best at fixed messages','Trained encoder and readout']
    for i,(x,lab) in enumerate(zip([30,318,669],labels)):
        line(x,67,x+34,67,colors[i],3,'7 4' if i==0 else '')
        text(x+46,73,lab,17)
    text(1228,73,'Target   ≤ 1%',17,'end',ink,True)
    for k,(key,desc) in enumerate([('Y3_plus3_', 'Five-cycle assignment, width 3'),('Y3_swap4_','Swapped endpoints, width 4')]):
        y0=139+k*273
        text(28,y0-32,desc,19,bold=True)
        for i,seed in enumerate(seeds):
            g=[r for r in records if r['source']==key+policy and int(r['seed'])==seed]
            assert len(g)==11
            x0=77+403*i
            x1=x0+343
            y1=y0+171
            def X(n):return x0+(x1-x0)*int(n)/4000
            def Y(p):
                assert bottom<=float(p)<=top
                return y1-(float(p)-bottom)/(top-bottom)*(y1-y0)
            text(x0,y0-8,'Seed '+str(seed),15,color=muted)
            label='Pass' if g[-1]['impl_pass']=='True' else 'Miss'
            text(x1,y0-8,label,16,'end',colors[1] if label=='Pass' else '#96381b',True)
            for n in (1,1.5,2,2.5,3):
                y=Y(n)
                line(x0,y,x1,y,'#bed0d9' if n==1 else '#e3ebee',1.1)
                text(x0-8,y+5,f'{n:g}%',13,'end',muted)
            for n in range(0,4001,1000):
                x=X(n)
                line(x,y1,x,y1+4,muted)
                text(x,y1+21, str(n),13,'middle',muted)
            line(x0,y1,x1,y1,muted)
            line(x0,y0,x0,y1,muted)
            if policy=='restart':
                line(X(400),y0,X(400),y1,'#8098a6',1.2,'3 4')
            for idx,field in enumerate(['role_pct','msg_pct','impl_pct']):
                pts=[(X(r['step']),Y(r[field])) for r in g]
                path=' '.join(f'{x:.3f},{y:.3f}' for x,y in pts)
                dash='stroke-dasharray="7 5"' if idx==0 else ''
                s.append(f'<polyline points="{path}" fill="none" stroke="{colors[idx]}" stroke-width="2.6" {dash}/>')
                if idx>0:
                    for x,y in pts:
                        if idx==1:
                            s.append(f'<rect x="{x-3.5}" y="{y-3.5}" width="7" height="7" fill="#ffffff" stroke="{colors[idx]}" stroke-width="1.7"/>')
                        else:
                            s.append(f'<circle cx="{x}" cy="{y}" r="2.6" fill="{colors[idx]}"/>')
    text(630,648,'Adam updates',17,'middle',muted)
    line(28,660,1228,660,'#aabbc4')
    text(28,683,'All panels use the same scale. The fixed-role optimum is 1/101 (0.990099%), almost coincident with the 1% threshold.',15,color=muted)
    text(28,702,'Lines connect measured checkpoints. Pass / miss uses the exact final ratio for stored coefficients, before rounding.',15,color=muted)
    return ''.join(s)+'</svg>'


STYLE="""
*{box-sizing:border-box}
body{margin:0;background:#f4f6f6;color:#152f40;font:15px/1.68 system-ui,'PingFang SC',sans-serif}
main{max-width:1180px;margin:auto;padding:38px 30px 75px}
h1{font-size:32px;line-height:1.28;margin:9px 0}
h2{font-size:23px;margin:40px 0 9px;padding-top:12px;border-top:2px solid #22475a}
h3{font-size:17px;margin:24px 0 8px}
p{margin:5px 0 16px;max-width:67em}
small,.muted{color:#516674}
a{color:#076c68;text-underline-offset:3px}
.kicker{font-size:13px;letter-spacing:1px;color:#03665f;font-weight:700}
nav{display:flex;flex-wrap:wrap;gap:12px 22px}
.grid{overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{text-align:right;white-space:nowrap;padding:7px 11px;font-size:14px;border-bottom:1px solid #d1dde1}
th{font-weight:500;color:#435b69}td:first-child,th:first-child{text-align:left;padding-left:2px}
tr:hover td{background:#eaf3f2}
details{border:1px solid #d5e0e3;padding:0 18px;background:#fff;border-radius:8px;margin:10px 0}
details[open]{padding-bottom:17px}summary{cursor:pointer;font-weight:600;padding:14px 0}
summary small{float:right;font-weight:400}
.ok{color:#006b57}.fail{color:#933f22}
svg{width:100%;height:auto;display:block}
@media(max-width:640px){main{padding:20px 12px}h1{font-size:24px}h2{font-size:19px}details{padding:0 10px}
summary small{float:none;display:block}td,th{font-size:13px}.plot{overflow:auto}svg{min-width:800px}}
@media print{body{background:white}details{break-inside:avoid}}
"""


def viewer(root,figs):
    b1=rows(root/'b1/final.csv')
    b2=rows(root/'b2/final.csv')
    extra=rows(root/'b2_extra/summary.csv')
    a=load(root/'a/summary.json')['arms']
    link=rows(root/'link/all_heads.csv')
    seeds=list(map(str,load(root/'a/lock.json')['cfg']['seeds']))
    n=len(seeds)
    group_label='C2 原种子复跑' if n==3 else 'Server10 新种子评估'
    flips=sum(r['global_pass']=='False' and r['test_pass']=='True' for r in b2)
    num=len({r['unit'] for r in link})
    assert (len(b1),len(b2),len(extra),len(a),len(link))==(16*n,39*n,6*n,18,18*n)
    h=['<!doctype html><html lang="zh-Hans"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
       f'<title>E8b · {group_label}</title><style>'+STYLE+'</style><main>',
       f'<div class="kicker">图摘要与信息压缩　 /　E8b　/　{group_label}</div>',
       '<h1>角色可行、消息充分和实际读出</h1>',
       f'<p>固定 21 个节点的树 T<sub>A</sub>。先训练固定分配下的表示和读出，再学习角色。{n} 个配对种子，不能用作未见图泛化证据。</p>',
       '<nav><a href="#b1">B1 误差轨迹</a><a href="#b2">B2 固定消息</a><a href="#a">A 角色</a><a href="#link">交接</a><a href="#extra">事后对照</a></nav>',
       '<h2 id="b1">B1　同一分配，读出和消息分别能做到什么？</h2>',
       '<p>紫色虚线给出该分配的最优误差。绿色方块是固定消息后允许任何读出的最优值，橙色圆点是实际模型。数值接近 1% 时以全域分数判定。pp 是百分点。</p>']
    for key,title in [('flat','连续训练'),('restart','第 400 步后重置 Adam'),('cosine','余弦退火')]:
        h.append('<details'+(' open' if key=='flat' else '')+'><summary>'+title+'</summary><div class="plot">'+figs[key]+'</div>')
        records=[r for r in b1 if r['source'] in ('Y3_plus3_'+key,'Y3_swap4_'+key)]
        h.append(grid(['分配','种子','固定分配最优','固定消息最优','实际误差','距 1% 余量（pp）','结果'],
             [('五环 · 3 维' if r['head']=='plus' else '交换 · 4 维',r['seed'],pct(r['role_pct']),pct(r['msg_pct']),
                pct(r['impl_pct']),f"{float(r['margin_pp']):+.3g}",status(r['impl_pass'])) for r in records]))
        h.append('</details>')
    h.append('<details><summary>其他 B1 对照 <small>全部采用余弦调度</small></summary>')
    h.append(grid(['条件','种子','角色最优','消息最优','实际误差','首个障碍'],[(r['source'],r['seed'],pct(r['role_pct']),pct(r['msg_pct']),pct(r['impl_pct']),
        {'encoder':'编码','role':'分配','readout':'读出','pass':'通过'}[r['failure']]) for r in b1 if not r['source'].startswith(('Y3_plus3','Y3_swap4'))]))
    h.append('</details>')
    h.extend(['<h2 id="b2">B2　相同的冻结消息，面板与全域判定相差多少？</h2>',
              f'<p>{len(b2)} 个读出中，{flips} 个在 2,599 组测试输入上通过，实际全域超差。表中按三维或五维阳性对照分组，每次展开可看逐种子数据。其余条件包括 B1 学出的消息和阴性控制。</p>'])
    for src in dict.fromkeys(r['source'] for r in b2):
        sub=[r for r in b2 if r['source']==src]
        count=sum(r['global_pass']=='True' for r in sub)
        flips=sum(r['global_pass']!=r['test_pass'] for r in sub)
        h.append(f'<details><summary>{escape(src)}<small>全域通过 {count}/{len(sub)}　面板假阳性 {flips}</small></summary>')
        h.append(grid(['种子','配方','读出','消息最优','测试面板','全域最坏','差值（pp）','全域判定'],
            [(r['seed'],r['recipe'],r['reader'],pct(r['msg_pct']),pct(r['test_pct']),pct(r['global_pct']),
              f"{max(0.,val(r['global_minus_test_pp'])):.5f}",status(r['global_pass'])) for r in sub]))
        h.append('</details>')
    h.extend(['<h2 id="a">A　完全异色与预算可行</h2>',
              f'<p>斜线分开的数字按种子排列。顺序为 {"、".join(seeds)}。分配按末步硬标签评估，不从快照中挑选。五环模板查表提供了结构先验。</p>'])
    joined=lambda seq:' / '.join(map(str,seq))
    h.append(grid(['方法','实际角色数','分开的冲突对（共 53）','宽度','完全异色','三维可行'],
        [(key,joined(v['used']),joined(v['separated']),joined(v['widths']),str(v['proper'])+'/'+str(n),str(v['feasible'])+'/'+str(n)) for key,v in a.items()]))
    h.extend([f'<h2 id="link">冻结交接　保留全部 {len(link)} 个头</h2>',
              f'<p>同种子、同分配的重复项共用相同的确定性重训，实际运行 {num} 组。表中各列均为完整输入域上的最坏相对误差。接近 1% 时显示相对阈值的有符号差。</p>'])
    for seed in seeds:
        group=[v for v in link if v['seed']==seed]
        h.append(f'<details><summary>种子 {seed}</summary>')
        h.append(grid(['角色来源','分配最优','消息最优','联合实现','重拟合仿射','重拟合 ReLU'],[
            (v['origin'].rsplit('_',1)[0],pct(v['role_pct']),pct(v['msg_pct']),pct(v['impl_pct']),pct(v['affine_pct']),pct(v['relu_pct'])) for v in group]))
        h.append('</details>')
    h.extend(['<h2 id="extra">事后对照　单独解释，不替换主校准</h2>',
              '<h3>ReLU 初始激活和局部输入直积</h3>',
              '<p>新组合使用相同的训练消息与标签来源。局部输入直积使用额外的任务分解信息。单独使用时和联合使用时的结果分列。</p>'])
    h.append(grid(['投影','种子','改变条件','面板','全域','全域判定'],[(x['source'],x['seed'],x['arm'],pct(x['panel_pct']),pct(x['exact_pct']),status(x['passes'])) for x in extra]))
    h.extend(['<h3>B1 训练裕度与参数舍入</h3>',
              '<p>只把模型参数存成 float32，随后按理想实数计算。未计入消息舍入、设备运算或真实传输。</p>'])
    h.append(grid(['分配及调度','训练阈值 1%','训练阈值 0.9%','后者舍入后','舍入判定'],
          [(x['id'],pct(x['main_pct']),pct(x['exact_pct']),pct(x['rounded_pct']),status(x['rounded_pass'])) for x in rows(root/'precision/summary.csv')]))
    h.append('<p class="muted">末步全域通过判定采用未舍入误差 ≤ 1%。本页只展示同图优化结果。序列化测量见单独的 E8c 表。</p></main></html>')
    return '\n'.join(h)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    series=rows(args.root/'b1/trajectory.csv')
    seeds=load(args.root/'a/lock.json')['cfg']['seeds']
    charts={}
    for key in ('flat','restart','cosine'):
        charts[key]=''
        for i in range(0,len(seeds),3):
            svg=figure(series,key,seeds[i:i+3])
            (args.out/f'b1_{key}_{1+i//3}.svg').write_text(svg,encoding='utf-8')
            charts[key]+=svg
    (args.out/'C2.html').write_text(viewer(args.root,charts),encoding='utf-8')
