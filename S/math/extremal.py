"""Run as python3 -I -B extremal.py. All graphs below are simple bipartite."""
from itertools import combinations, combinations_with_replacement, product
from collections import Counter
W=(2,3,2,3,4,3,4,2,4)
def build(word,ring=False):
    n=len(word)
    a=[set() for _ in word]
    par=list(range(n))
    def link(i,j):a[i].add(j);a[j].add(i)
    for i in range(n-1):link(i,i+1)
    if ring:link(n-1,0)
    for i,d in enumerate(word):
        assert len(a[i])<=d
        for _ in range(d-len(a[i])):
            par.append(i);a.append(set());link(i,len(a)-1)
    return a,par

def bip(a):
    c={}
    for v in range(len(a)):
        if v in c:continue
        c[v]=0; todo=[v]
        while todo:
            i=todo.pop()
            for j in a[i]:
                if j not in c:c[j]=1-c[i];todo.append(j)
                elif c[i]==c[j]:return False
    return True

def adj(n,edges):
    a=[set()for _ in range(n)]
    for i,j in edges:a[i].add(j);a[j].add(i)
    return a
def edgesof(a):
    return {(i,j)for i,row in enumerate(a) for j in row if i<=j}
def conflict(a):
    assert bip(a)
    pairs=set()
    for i,row in enumerate(a):
        if len(row)==1:continue
        for j in row:
            for k in a[j]:
                for w in a[k]:
                    assert i!=w
                    pairs.add((min(i,w),max(i,w)))
    return pairs
def canon(ls):
    ids={}
    return tuple(ids.setdefault(s,len(ids))for s in ls)
def wl(a,c):
    return canon((c[i],tuple(sorted(c[j]for j in a[i])))for i in range(len(a)))
def views(a,L):
    # AHU-style codes of truncated non-backtracking rooted views.
    state={(i,j):0 for i in range(len(a))for j in a[i]}
    c=(0,)*len(a)
    yield c
    for h in range(1,L+1):
        root=canon(tuple(sorted(state[j,i] for j in a[i]))for i in range(len(a)))
        assert root==wl(a,c)
        ids={}
        state={(i,j):ids.setdefault(tuple(sorted(state[k,i]for k in a[i] if k!=j)),len(ids))
               for i,j in state}
        c=root
        yield c
def quotient(h,c):
    return adj(1+max(c),[(c[u],c[v]) for u,v in h])
def hom_cycle(a,g):
    # Independent feasibility check. Propagate the sets of legal images until fixed.
    if any(i in row for i,row in enumerate(a)):return None
    b=[{(x-1)%g,(x+1)%g} for x in range(g)]
    r=max(range(len(a)),key=lambda i:len(a[i]))
    def solve(dom):
        changed=True
        while changed:
            changed=False
            for i,row in enumerate(a):
                for j in row:
                    new={k for k in dom[i] if b[k]&dom[j]}
                    if not new:return None
                    if dom[i]!=new:
                        changed=True
                        dom[i]=new
        active=[(len(d),-len(a[i]),i) for i,d in enumerate(dom) if len(d)>1]
        if not active:
            v=tuple(min(d)for d in dom)
            assert all(v[u] in b[v[w]]for u,w in edgesof(a))
            return v
        i=min(active)[-1]
        for k in sorted(dom[i]):
            assign=dom[:];assign[i]={k}
            ans=solve(assign)
            if ans is not None:return ans
        return None
    dom=[set(range(g))for _ in a]
    dom[r]={0};dom[min(a[r])]={1}
    return solve(dom)
def odd_girth(a):
    best=float('inf')
    for v in range(len(a)):
        layer=[(v,0)];d={(v,0):0}
        for i,p in layer:
            if d[i,p]>=best:break
            if i==v and p==1:best=d[i,p];break
            for j in a[i]:
                if (j,1-p) not in d:
                    d[j,1-p]=d[i,p]+1
                    layer.append((j,1-p))
    return best

def certify_image(c,h,z,K):
    d=dict(zip(c,z))
    assert all(d[x]==y for x,y in zip(c,z))
    assert all((z[v]-z[u])%K in (1,K-1)for u,v in h)

def oddcycle_witness(c,h,vs):
    assert len(vs)%2==1 and len({c[v]for v in vs})==len(vs)
    q=quotient(h,c)
    assert all(c[v]in q[c[u]] for u,v in zip(vs,vs[1:]+vs[:1]))

def mindegree():
    # The canonical W(2,3) state graph.
    T=[(p,frozenset(r))for p in (2,3,4) for l in (1,2) for r in combinations(sorted({2,3,4}-{p}),l)]
    R=[(W[i],frozenset((W[i-1],W[(i+1)%9]))) for i in range(9)]
    assert set(T)==set(R) and len(set(R))==9
    for i,(a,X) in enumerate(R):
        for j,(b,Y) in enumerate(R):
            assert (a in Y and b in X and not X&Y)==((i-j)%9 in (1,8))
    z=(2,0,2,1,2,1,0,1,0)
    for i in range(9):
        assert all(z[i]!=z[(i+j)%9] for j in (1,3))
        assert all(z[(i+j)%9]!={2:0,3:2,4:1}[W[i]]for j in (-2,0,2))
    print('universal cycle checked')

def code(j,g=5):
    a,b=divmod(j,3)
    return (a+b-1)%g

def check_original(t,full):
    n=2*t+5
    w=[W[i%9] for i in range(n)]
    a,p=build(w)
    h=conflict(a)
    a1={(i,j)for i,j in combinations(range(len(p)),2)
        if ((j<n and j-i in (1,3)) or
            (i<n<=j and abs(i-p[j]) in (0,2)))}
    assert a1==h
    if full:assert (t==4 and len(a)==26) or (t>=12 and (t-3)%9==0 and len(a)==4*t+11)
    for L,c in enumerate(views(a,t+1)):
        q=quotient(h,c)
        assert any(v in q[v]for v in range(len(q)))==(L==0)
        assert bip(q)==(L>=t)
        if L==1:
            assert len(q)==4 and len(edgesof(q))==6
        if not full:continue
        if L>=2:
            z=[(2,0,2,1,2,1,0,1,0)[j%9] if i<n else {2:0,3:2,4:1}[w[j]]
               for i,j in enumerate(p)]
            certify_image(c,h,z,3)
        if 2<=L<=t-2:
            j=L-1
            assert c[j]==c[j+9]
            oddcycle_witness(c,h,[j,j+3,j+6])
        if L==t-1:
            lo=0 if t==4 else t-3
            parents={}
            for v in range(n,len(a)):
                parents.setdefault(c[v],set()).add(p[v]-lo)
            assert len(set(c[:n]))==n
            assert [s for s in parents.values() if len(s)>1]==[{1,10}]
            B=p.index(1+lo,n)
            oddcycle_witness(c,h,[B]+[lo+j for j in [3,6,9,10]])
            z=[code(j-lo)if i<n else (4 if j-lo in (1,10)else code(j-lo+1))
               for i,j in enumerate(p)]
            certify_image(c,h,z,5)
        if t==12 and L in [0,1,2,10,11,12]:
            assert len(h)==140
            counts=(len(q),len(edgesof(q)),odd_girth(q))
            assert counts=={0:(1,1,1),1:(4,6,3),2:(14,36,3),10:(45,108,3),
                            11:(48,111,5),12:(49,111,float('inf'))}[L]
            print('S12',L,counts)
            if 2<=L<=11:
                assert hom_cycle(q,3)!=None
                if L==11: assert hom_cycle(q,5)!=None
    return t+2

def fixed_K():
    # For C5, proper assignments and assignments whose image has no triangle.
    for K in (3,4,5):
        P=G=0
        for x in product(range(K),repeat=5):
            q=quotient({(0,1),(1,2),(2,3),(3,4),(0,4)},x)
            if any(i in q[i]for i in range(len(q))): continue
            P+=1
            if not any(q[i]&q[j]for i,j in edgesof(q)):G+=1
        print('C5',K,P,G)
        assert (P,G)=={3:(30,0),4:(240,0),5:(1020,120)}[K]

def one_side_graph(counts,leaf):
    H=[]
    for j,m in enumerate(counts):H.extend([j]*m)
    n=len(H)
    edges=[(u,v)for u,v in combinations(range(n),2) if (H[u]-H[v])%9 in (1,8)]
    assert counts[leaf]==1
    edges.append((H.index(leaf),n));n+=1
    return adj(2*n,[(u,v+n)for a,b in edges for u,v in ((a,b),(b,a))])

def permanents():
    # Necessary layer count constraints at the extremal order.

    table=[]
    for j in range(9):
        rhs=[x-(i==j) for i,x in enumerate(W)]
        # n_9 = n_1 + h, n_10 = -n_0 + k by the inhomogeneous recurrence
        y=[0,0]
        for i in range(1,10):y.append(rhs[i%9]-y[i-1])
        h,k=y[9:11]
        assert (h+k)%2==0
        v=[(h+k)//2,(k-h)//2]
        for i in range(1,10):v.append(rhs[i%9]-v[i-1])
        assert v[9:11]==v[:2]
        table.append((min(v),v[j]))
    print('layer table',table)
    assert table==[(0,2),(0,0),(0,0),(0,1),(1,2),(0,2),(0,0),(0,1),(1,1)]
    survivors=[]
    for A in (13,14):
        for cuts in combinations(range(1,A),8):
            v=(0,)+cuts+(A,)
            n=[b-a for a,b in zip(v,v[1:])]
            s=[n[i-1]+n[(i+1)%9]-W[i] for i in range(9)]
            if sum(max(0,-x)*m for x,m in zip(s,n))>14-A:continue
            if any(x>0 and s[i-1]==0 and s[(i+1)%9]==0 for i,x in enumerate(s)):continue
            survivors.append((n,s))
    print('layers',survivors)
    assert survivors==[([2,1,1,1,2,3,1,1,1],[0,0,0,0,0,0,0,0,-1])]
    a=one_side_graph(survivors[0][0],8)
    examples=[(a,1),(build(W*2,True)[0],1),(build([2,2,2,3,2,3,3]*2,True)[0],3)]
    for a,first in examples:
        assert len(edgesof(a))=={28:40,36:36,20:20}[len(a)]
        h=conflict(a);reached={0}
        for _ in a:reached|=set().union(*(a[i]for i in reached))
        assert len(reached)==len(a) and bip(a)
        prev=None
        for L,c in enumerate(views(a,len(a))):
            q=quotient(h,c)
            assert any(i in row for i,row in enumerate(q))==(L<first)
            assert not bip(q)
            if c==prev:
                print('stable',len(a),first,L-1,len(q));break
            prev=c
        else:raise AssertionError('not stable')

def paths(k,prefix=(),cost=0):
    if cost+3*((k-len(prefix))//2)+(k-len(prefix))%2>19:return
    if len(prefix)==k:
        if prefix[0]==prefix[-1]:yield prefix
        return
    for v in (2,3,4):
        if any(len(prefix)>=d and prefix[-d]==v for d in (1,3)):continue
        yield from paths(k,prefix+(v,),cost+v-1)

def compact():
    # All surviving spine words up to reversal, including a possible extra degree-2 branch.
    V=set()
    for k in (10,12):
        ww=[w for w in paths(k) if w<=w[::-1]]
        print('core paths',k,len(ww),Counter(sum(w)-len(w)+2 for w in ww))
        for w in ww:
            a,p=build(w)
            if len(a)>21:continue
            if len(a)<21:
                assert len(a)==20
                for u in range(k,len(a)):
                    b=[set(r)for r in a]
                    b[u].add(len(a));b.append({u})
                    e=conflict(b);c=wl(b,(0,)*len(b));q=quotient(e,c)
                    if not any(i in r for i,r in enumerate(q)):
                        assert len(edgesof(q))==6
            h=conflict(a)
            z=list(views(a,5))
            assert len(edgesof(quotient(h,z[1])))==6
            for depth in range(3,6):
                q=quotient(h,z[depth])
                if bip(q):break
                if odd_girth(q)>=5:V.add(w)
    print('compact',sorted(V))
    expected={tuple(W[i%9]for i in range(j,j+10)) for j in [2,7]}
    assert V=={min(w,w[::-1])for w in expected}
    for w in sorted(expected):
        a,p=build(w)
        h=conflict(a)
        assert len(a)==21 and len(h)==(45 if w[1]==3 else 43)
        main2=([2,1,2,1,0,1,0,2,0,2] if w[1]==3 else [1,0,2,0,2,1,2,1,0,1])
        main3=[0,1,0,1,2,1,2,3,2,3]
        z2=main2+[{2:0,3:2,4:1}[w[j]]for j in p[10:]]
        z3=main3+[4 if j in (0,9) else code(j+2) for j in p[10:]]
        _,_,c2,c3=views(a,3)
        certify_image(c2,h,z2,3)
        certify_image(c3,h,z3,5)
        z2_split=z2[:]
        z2_split[1:3]=[3,4]
        assert set(z2_split)==set(z3)==set(range(5))
        assert len(set(zip(c2,z2_split)))==len(set(c2))
        assert all(z2_split[x]!=z2_split[y] for x,y in h)
        assert edgesof(quotient(h,z3))=={(0,1),(1,2),(2,3),(3,4),(0,4)}
        for m in (3,5):
            for k in (1,2):
                roles=z2 if m==3 else z3
                counts=[0]*len(a)
                for scale in range(15):
                    if k==1:
                        chosen={(scale*(m-1)+2*j)%m for j in range((m-1)//2)}
                    else:
                        chosen=set(range(m))-{scale%m}
                    selected=[c in chosen for c in roles]
                    counts=[x+y for x,y in zip(counts,selected)]
                    sub=[(x,y) for x,y in h if selected[x] and selected[y]]
                    assert (k==1 and not sub) or (k==2 and bip(quotient(sub,roles)))
                assert set(counts)=={(3,1):{5},(3,2):{10},(5,1):{6},(5,2):{12}}[m,k]
        print('witness',w,len(a),len(edgesof(a)),len(h))
        for L,c in enumerate(views(a,4)):
            q=quotient(h,c)
            assert (len(q),len(edgesof(q)))==[(1,1),(4,6),(12,29),(17,36),(18,36)][L]
            if L==1:assert len(q)==4 and len(edgesof(q))==6
            if L==2:assert odd_girth(q)==3 and hom_cycle(q,3)!=None
            if L==3:
                assert odd_girth(q)==5 and hom_cycle(q,5)!=None
                z=[code(j+1) if i<10 else (4 if j in (0,9) else code(j+2))for i,j in enumerate(p)]
                certify_image(c,h,z,5)
            assert bip(q)==(L==4)

def extended(g,h0):
    # Odd-girth extension, g>=3 odd; h0 >= 1.
    p=3*g
    t=h0*p+3
    lo=t-3
    d=(2,3)*((p-5)//2)+(4,3,4,2,4)
    assert len(d)==p and all(d[i]!=d[(i+k)%p]for i in range(p)for k in (1,3))
    assert len({d[i:]+d[:i]for i in range(p)})==p
    assert all((d[i:]+d[:i])!=d[::-1]for i in range(p))
    n=(2*h0+1)*p+2
    w=[d[i%p]for i in range(n)]
    a,pa=build(w)
    assert len(a)==9*(2*h0+1)*(g+1)//2+5
    H=conflict(a)
    for L,c in enumerate(views(a,t+1)):
        if L in (0,1,2,t-3,t-2,t-1,t,t+1):
            G=quotient(H,c)
            assert all(i not in v for i,v in enumerate(G))==(L>=1)
            assert bip(G)==(L>=t)
        if L>=t-3:
            key=[(i%p,min(i,L-1),min(n-1-i,L-1))for i in range(n)]
            assert canon(key)==c[:n]
        if L==t-2:
            assert c[lo]==c[lo+p]
            oddcycle_witness(c,H,[lo+j for j in range(0,p,3)])
            colors=[code(i-lo,g)if v<n else code(i-lo+1,g)for v,i in enumerate(pa)]
            certify_image(c,H,colors,g)
            assert odd_girth(G)==g
        if L==t-1:
            parents={}
            for v in range(n,len(a)):
                parents.setdefault(c[v],set()).add(pa[v]-lo)
            assert [s for s in parents.values()if len(s)>1]==[{1,p+1}]
            B=pa.index(1+lo,n)
            cyc=[B]+[lo+j for j in range(3,p+1,3)]+[lo+p+1]
            oddcycle_witness(c,H,cyc)
            assert odd_girth(G)==g+2
            z=[code(i-lo,g+2) if v<n else
               (g+1 if i-lo in (1,p+1) else code(i-lo+1,g+2))
               for v,i in enumerate(pa)]
            certify_image(c,H,z,g+2)
        if L==2:
            zword=(2,0)*((p-7)//2)+(2,1,2,1,0,1,0)
            z=[zword[i%p] if v<n else {2:0,3:2,4:1}[w[i]]
               for v,i in enumerate(pa)]
            certify_image(c,H,z,3)
    return (n,len(a),t)


def threshold_two():
    def graph(u):
        ring=u==0
        n=10 if ring else 10*u+1
        a=adj(n,[(i,i+1) for i in range(n-1)]+([(0,n-1)] if ring else []))
        def chain(i,k):
            for _ in range(k):
                a[i].add(len(a));a.append({i});i=len(a)-1
        for i in range(n):
            if len(a[i])<2:chain(i,1)
            chain(i,(0,1,2,1,2)[(i+(not ring))%5])
        return a
    for u in range(16):
        a=graph(u)
        assert max(map(len,a))==3 and len(a)==(22*u+4 if u else 22)
        h=conflict(a)
        t=5*u+1 if u else len(a)+1
        old=None
        for L,c in enumerate(views(a,t+1 if u else len(a))):
            q=quotient(h,c)
            assert all(i not in r for i,r in enumerate(q))==(L>=2)
            assert bip(q)==(L>=t)
            if u and L>=2:
                n=10*u+1
                assert canon((i%5,min(i,L-1),min(n-1-i,L-1)) for i in range(n))==c[:n]
            if not u and old==c:
                print('degree 3 ring',len(a),'stable',L-1);break
            old=c
        else:assert u
    print('degree 3 family',15)

def raw_control():
    a,pa=build([4,2,3,4,3,4,2,3])
    c0,c1,c2,c3=views(a,3)
    assert len(a)==19 and c1[0]==c1[3]
    h=edgesof(a)
    q1,q2,q3=[quotient(h,c)for c in (c1,c2,c3)]
    assert [(len(q),len(edgesof(q)))for q in (q1,q2,q3)]==[(4,5),(9,13),(14,13)]
    assert odd_girth(q1)==3 and hom_cycle(q1,3)!=None
    assert odd_girth(q2)==5 and bip(q3)
    certify_image(c2,h,[i%5 if i<8 else len(a[pa[i]])for i in range(19)],5)
    assert (0,3) in conflict(a)
    assert {(i,j)for i,j in combinations(range(8),2) if c2[i]==c2[j]}=={(1,6)}
    print("edge-only control checked")



def arithmetic_and_paths():
    for b,ex in ((1,[1,2,3,4,6,7,9,12]),(2,[1,2,3,6])):
        def gain(s):
            return (2*b*s)//5-(b*s)//3
        assert [s for s in range(1,31) if gain(s)==0]==ex
        assert all(gain(s)>=0 and gain(s+15)==gain(s)+b for s in range(31))
    for n in range(3,35):
        a=adj(n,[(i,i+1)for i in range(n-1)])
        h=conflict(a)
        for L,c in enumerate(views(a,n)):
            q=quotient(h,c)
            both=n%2==1 and L>=n//2
            assert bip(q)==both
            assert all(i not in row for i,row in enumerate(q))==both
    print('rounding and paths checked')


def dissymmetry_counts(limit):
    # Coefficients of rooted unordered branches and dissymmetry of trees.
    def bags(a, cap):
        f=[[0]*(limit+1) for _ in range(cap+1)]
        f[0][0]=1
        for k in range(1,cap+1):
            for r in range(1,k+1):
                for i in range(1,limit//r+1):
                    if not a[i]:continue
                    for j in range(limit+1-r*i):
                        f[k][r*i+j]+=a[i]*f[k-r][j]
            assert not any(x%k for x in f[k])
            f[k]=[x//k for x in f[k]]
        return [sum(x) for x in zip(*f)]
    a=[0]*(limit+1)
    for i in range(1,limit+1):
        a[i]=bags(a,3)[i-1]
    singles=bags(a,4)
    tot=[0]
    for n in range(1,limit+1):
        sq=sum(a[i]*a[n-i]for i in range(n+1))
        diag=a[n//2]if n%2==0 else 0
        assert (sq-diag)%2==0
        tot.append(singles[n-1]-(sq-diag)//2)
    return tot

def tree_scan(bound=21):
    # A planted branch has one parent outside it, and at most three children.
    kids=[];size=[];ok=[]
    buckets=[[]for _ in range(1+bound//2)]
    def bags(total,places,limit,lo=0):
        if not total:
            yield ()
            return
        if places<=0 or total>places*limit:return
        for i in range(lo,len(kids)):
            u=size[i]
            if u>limit or u>total:break
            if places==1 and u!=total:continue
            for tail in bags(total-u,places-1,limit,i):
                yield (i,)+tail

    def realize(block):
        a=[set()]
        def add(i,u):
            v=len(a);a.append({u});a[u].add(v)
            for x in kids[i]:add(x,v)
        for i in block:add(i,0)
        return a
    for n in range(1,bound//2+1):
        for block in bags(n-1,3,n-1):
            buckets[n].append(len(kids))
            kids.append(block);size.append(n)
            ok.append(all(ok[i] and len(kids[i])!=len(block) for i in block))
    def candidates(n):
        for block in bags(n-1,4,(n-1)//2):
            yield block,all(ok[i] and len(kids[i])+1!=len(block)for i in block)
        if n%2==0:
            for i,j in combinations_with_replacement(buckets[n//2],2):
                yield kids[i]+(j,),ok[i] and ok[j] and len(kids[i])!=len(kids[j])
    total=Counter()
    spines=[]
    counts=dissymmetry_counts(bound)
    for n in range(3,bound+1):
        stats=Counter()
        for block,can in candidates(n):
            stats['trees']+=1
            if not can:continue
            a=realize(block)
            assert len(a)==n
            stats['adj_ok']+=1
            h=conflict(a)
            d=list(map(len,a))
            if any(d[i]==d[j] for i,j in h):continue
            stats['wide']+=1
            oldchi=None
            for k,c in enumerate(views(a,n)):
                if not k:continue
                b=quotient(h,c)
                if bip(b):
                    if max(d)<=3:assert k<=2
                    break
                chi=3 if hom_cycle(b,3) is not None else 4
                if k>=2:assert chi==3
                if chi==oldchi==3 and not any(b[i]&b[j] for i,j in edgesof(b)):
                    stats['possible']+=1
                    # Reconstruct the candidate from the tree, without prespecifying a word.
                    spine={i for i,t in enumerate(d) if t>1}
                    u=next(i for i in spine if len(a[i]&spine)==1)
                    word=()
                    while spine:
                        word+=(d[u],)
                        spine.remove(u)
                        if spine:
                            v,=a[u]&spine
                            u=v
                    spines.append(min(word,word[::-1]))
                    assert n==21 and k==3 and hom_cycle(b,5)!=None
                    break
                oldchi=chi
            else:raise AssertionError('unexpected stable obstruction')
        assert stats["trees"]==counts[n]
        total+=stats
        print(n,*[stats[k] for k in ('trees','adj_ok','wide','possible')],flush=True)
    assert tuple(total[i] for i in ('trees','adj_ok','wide','possible'))==(1528774,28042,5992,2)
    for j in [2,7]:
        w=(W*2)[j:j+10]
        assert min(w,w[::-1]) in spines
    print('scan words',sorted(spines))
    print(dict(total),flush=True)

def coverage_check():
    # Independent from the explicit periodic schedules: enumerate all allocations
    # to the maximal eligible sets of each odd cycle for 1..10 scales.
    for g in (3,5):
        C=adj(g,[(v,(v+1)%g)for v in range(g)])
        for k in (1,2):
            valid=[]
            for flags in product((0,1),repeat=g):
                edges=[(u,v)for u,v in edgesof(C) if flags[u] and flags[v]]
                if not edges or (k==2 and bip(adj(g,edges))):
                    valid.append(frozenset(i for i,b in enumerate(flags) if b))
            maxsets=[s for s in valid if not any(s<t for t in valid)]
            for m in range(1,11):
                got=max(min(sum(v in s for s in sets)for v in range(g))
                    for sets in combinations_with_replacement(maxsets,m))
                assert got==m*(g-1)//((3-k)*g)
    print('integer schedules checked')

if __name__=='__main__':
    if not __debug__:raise ValueError('Enable assertions')
    mindegree()
    arithmetic_and_paths()
    fixed_K()
    coverage_check()
    tree_scan()
    compact()
    permanents()
    raw_control()
    threshold_two()
    print('original',sum(check_original(t,t==4 or (t>=12 and t%9==3)) for t in range(3,103)))
    other=[extended(g,h) for g in range(3,22,2) for h in (1,2,3)]
    print('extension',len(other),other[0],other[-1])
