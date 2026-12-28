"""Exact one-round witness and uniqueness, including all vertex relabelings."""
from itertools import product, permutations, combinations
from fractions import Fraction as F
from path_bits import BASE, exact_table, queries
from finite_graph import calc

def localbit(k,h):
    x=max(BASE[k])-120
    return max(0,x+h-2)+max(0,-x+1-h)

def main():
    if not __debug__:raise ValueError('Use assertions')
    X,T=exact_table(BASE[:3],3,True)
    Q=queries(3)
    bad=[(a,b) for i,a in enumerate(X) for j,b in enumerate(X) if i<j and
         any(99*max(row[i],row[j])>101*min(row[i],row[j])for row in T)]
    assert len(bad)==135 and len(X)==27 and len(T)==28
    C=[(0,)+x for x in product((0,1),repeat=2)]
    center,leaf=(0,0,1),(0,1,0)
    assert all([localbit(i,2)==center[i] and localbit(i,1)==leaf[i] for i in range(3)])
    for roles,want in [((0,0,0),(4,0,9)),((0,1,1),(16,1,0)),
                       ((0,1,0),(16,0,5)),((0,0,1),(16,0,5)),((0,1,2),(64,1,0))]:
        hits=[]
        for enc in product(C,repeat=len(set(roles))):
            def msg(x):
                return tuple(enc[r][i]for r,i in zip(roles,x))
            hits.append(sum(msg(a)==msg(b) for a,b in bad))
            if not hits[-1]:
                assert tuple(enc[r] for r in roles)==(center,leaf,leaf)
        assert (len(hits),hits.count(0),min(hits))==want
        print('roles',roles,'assignments, valid, minimum collisions',want)
    count=0
    for perm in permutations(range(3)):
        deg=[0]*3
        for i in (1,2):
            deg[perm[0]]+=1;deg[perm[i]]+=1
        for ix,x in enumerate(X):
            u=[0]*3
            for i,j in enumerate(perm):u[j]=x[i]
            bits=[localbit(k,h)for k,h in zip(u,deg)]
            assert tuple(bits[j]for j in perm)==(center[x[0]],leaf[x[1]],leaf[x[2]])
            for j,(p,q)in enumerate(Q):
                edges=[(perm[0],perm[1],p),(perm[0],perm[2],q)]
                assert calc(tuple(BASE[i]for i in u),3,edges)[0]==T[j][ix]
                count+=1
    print('All',count,'relabeled observations checked.')
if __name__=='__main__':
    main()
