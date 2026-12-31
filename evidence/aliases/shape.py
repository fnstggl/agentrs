from collections import Counter
from itertools import permutations
from math import log2,comb
import json
X=tuple(sum(1<<u for u in range(32) if u>>i&1) for i in range(5))
FULL=(1<<32)-1
def family():
    check={}
    found={}
    visits=Counter()
    def classify(a,b,s,t,m,path):
        key=(a,b,s,t)
        if key in check and check[key]<=len(path):
            return
        keep=[j for j in range(m) if ((((s>> (1<<j))^s)|((t>>(1<<j))^t))&(FULL^X[j]))]
        def compact(order):
            q=[sum(((r>>p)&1)<<j for p,j in enumerate(order)) for r in range(1<<len(order))]
            return tuple(sum(((z>>bit)&1)<<n for n,bit in enumerate(q)) for z in (s,t))
        compressed,order=min((compact(order),order) for order in permutations(keep))
        sig=(a,b,len(keep),*compressed)
        witness=[[(i,j,order.index(r) if r in order else -1) for i,j,r in path]]
        if sig not in found or len(found[sig])>len(path):
            found[sig]=witness[0]
        check[key]=len(path)
    def walk(d,m,used,same,off,sub,listen,share,equal,path):
        visits[d]+=1
        classify(same&1,off&1,sub[0],share[0],m,path)
        if d==5:
            return
        for u in range(min(4,used+1)):
            extra=max(used,u+1)
            for value in (0,1):
                fill=value*FULL
                st=sub.copy()
                sh=share.copy()
                for i in range(4):
                    if listen[i]>=0 and listen[i]%4==u:
                        gate=X[listen[i]//4]
                        st[i]=(st[i]&~gate)|(fill&gate)
                    gate=equal[u][i]
                    sh[i]=(sh[i]&~gate)|(fill&gate)
                st[u]=fill
                rec=listen.copy()
                rec[u]=-1
                a=(same&~(1<<u))|(value<<u)
                b=(off&~(1<<u))|(value<<u)
                walk(d+1,m,extra,a,b,st,rec,sh,equal,path+[(u,-value-1,-1)])
            for v in range(min(4,extra+1)):
                if u==v:continue
                a=(same&~(1<<u))|(((same>>v)&1)<<u)
                st=sub.copy()
                st[u]=sub[v]
                rec=listen.copy()
                rec[u]=4*m+v
                sh=share.copy()
                sh[u]=share[v]
                eq=[r.copy() for r in equal]
                for i in range(4):
                    if i!=u: eq[i][u]=eq[u][i]=equal[i][v]&X[m]
                walk(d+1,m+1,max(extra,v+1),a,off,st,rec,sh,eq,path+[(u,v,m)])
    walk(0,0,1,0,0,[0]*4,[-1]*4,[0]*4,[[int(i==j)*FULL for i in range(4)] for j in range(4)],[])
    return found,visits

def shell(n,models):
    left=1<<n
    weight=0
    for j in range(n+1):
        take=min(left,models*comb(n,j))
        weight+=take*15**(n-j)
        left-=take
    return weight/(models*16**n)


def report():
    forms,work=family()
    return dict(counts={str(k):v for k,v in work.items()},
                shell={str(n):[shell(n,m) for m in (1247400,2494800)] for n in (14,30)},
                forms=[[list(k),v] for k,v in sorted(forms.items())])


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
