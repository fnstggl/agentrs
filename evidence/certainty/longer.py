from lab.certainty import *
from collections import Counter
G,Y,N=generate(4)
D,_=responses(G,Y,9)
v=[np.arange(len(D))]
for t in range(16):
    nv=[]
    for r in v:
        if len(r)==1:
            nv.append(r)
            continue
        X=D[r]
        z=X.sum(0,dtype=int)
        pick=np.abs(len(r)-2*z).argmin()
        p=X[:,pick].astype(bool)
        assert p.any() and not p.all()
        nv.extend((r[p],r[~p]))
    v=nv
    if t==7:print('after 8:',len(v),min(map(len,v)),max(map(len,v)))
print('after 16:',Counter(map(len,v)))
print('uncovered',Counter(len(r) for r in v if len(r)>2 and joint(G[r],16) is None))
