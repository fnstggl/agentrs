from explore import *
for t in range(16,40):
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
    print('cap',t+1,'open',sum(len(r)>1 for r in v),'largest',max(map(len,v)))
    if len(v)==len(D):break
