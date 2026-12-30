"""Development host. Opaque endpoints, one binary compatibility result per purchase."""
import numpy as np

def history(seed):
    r=np.random.default_rng([seed,32])
    def side():
        assignments=np.array([r.permutation(np.repeat(np.arange(4),4)) for _ in range(3)])
        cuts=[]
        for _ in range(96):
            u=assignments[r.integers(3)]
            cuts.append(np.isin(u,r.choice(4,2,replace=False)).astype(int))
        return assignments,np.array(cuts)
    return side(),side()

def problem(seed,i):
    (l,a),(r,b)=history(seed)
    g=np.random.default_rng([seed,i,73])
    old=a[g.integers(len(a))]
    kind=('aligned' if i<8 else 'crossed' if i<12 else 'keep' if i<14 else 'relabel')
    if i<12:
        def split(d):
            j,k=g.choice(len(d),2,replace=False)
            if i<8:
                return d[j]
            # A role built from separate causes. Do not reject accidental collisions.
            return 2*(d[j]//2)+d[k]%2
        u,v=split(l),split(r)
        while True:
            tab=g.integers(2,size=(4,4))
            if all(len(np.unique(w,axis=0))==4 for w in (tab,tab.T)):
                break
        truth=tab[u[:,None],v[None,:]]
    else:
        truth=np.repeat((old^(kind=='relabel'))[:,None],16,axis=1)
        u,v=old,np.zeros_like(old)
    p,q=g.permutation(16),g.permutation(16)
    grid=p[:,None]*16+q[None,:]
    sale=g.permutation(grid[:12,:12].ravel())
    test=grid[12:,12:].ravel()
    other=np.r_[grid[:12,12:].ravel(),grid[12:,:12].ravel()]
    return (a,b,sale,test,other),truth.ravel(),(kind,u,v)
