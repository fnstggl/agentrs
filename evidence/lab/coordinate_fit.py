"""Fit a binary representation by minimizing variation of historical outputs
between neighbors. State names and past task order carry no semantics."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .coordinates import canonical
from .graph import check


def learn(Y,seed,starts=6):
    n=len(Y)
    d=int(np.log2(n))
    check(2**d==n)
    # Equal code capacity for the original and the induced machine.
    cube=(np.arange(n)[:,None]>>np.arange(d))&1
    adj=((cube[:,None]!=cube[None]).sum(2)==1).astype(np.int64)
    D=(Y[:,None]!=Y[None]).sum(2)
    rng=np.random.default_rng(seed)
    # Strong conventional initialization: whiten, symmetric FastICA,
    # minimum-cost one-to-one rounding.
    X=np.linalg.svd(Y-Y.mean(0),full_matrices=False)[0][:,:d]*np.sqrt(n)
    best=float('inf')
    linear_best=float('inf')
    records=[]
    def energy(z):
        return int((D*adj[z][:,z]).sum()//2)
    for j in range(starts):
        W=np.linalg.qr(rng.normal(size=(d,d)))[0]
        for step in range(40):
            u=X@W
            g=np.tanh(u)
            M=X.T@g/n-W*(1-g*g).mean(0)
            a,_,b=np.linalg.svd(M,full_matrices=False)
            W=a@b
        z=linear_sum_assignment(-(X@W)@(2*cube.T-1))[1]
        before=energy(z)
        if before<linear_best:
            linear_best=before
            baseline=z.copy()
        log=[]
        for it in range(128):
            # All pair swaps. Remove the i,j edge from both hypothetical
            # costs because its contribution stays unchanged after exchange.
            A=adj[z][:,z]
            V=D@A
            delta=V+V.T-V.diagonal()[:,None]-V.diagonal()[None,:]+2*D*A
            x,y=np.unravel_index(delta.argmin(),delta.shape)
            if delta[x,y]>=0:
                break
            z[x],z[y]=z[y],z[x]
            log.append((int(x),int(y),int(delta[x,y])))
        after=energy(z)
        check(before+sum(row[2] for row in log)==after)
        records.append(dict(before=before,after=after,swaps=log,offers=(len(log)+1)*n*(n-1)//2))
        if after<best:
            answer=z.copy()
            best=after
    return canonical(cube[answer]),canonical(cube[baseline]),records


def practice(z,rng,n,exclude_balanced=False):
    tasks=[]
    for _ in range(n):
        table=rng.integers(0,2,8)
        while exclude_balanced and int(table.sum()) in (0,4,8):
            table=rng.integers(0,2,8)
        inputs=rng.choice(6,3,replace=False)
        tasks.append(table[z[:,inputs]@np.array([1,2,4])])
    return np.stack(tasks,axis=1)
