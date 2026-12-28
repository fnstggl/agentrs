"""Fit second moments from practice tasks. Test labels enter only via read()."""
import numpy as np
from scipy.optimize import nnls
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import science as sci

def basis(x,z):
    """Rotationally invariant positive semidefinite functions."""
    d = x.shape[1]
    t = x@z.T/d
    a = np.mean(x*x,axis=1)[:,None]
    b = np.mean(z*z,axis=1)
    u = t/np.sqrt((a+.001)*(b+.001))
    k = [np.ones_like(t),t,t*t,t**3,a*b,u,u*u,u**3]
    for scale in (.25,1.,4.):
        f = np.exp(-scale*np.maximum(a+b-2*t,0.))
        g = np.exp(-scale*np.maximum(a+b+2*t,0.))
        k.extend((.5*(f+g),.5*(f-g)))
    return np.stack(k)

def broad_task(seed, i):
    """The expanded practice distribution does not use either test equation.
    Each stratum has its own covariance estimated from samples. All are hidden at test.
    """
    group = i%10
    if group<3:
        return (*sci.world(seed,sci.PRACTICE[group]),group)
    rng = np.random.default_rng(seed)
    d = int(rng.integers(4,12))
    x = rng.normal(size=(80,d))
    z = x@rng.normal(size=(d,6))/np.sqrt(d)
    a,b,c = z.T[:3]
    if group==3:
        y = np.maximum(a,b)-np.maximum(c,0.)
    elif group==4:
        y = np.tanh(3*a)*np.tanh(3*b)+.5*c
    elif group==5:
        y = (a*b*c+.3*b)
    elif group==6:
        y = rng.normal(size=len(x))
    else:
        # Random smooth univariate functions on random directions.
        # Generate piecewise-linear splines at three resolutions.
        grid = np.linspace(-5,5,(9,19,41)[group-7])
        y = sum(np.interp(t,grid,rng.normal(size=len(grid))) for t in z.T)/2
    return x,y+.05*rng.normal(size=len(x)),group

def estimate(gram, xy, diag, totals, samples):
    heads = []
    for g,v,d,t,n in zip(gram,xy,diag,totals,samples):
        if n < 1:
            continue
        # Solve nonnegative moment regression via a Cholesky factor.
        root = np.linalg.cholesky(g + np.eye(len(g))*.1)
        a = nnls(root.T,np.linalg.solve(root,v))[0]
        energy = (a@d)/n
        nugget = max(.005*t/n, t/n-energy)
        heads.append(np.r_[a,nugget]/(energy+nugget))
    return np.array(heads)

def fit(seed,counts,broad=False):
    groups = 10 if broad else 3
    p = len(basis(np.ones((1,4)),np.ones((1,4))))
    gram = np.zeros((groups,p,p))
    xy = np.zeros((groups,p))
    diag = np.zeros_like(xy)
    totals = np.zeros(groups)
    samples = np.zeros(groups)
    rng = np.random.default_rng(seed)
    labels = 0
    for i in range(max(counts)):
        s = seed*100000+i
        if broad:
            x,y,g = broad_task(s, i)
        else:
            g = i%3
            x,y = sci.world(s,sci.PRACTICE[g])
        m = int(rng.integers(8,32))+24
        ids = rng.permutation(len(x))[:m]
        labels += m
        z,b = x[ids],y[ids]
        k = basis(z,z)
        tri = np.triu_indices(m,k=1)
        f = k[:,tri[0],tri[1]]
        target = b[tri[0]]*b[tri[1]]
        gram[g] += (f@f.T)/len(target)
        xy[g] += (f@target)/len(target)
        diag[g] += np.diagonal(k,axis1=1,axis2=2).mean(1)
        totals[g] += b@b/m
        samples[g] += 1
        if i+1 in counts:
            yield i+1,estimate(gram,xy,diag,totals,samples),labels

def read(heads,x,observed,return_weights=False):
    """First n rows are the evidence, remaining rows are unlabeled queries."""
    n = len(observed)
    if n==0:
        return np.zeros(len(x))
    k = np.tensordot(heads[:,:-1],basis(x,x[:n]),axes=1)
    cov = k[:,:n] + heads[:,-1,None,None]*np.eye(n)
    chol = np.linalg.cholesky(cov)
    z = np.linalg.solve(chol, np.broadcast_to(observed[None,:,None],(len(k),n,1)))
    al = np.linalg.solve(chol.transpose(0,2,1),z)
    logprob = -np.log(np.diagonal(chol,axis1=1,axis2=2)).sum(1) - (1+n/2)*np.log1p(.5*np.sum(z*z,axis=(1,2)))
    weights = np.exp(logprob-logprob.max())
    weights /= weights.sum()
    predictions = (k[:,n:]@al)[:,:,0]
    if return_weights:
        return predictions,weights
    return weights@predictions

def known(family,x,y):
    """Privileged affine predictor under true family. Fixed support only."""
    n = len(y)
    d = x.shape[1]
    a = np.mean(x*x,1)
    b = a[:n]
    t = x@x[:n].T/d
    q = a[:,None]+b
    if family=='switch':
        mu = np.zeros(len(x))
        k = t*(.5+np.arcsin(np.clip(t/np.sqrt(a[:,None]*b),-1.,1.))/np.pi)
    elif family=='wave':
        mu = np.exp(-a)
        k = np.exp(-2*q)*np.sinh(4*t)+np.exp(-q)*(np.cosh(2*t)-1.)
    elif family=='null':
        return np.zeros(len(x)-n)
    else:
        raise ValueError(family)
    return mu[n:] + k[n:]@np.linalg.solve(k[:n]+.0025*np.eye(n), y-mu[:n])

if __name__=='__main__':
    counts = (32,128,512,2048)
    models = {(b,c):h for b in (False, True) for c,h,_ in fit(851,counts,b)}
    for j,f in enumerate(('switch','wave')):
        rows = []
        for i in range(384):
            x,y = sci.world(723000000+10000*j+i,f)
            x = np.vstack((x[:32],x[64:]))
            p = [read(h,x,y[:32]) for h in models.values()]+[known(f,x,y[:32])]
            rows.append(np.mean((p-y[64:])**2,axis=1))
        print(f,np.mean(rows,axis=0).round(4))
