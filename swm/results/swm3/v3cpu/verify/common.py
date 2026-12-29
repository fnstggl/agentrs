import json,os,numpy as np
from scipy import stats
R='/home/user/agentrs/swm/results/swm3/v3cpu/'
def load(n):
    d=R+f'runs/{n}/'; out=[]
    for f in sorted(os.listdir(d)):
        if f.endswith('.jsonl'):
            out+=[dict(json.loads(l),job=f[:-6]) for l in open(d+f)]
    return out
def t(x,conf=.95):
    x=np.asarray(x,float); n=len(x); m=x.mean(); h=stats.t.ppf(.5+conf/2,n-1)*x.std(ddof=1)/n**.5
    return m,m-h,m+h
def s(v): return f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
def boot(x,groups,B=4000,seed=0):
    """hierarchical bootstrap: x values, groups list of tuples outer->inner"""
    r=np.random.default_rng(seed); tree={}
    for v,g in zip(x,groups):
        d=tree
        for k in g[:-1]: d=d.setdefault(k,{})
        d.setdefault(g[-1],[]).append(v)
    def draw(d):
        if isinstance(d,list): return np.mean(d)
        k=list(d); return np.mean([draw(d[k[i]]) for i in r.integers(0,len(k),len(k))])
    b=[draw(tree) for _ in range(B)]
    return np.mean(x),*np.percentile(b,[2.5,97.5])
