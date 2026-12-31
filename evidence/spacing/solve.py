"""Information-only width inversion. Finite numeric prior, inexact binding search."""
import ctypes as ct
from itertools import product
from pathlib import Path
from random import Random
import numpy as np
from lab.spacing import check,fit,predict
from work.route import canonical,digest

SCALES = np.array(list(product(range(80,113),range(8,25),range(16,33))),dtype=np.int32)
BASE = ('Keep',[])
REPEAT = ('Repeat',[])
LAWS = ('Touch','Fuse')
I = ct.c_int
P = np.ctypeslib.ndpointer(np.int32,flags=('C_CONTIGUOUS','ALIGNED'))


def library(path):
    f = ct.CDLL(str(Path(path).resolve())).search
    f.restype = I
    f.argtypes = [I,P,I,P,I,I,I,ct.c_uint32,P]
    return f


def sequence(x):
    seq = np.zeros((len(x),17),np.int32)
    for i,w in enumerate(x):
        check(1<=len(w)<=16 and all(type(t) is int and 0<=t<36 for t in w))
        seq[i,0] = len(w)
        seq[i,1:len(w)+1] = np.asarray(w)//2
    return seq


def numeric(x,y):
    check(2<=len(x)==len(y)<=32 and x[:2]==[[0],[1]])
    v = np.abs(y)
    n = np.array([len(w) for w in x])
    b = np.array([sum(t%2 for t in w) for w in x])
    a,h,c = SCALES.T
    valid = ((a+4)//8==v[0]) & ((a+h+4)//8==v[1])
    a,h,c = SCALES[valid].T
    u = np.outer(a,n)+np.outer(h,b)+4
    j = (u-8*v)//c[:,None]
    ok = ((u-c[:,None]*j)//8==v) & (j>=0) & (j<n)
    stable = ok.all(axis=1)
    codes, support = np.unique(j[stable],axis=0,return_counts=True)
    return np.ascontiguousarray(codes,dtype=np.int32),support


def design(x,models):
    # Parallel reference for inference. The judge executes D01 on selected proposals.
    n = np.array([len(w) for w in x])
    g = np.zeros((len(x),n.max()),int)
    for i,w in enumerate(x):
        g[i,:len(w)] = np.asarray(w)//2
    b = [sum(t%2 for t in w) for w in x]
    e = np.array([a if len(a) else [0]*18 for k,a in models])
    fuse = np.array([k=='Fuse' for k,a in models])[:,None]
    j = np.zeros((len(models),len(x)),int)
    busy = np.zeros_like(j,bool)
    repeat = np.zeros(len(x),int)
    for i in range(1,n.max()):
        old = g[:,i-1]
        new = g[:,i]
        busy = (e[:,old]%3==e[:,new]//3) & ~(fuse & busy) & (i<n)
        j += busy
        repeat += (old==new) & (i<n)
    for i,(kind,_) in enumerate(models):
        if kind=='Repeat':
            j[i] = repeat
        elif kind=='Keep':
            j[i] = 0
    z = np.empty((*j.shape,3),int)
    z[:,:,0] = n
    z[:,:,1] = b
    z[:,:,2] = j
    return z


def search(fn,x,y,seed,buy=False):
    seq = sequence(x)
    codes, support = numeric(x,y)
    check(len(codes)>0)
    runs,steps = (8,512) if buy else (64,2048)
    models = [BASE,REPEAT]
    labels = ['library','library']
    metric = {}
    accepted = 0
    for op,states in [('anneal',steps)]+([] if buy else [('draw',1)]):
        for i,k in enumerate(LAWS):
            v = np.empty((runs,19),np.int32)
            kept = fn(len(x),seq,len(codes),codes,i,runs,states,seed+37*i+991*(states==1),v)
            check(0<=kept<=runs*(states-1))
            accepted += kept
            for d,*edges in v.tolist():
                metric[len(models)] = d
                models.append((k,edges))
                labels.append(op)
    z = design(x,models)
    dist = ((z[:,None,:,2]-codes[None])**2).sum(axis=2)
    best = dist.min(axis=1)
    check(all(best[i]==v for i,v in metric.items()))
    # For conflicting equally close fit classes prefer the broader numeric support.
    mass = (dist==best[:,None])@support
    order = sorted(range(len(models)),key=lambda i:(best[i],-mass[i],i))
    log = dict(codes=len(codes),scales=int(support.sum()),min=int(best.min()),
               exact=int((best==0).sum()),accepted=accepted,states=2*runs*steps,
               draws=0 if buy else 2*runs,retained=len(set((k,tuple(a)) for k,a in models)),
               table=digest(canonical([models,best.tolist(),mass.tolist()])))
    if buy:
        pool = [i for i in order if best[i]<=best.min()+4][:12]
        if len(pool)<2:
            pool = order[:2]
        return ([models[i] for i in pool],z[pool]), log
    first = lambda kind: next(i for i in order if labels[i]==kind)
    indices = dict(base=0,repeat=1,library=first('library'),single=2+(2+seed%2)*runs,
                   random=first('draw'),pooled=order[0],anneal=first('anneal'))
    log['selected'] = {k:int(best[i]) for k,i in indices.items()}
    return {k:models[i] for k,i in indices.items()},log


def line(r,runs):
    w = []
    for i in range(16):
        g = w[-1]//2 if runs and i and r.getrandbits(1) else r.randrange(18)
        w.append(2*g+r.getrandbits(1))
    return w


def choose(fn,x,y,r,seed):
    (pool,z), log = search(fn,x,y,seed,True)
    options = [line(r,i>=64) for i in range(128)]
    trial = design(options,pool)
    sign = 1 if sum(y)>=0 else -1
    pred = np.array([predict(b,fit(a,y),sign) for a,b in zip(z,trial)])
    rank = np.argsort(-pred.var(axis=0),kind='stable')
    ix = rank[:4].tolist()
    log.update(choice=ix,forecast=pred[:,ix].tolist(),models=pool,options=digest(canonical(options)),
               forecast_table=digest(canonical(pred.tolist())))
    return [options[j] for j in ix],log


def purchases(fn,ask,policy,key):
    r = Random(133000+key)
    x = [[0],[1]]
    y = [ask(w) for w in x]
    logs = []
    while len(x)<32:
        if policy=='active' and len(x)>=8:
            block, log = choose(fn,x,y,r,200000+key*64+len(x))
            logs.append(log)
        else:
            block = [line(r,policy=='runs')]
        x.extend(block)
        y.extend(ask(w) for w in block)
    return x,y,logs
