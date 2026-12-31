"""Convert actual prices to uncertain comparison evidence using induced local updates."""
import json
from functools import lru_cache
from itertools import groupby,product
from pathlib import Path
import numpy as np
from lab.allot_rule import grid
from lab.allot import refit

BITS = np.array(list(product(range(2),repeat=3)),dtype=np.int16)


@lru_cache(None)
def rules(n=10000,mode='trained'):
    path = Path(__file__).with_name('discovery.json')
    pair = json.loads(path.read_bytes())['results'][str(n)][mode]['rules']
    return tuple(map(tuple,pair))


def signs(ids):
    return (2*((np.asarray(ids,np.int32)[...,None]>>np.arange(16))&1)-1).astype(np.float32)


def code(i,j):
    return (255^i)|(j<<8)


def price(y):
    z = np.asarray(y,float)
    z = z*(1 if z[0]>=0 else -1)
    scales = np.linspace(2.,3.,101)
    view = (z[None,:]-z[0])/scales[:,None]
    cells = np.rint(view).clip(0,6)
    cells[:,0] = 0
    cells[:,1] = cells[:,1].clip(0,1)
    errors = z-cells*scales[:,None]
    best = int(np.var(errors,axis=1).argmin())
    a,b = refit(cells[best],z)
    return z,a,max(2.,min(3.,b))


@lru_cache(1024)
def lookup(rules,column,sizes):
    mask = np.zeros((len(BITS),8,sum(sizes)),np.uint8)
    row = np.repeat(BITS[:,:len(sizes)],sizes,axis=1)
    mask[:,:sum(sizes)] = row[:,:,None] if column else row[:,None,:]
    return np.stack([grid(r,mask) for r in rules])


def unit(item):
    a,b = item
    if len(a)!=len(b) or not a or min(len(set(a)),len(set(b)))!=1:
        return None
    runs = [(code(i,j),sum(1 for _ in g)) for (i,j),g in groupby(zip(a,b))]
    if len(runs)>3 or len({p for p,_ in runs})!=len(runs):
        return None
    ids,sizes = zip(*runs)
    return ids+(ids[-1],)*(3-len(ids)),len(set(b))==1,sizes


def generic(rules,item):
    # Other schedules can couple many signs. Approximate them by a fixed
    # prior sample, keeping three comparisons with high count covariance.
    req,slots = item
    rng = np.random.default_rng(9031)
    w = rng.integers(-64,65,size=(16,1536))
    matrix = np.array([[code(i,j) for j in slots] for i in req])
    all_codes,index = np.unique(matrix,return_inverse=True)
    mask = (signs(all_codes)@w>=0)
    x = np.zeros((1536,8,len(slots)),np.uint8)
    x[:,:len(req),:] = mask[index.reshape(matrix.shape)].transpose(2,0,1)
    totals = np.stack([grid(r,x) for r in rules])
    power = np.max(abs(mask@(totals-totals.mean(1,keepdims=True)).T),axis=1)
    idx = np.argsort(-power,kind='stable')[:3]
    idx = np.resize(idx,3)
    pat = np.array([4,2,1])@mask[idx]
    return all_codes[idx],totals,pat


def encode(x,y,bank):
    z,a,b = price(y)
    ids = []
    potentials = []
    logmass = np.zeros(len(bank))
    fallback = 0
    units = 0
    for q,value in zip(x[1:],z[1:],strict=True):
        short = unit(q)
        if short:
            cols,column,sizes = short
            counts = lookup(bank,column,sizes)
            labels = None
        else:
            cols,counts,labels = generic(bank,q)
            fallback += 1
        ids.append(cols)
        units += counts.size
        logp = -.5*((value-a-b*counts)/.28)**2
        like = np.exp(np.maximum(-48.,logp))
        if labels is not None:
            like = np.stack([np.bincount(labels,weights=l,minlength=8) for l in like])
            like = like*(8/len(labels))+1e-15
        logmass += np.log(like.mean(1))
        potentials.append(like/like.sum(1,keepdims=True))
    v = np.stack(potentials,axis=1)
    info = dict(mass=logmass.tolist(),meter=[a,b],generic=fallback,entries=units)
    return np.asarray(ids,np.int32),v.astype(np.float32),info


def practice(x,y,bank):
    ids,p,info = encode(x[:24],y[:24],bank)
    j = int(np.argmax(info['mass']))
    q = np.array([code(a[0],b[0]) for a,b in x[24:]],np.int32)
    label = (np.abs(y[24:])-abs(y[0])>6).astype(np.float32)
    return ids,p[j],q,label
