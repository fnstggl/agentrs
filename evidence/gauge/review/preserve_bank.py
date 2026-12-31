"""Independent signed bank builder, fit features and ranking for the gauge study."""
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from gauge.review import gauge_source as src, gauge_vm as vm, induct_read as first

check = src.check
RANKS = ('both','early','misplaced','untrained')
OTHERS = ('likelihood','shortest','draw','untouched')
ROOT = Path('work/.cache/gauge/ranking')
CAL = np.asarray(vm.GRID)/100


def decode(i):
    check(0<=i<72,'program index')
    i,c = divmod(i,3)
    i,f = divmod(i,2)
    d,b = divmod(i,3)
    return [d,b,f,c]


def halve(v):
    return np.where(v<0,v//2,(v+1)//2)


def bank(source):
    original = np.array(source,np.int64).reshape(9,2,3)
    if original[8,0,0]<0:
        original[:,:,0] *= -1
    out = np.empty((72,9,2,3),np.int16)
    allowed = {}
    for i,slot in enumerate(out):
        d,b,f,c = decode(i)
        m,n = original[:,0,0],original[:,1,0]
        if d==1:
            n = m
        elif d==2:
            n = m = halve(m+n)
        elif d==3:
            m = n = np.full(9,18)
        slot[:,0,0] = m
        slot[:,1,0] = 0 if f else n
        carry = original[:,:,1]
        slot[:,:,1] = (carry,halve(carry),0)[b]
        if c==0:
            slot[:,:,2] = original[:,:,2]
        else:
            slot[:,:,2] = 0
            if c==2:
                slot[:,1,2] = halve(m)
        allowed.setdefault(slot.tobytes(),i)
    return out.reshape(72,18,3),np.array(list(allowed.values()))


def all_states(weights,words):
    # Generate transitions in terms of the normalized latent integer, with
    # a full reset at the launch of every word.
    x = np.asarray(words)
    z = np.empty((72,*x.shape),np.int16)
    curve = first.functions()[1]
    last = np.zeros((72,len(x)),np.int64)
    inputs = np.arange(36)
    a,b,c = np.moveaxis(weights[:,inputs//2],-1,0)
    sign = np.where(inputs&1,1,-1)
    additive = 32*a*sign
    slope = b+c*sign
    for i,token in enumerate(x.T):
        last = curve[3072+additive[:,token]+slope[:,token]*last]
        z[:,:,i] = last
    return z


def calibrate(z,y):
    # Count negative and positive observations separately per site estimate.
    idx = z.reshape(72,-1).astype(int)+32
    positive = np.asarray(y).reshape(-1).astype(bool)
    negative = np.zeros((72,65),float)
    yes = np.zeros_like(negative)
    for selector,dest in ((positive,yes),(~positive,negative)):
        np.add.at(dest,(np.arange(72)[:,None],idx[:,selector]),1.)
    p = CAL[:,0]+np.arange(-32,33)[:,None]*(CAL[:,1]/32)
    loglik = yes@np.log(p)+negative@np.log1p(-p)
    largest = loglik.max(1)
    v = np.exp(loglik-largest[:,None])
    norm = v.sum(1)
    marginal = (largest+np.log(norm/6))/idx.shape[1]
    return (v/norm[:,None])@CAL,marginal


def apply(z,head):
    return head[:,0,None,None]+z*(head[:,1,None,None]/32)


def columns(weights,allowed,x,y,z):
    h,ll = calibrate(z,y)
    p = apply(z,h)
    err = y-p
    delta = p-p[:1]
    old,previous = np.zeros_like(p),np.zeros_like(p)
    old[:,:,1:] = z[:,:,:-1]/32
    previous[:,:,1:] = err[:,:,:-1]
    polarity = np.where(h[:,1]>=0,1,-1)
    sign = np.where(x&1,1,-1)
    second = (x&2)>0
    average = lambda q: q.reshape(72,-1).mean(1)
    width = (weights!=0).sum((1,2))
    moments = [
        ll,ll-ll[0],h[:,0],np.abs(h[:,1]),average(err**2),average(np.abs(err)),
        average(err*previous),average(old*err)*polarity,average(sign*err)*polarity,
        average(sign*old*err),average(np.abs(delta)),average(np.abs(z))/32,
        average(z==0),average((z!=0)&(old==0)),width/54,average(delta**2),
        average((p-.5)**2),average((z/32-old)**2)]
    for mask in (second,~second):
        moments.extend([average(mask*err**2),average(mask*old*err)*polarity,
            average(mask*err*previous),average(mask*np.abs(delta)),
            average(mask*np.abs(z))/32,average(mask*err*old*sign)])
    for parity in (0,1):
        for terms in (weights[:,parity::2]/16).transpose(2,0,1):
            moments.extend([terms.mean(1),np.abs(terms).mean(1),terms.std(1)])
    same = (x[:,1:]//4==x[:,:-1]//4)
    stable = (sign[:,1:]==sign[:,:-1])
    unchanged = y[:,1:]==y[:,:-1]
    observable = np.array([second.mean(),same.mean(),stable.mean(),(x>=32).mean(),
                           y.mean(),(unchanged==stable).mean(),len(allowed)/72])
    codes = np.zeros((72,12))
    for i,v in enumerate(map(decode,range(72))):
        codes[i,np.array([0,4,7,9])+v] = 1
    features = np.column_stack([*moments,np.tile(observable,(72,1)),codes]).astype(np.float32)
    check(features.shape==(72,67) and np.isfinite(features).all(),'summary')
    return features,ll,width


def parameter_hash(arrays):
    return src.sha(b''.join(k.encode()+arrays[k].tobytes() for k in sorted(arrays)))


def initial(g):
    torch.manual_seed(10019+g)
    arrays = {}
    for k,n,m in ((0,67,48),(2,48,16),(4,16,1)):
        r = 1/math.sqrt(n)
        arrays[f'{k}.weight'] = torch.empty((m,n)).uniform_(-r,r).numpy()
        arrays[f'{k}.bias'] = torch.empty(m).uniform_(-r,r).numpy()
    return arrays


@lru_cache(1)
def records():
    rows = json.loads(gzip.decompress((src.FOLDER/'ranking.json.gz').read_bytes()))
    check([r['group'] for r in rows]==list(range(8)),'rank history')
    return rows


def load(root,g):
    start = initial(g)
    saved = records()[g]['methods']
    models = {}
    for m in RANKS[:3]:
        r = saved[m]
        check(r['start']==parameter_hash(start),'initial selector')
        with np.load(root/f'{g}-{m}.npz',allow_pickle=False) as z:
            arrays = {k:z[k] for k in z.files if k not in ('mu','sd')}
            mean,std = z['mu'],z['sd']
        check(arrays.keys()==start.keys() and all(p.shape==start[k].shape and p.dtype==np.float32
              and np.isfinite(p).all() for k,p in arrays.items()),'parameter shape')
        check(r['net']==parameter_hash(arrays) and r['scaling']==src.sha(mean.tobytes()+std.tobytes())
              and mean.shape==std.shape==(67,) and (std>=.001).all(),'ranker lock')
        models[m] = arrays,mean,std
    models['untrained'] = start,*models['both'][1:]
    return models


def scores(features,model):
    arrays,mu,sd = model
    q = torch.from_numpy(np.clip((features-mu)/sd,-8,8))
    for k in (0,2,4):
        q = F.linear(q,torch.from_numpy(arrays[f'{k}.weight']),torch.from_numpy(arrays[f'{k}.bias']))
        if k<4:
            q = F.silu(q)
    return q.numpy().ravel()


def reconstruct(source,x,y,record,g,models):
    weights,ids = bank(source['weights'])
    z = all_states(weights,x)
    features,ll,length = columns(weights,ids,np.asarray(x),np.asarray(y),z)
    check(record['prior']==source['sha'] and record['allowed']==ids.tolist(),'source or deduplication')
    check(record['projections']==src.sha(weights.tobytes()) and record['states']==src.sha(z.tobytes()),
          'coefficients and paid runs')
    check(record['ll']==ll.tolist() and record['terms']==length.tolist(),'likelihood or length')
    check(record['descriptors']==src.sha(features.tobytes()),'ranking features')
    check(set(record['ranking'])==set(RANKS),'ranker membership')
    selected = {}
    for m in RANKS:
        r = record['ranking'][m]
        seal = records()[g]['methods'][m]['net'] if m!='untrained' else 'random-'+str(g)
        check(r['sha']==seal,'selector provenance')
        pred = np.array(r['scores'])
        if models is not None:
            check(np.array_equal(pred,scores(features,models[m])),('rank scores',g,m))
        check(pred.shape==(72,) and np.isfinite(pred).all(),'selector output')
        selected[m] = int(ids[pred[ids].argmax()])
    selected.update(likelihood=int(ids[ll[ids].argmax()]),shortest=int(ids[length[ids].argmin()]),
                    draw=int(ids[src.stream(44127+len(x)).integers(len(ids))]),untouched=0)
    check(record['chosen']==selected,'selected token')
    return weights,ids,selected,z
