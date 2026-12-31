"""Independent Active menu, profiled colors, support and noisy response census."""
import argparse
import json
import math
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import numpy as np
if __package__:
    from .read_tape import verify
    from .read_world import HERE,archive,distance,fields,require,sha,signal
else:
    from read_tape import verify
    from read_world import HERE,archive,distance,fields,require,sha,signal

H=np.array([[int(i in c)for i in range(8)]for c in combinations(range(1,8),4)])
TABLE=np.array([[int((code>>j)&1)for j in range(4)]for code in range(16)])


def divider(x,y):
    a=(np.ravel(x)%16)[None,:]>=np.arange(1,16)[:,None]
    n=a.shape[1]
    mismatch=np.count_nonzero(a!=np.ravel(y),axis=1)
    loss=np.minimum(mismatch,n-mismatch)
    index=min(range(15),key=lambda j:(loss[j],abs(j-7),-j))
    return [index+1,0,[]],int(loss[index])


def decode(raw):
    require(len(raw)==18 and all(type(i)is int for i in raw))
    if raw[0]:
        require(not any(raw[1:]))
        return [raw[0],0,[]]
    t=[0,raw[1],[list(v)for v in zip(raw[2:10],raw[10:])]]
    fields(t)
    for j,p in enumerate(raw[3:10],1):
        require(distance(p,0)>=16 and all(distance(p,v)>=9 for v in raw[3:j+2]))
    return t


def profiled(spec,x,y,free=False):
    raw,state=signal(spec,x)
    if not spec[0]:
        d=np.bincount(state.ravel(),weights=1-2*np.ravel(y),minlength=8)
        # Positive orientation prefers earliest tied slots. Reversal prefers
        # latest tied slots. An exact orientation tie favors the original.
        if free:
            base=d<0
            rev=d>0
            base[0]=rev[0]=False
        else:
            base=H[(H@d).argmin()]
            rev=H[len(H)-1-(H[::-1]@d).argmax()]
        cheapest=np.sum(y)+d@base
        flipped=raw.size-np.sum(y)-d@rev
        require([t[1]for t in spec[2]]==(base if cheapest<=flipped else rev).tolist(),'color profile')
        require(min(cheapest,flipped)==min(np.count_nonzero(raw!=y),np.count_nonzero(raw==y)))
    errors=int(np.count_nonzero(raw!=y))
    return min(errors,raw.size-errors),int(errors*2>raw.size)


@lru_cache(None)
def menu(n):
    r=np.random.default_rng(991128+n)
    words=r.integers(256,size=(128,4))
    v=r.integers(16,size=(128,2))
    cols=[v[:,0]+v[:,1]*16]
    for dx in r.integers(-3,4,size=(3,128,2)):
        v=np.minimum(15,np.maximum(0,v+dx))
        cols.append(v[:,0]+v[:,1]*16)
    return np.vstack([words,np.stack(cols,axis=1)])


def predictions(raw,x):
    """Simultaneous queries of independent candidate devices."""
    matrix=np.asarray(raw)
    pos=matrix[:,2:10]
    color=matrix[:,10:]
    threshold=matrix[:,0,None]
    credit=matrix[:,1,None,None]
    state=np.zeros((len(raw),len(x)),dtype='i8')
    features=[]
    for q in np.asarray(x).T:
        cost=distance(pos[:,None,:],q[None,:,None])
        state=(cost-credit*(state[:,:,None]==np.arange(8))).argmin(axis=2)
        bits=np.take_along_axis(color,state,axis=1)
        features.append(np.where(threshold>0,q%16>=threshold,bits))
    return np.stack(features,axis=2).astype('u1')


def rank(features,mass):
    """Derive likelihood by per-bit products, then check the exact logged reduction."""
    code=features@np.array([1,2,4,8])
    diff=np.count_nonzero(TABLE[:,None,:]!=TABLE[None,:,:],axis=2)
    kernel=np.where(TABLE[:,None,:]==TABLE[None,:,:],.95,.05).prod(axis=2)
    votes=np.stack([(mass[:,None]*(code==v)).sum(axis=0)for v in range(16)],axis=1)
    prob=votes@kernel
    require(abs(prob.sum(axis=1)-1.).max()<1.e-12)
    h=-(np.log2(prob)*prob).sum(1)
    # Exact public ordering is needed for final arithmetic ties and digests.
    raw=(.05**diff*.95**(4-diff))[code]
    dense=(mass@raw.reshape(len(mass),-1)).reshape(-1,16)
    value=-(dense*np.log2(dense)).sum(1)
    require(np.max(abs(h-value))<1.e-11)
    return h,value


def inspect(t,n,stats):
    x,y=t['x'][:n],np.array(t['y'][:n])
    e=t['events'][n]
    bank=e['bank']
    require(len(bank)==25)
    log=e['work']
    require((log['chains'],log['count'],log['seed'],log['style'],log['force'],log['stop'])==
            (12,256,84506+n,0,True,False))
    require(log['cases']==24*256 and log['dividers']==15 and log['ticks']==(24*256+25)*4*n)
    require(0<=log['accepted']<=24*255 and log['sites']>=24*(7+255))
    require(sha(np.asarray(bank,dtype='<i4').tobytes())==log['proposals'])
    check=[decode(r)for r in bank]
    losses,flip=map(np.array,zip(*(profiled(s,x,y)for s in check)))
    require(losses.tolist()==log['errors'] and divider(x,y)==(check[0],int(losses[0])))
    require(all(not s[0] and s[1]==16*(j%2)for j,s in enumerate(check[1:])))
    penalties=losses.copy()
    penalties[0]-=4
    first={}
    for j,row in enumerate(bank):
        first.setdefault(tuple(row),j)
    order=sorted(first.values(),key=lambda j:(penalties[j],bank[j]))
    require(order==e['support'] and flip[order].tolist()==e['flip'])
    mass=np.exp((penalties[order[0]]-penalties[order])/1.8)
    mass/=mass.sum()
    require(mass.tolist()==e['mass'])
    words=menu(n)
    require(sha(words.astype('<i4').tobytes())==e['menu'])
    values=predictions([bank[j]for j in order],words)^flip[order,None,None]
    require(e['forecast_ticks']==values.size+4*len(order)*n)
    independent,entropy=rank(values,mass)
    selected=int(entropy.argmax())
    require(selected==e['index'] and words[selected].tolist()==t['x'][n])
    require(sha(entropy.tolist())==e['rank'] and entropy[selected]==e['entropy'])
    pred=mass@values[:,selected,:]*.90+.05
    require(np.max(abs(pred-e['forecast']))<1.e-12)
    stats['choices']+=1
    stats['nominated']+=len(bank)
    stats['dedup']+=len(order)
    stats['ties']+=int((entropy==entropy.max()).sum()>1)
    stats['rounding']+=int(independent.argmax()!=selected)
    stats['max_regret']=max(stats['max_regret'],float(independent.max()-independent[selected]))
    return [e['rank'],selected,log['proposals']]


def run(root):
    records=[]
    stats=Counter()
    for t in archive(root,'buy-active'):
        verify(t,'active')
        require(t['events'][:2]==[dict(forecast=[.5]*4)]*2)
        records.append([t['sha'],[inspect(t,n,stats)for n in range(2,32)]])
    return dict(sha=sha(records),stats=stats)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(run(p.parse_args().root),sort_keys=True,indent=2))
