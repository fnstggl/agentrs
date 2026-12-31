"""Conditional upper bounds with a partial-membership disclosure."""
from itertools import combinations
from pathlib import Path
from hashlib import sha256
import ctypes
import gzip
import json
import os
import time
import resource
import numpy as np

BUYERS = ('active','rival','plain','pairs','star')
M = 214414200
N = 1<<17
LIMIT = 196608
NUM = 4*512
LAWS = ('Issue','Extend')


def archive(name):
    with gzip.open(Path('fares')/(name+'.json.gz')) as f:
        return json.load(f)


def digest(x):
    return sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def make_goals(g):
    r=np.random.default_rng([61210,g])
    a=r.integers(24,size=(256,12))*4+r.integers(4,size=(256,12))
    b=r.integers(24,size=(256,16))
    delays=r.integers(3,size=b.shape)
    copy=r.random(b.shape)<.40
    for i in range(1,16):
        b[:,i]=np.where(copy[:,i],b[:,i-1],b[:,i])
    return a,4*b+delays


def specimen(g):
    r=np.random.default_rng(g)
    r.integers(1,24)
    sign=1-int(r.integers(2))*2
    full=r.permutation(24).reshape(4,6).tolist()
    shown=[v[:t] for v,t in zip(full,(1,2,2,2))]
    errors=np.random.default_rng([61209,g])
    delta=(errors.random(32)<.1)*errors.integers(1,9,size=32)
    return full,shown,sign,delta


def bits(s):
    return sum(1<<i for i in s)


def paid(groups,x,extend):
    color={i:j for j,b in enumerate(groups) for i in b}
    def one(w):
        last=[-10]*4
        t=n=0
        for z in w:
            t += 1+int(z)%4
            j=color[int(z)//4]
            hit=t-last[j]<=3
            n+=int(not hit)
            if extend or not hit:
                last[j]=t
        return n
    return np.asarray([one(w) for w in x],dtype=np.uint8)


def universe(shown):
    free=sorted(set(range(24))-set(sum(shown,[])))
    assert len(free)==17
    masks=[]
    keys=[]
    for j,v in enumerate(shown):
        for s in combinations(range(17),6-len(v)):
            masks.append(bits(v)+bits(free[i] for i in s))
            keys.append(N*j+bits(s))
    return np.asarray(masks,dtype=np.int32),np.asarray(keys,dtype=np.int32),free


def charges(masks,x,extend):
    # Additive group contributions, computed without the other memberships.
    x=np.asarray(x,dtype=np.int32)
    total=np.zeros((len(masks),len(x)),dtype=np.uint8)
    for lo in range(0,len(x),32):
        v=x[lo:lo+32]
        t=(v%4+1).cumsum(1,dtype=np.uint8)
        until=np.zeros((len(masks),len(v)),dtype=np.uint8)
        charge=total[:,lo:lo+len(v)]
        for i in range(x.shape[1]):
            seen=(masks[:,None] & (1<<(v[:,i]//4)))!=0
            fresh=seen & (t[:,i]>until)
            charge+=fresh
            until=np.where(seen if extend else fresh,t[:,i]+3,until)
    return total


def prep(shown,goals,extend):
    masks,keys,free=universe(shown)
    lookup=np.full(4*N,-1,dtype=np.int32)
    lookup[keys]=np.arange(len(keys),dtype=np.int32)
    costs=np.column_stack([charges(masks,v,extend) for v in goals])
    return masks,keys,free,lookup,costs


def count(costs,keys,obs,clean,lim=LIMIT):
    table=np.zeros((4*N,16),dtype=np.uint8)
    table[keys]=costs
    hist=np.zeros(17,dtype=np.uint32)
    cells=np.empty((17,lim,3),dtype=np.uint32)
    same=np.zeros(7,dtype=np.uint32)
    lib=ctypes.CDLL(os.environ['FARE_CENSUS'])
    fn=lib.census
    fn.argtypes=[ctypes.c_void_p]*4+[ctypes.c_uint32]+[ctypes.c_void_p]*2
    fn.restype=None
    assert obs.shape==clean.shape==(16,) and obs.dtype==clean.dtype==np.uint8
    assert obs.flags.c_contiguous and clean.flags.c_contiguous
    fn(table.ctypes.data,obs.ctypes.data,hist.ctypes.data,cells.ctypes.data,
       lim,clean.ctypes.data,same.ctypes.data)
    assert int(hist.sum())==M and same[0]>0
    return hist.tolist(),cells,same


def names(lookup,abc):
    a,b,c=abc.T
    d=(N-1)^a^b^c
    assert not ((a&b)|(a&c)|(b&c)).any()
    rows=lookup[np.stack((a,N+b,2*N+c,3*N+d))]
    assert rows.min()>=0
    return rows


def add(table,rows):
    i,j,k,l=rows
    return table[i]+table[j]+table[k]+table[l]


def bound(hist,cells,lookup,fit,obs,costs):
    # Exact integer minimum on a high-weight subset. Omitted terms are nonnegative.
    W=sum(72**h*n for h,n in enumerate(hist))
    kept=loss=0
    mass=[0]*len(hist)
    bins=[]
    for h in reversed(range(17)):
        used=min(hist[h],cells.shape[1])
        if used*72**h*100000 < W:
            continue
        tally=np.zeros((512,17),dtype=np.int64)
        for lo in range(0,used,2048):
            rows=names(lookup,cells[h,lo:min(lo+2048,used)])
            assert np.all(np.count_nonzero(add(fit,rows)==obs,1)==h)
            z=add(costs,rows)+np.arange(512,dtype=np.int32)*17
            tally+=np.bincount(z.ravel(),minlength=512*17).reshape(512,17)
        kept+=used*72**h
        mass[h]=used
        bins.append((72**h,tally))
        if kept*1000000>=W*999999:
            break
    penalty=np.minimum(4,np.abs(np.arange(17)[:,None]-np.arange(17)))
    weighted=np.zeros((512,17),dtype=object)
    for weight,tally in bins:
        weighted+=(tally@penalty).astype(object)*weight
    loss=int(weighted.min(axis=1).sum())
    return dict(normalizer=W,min_loss=loss,retained=kept,terms=mass,
                upper=(NUM*W-loss)/(NUM*W),omitted=1-kept/W)


def example(same,full,shown,free,x,goals,extend):
    out=dict(size=int(same[0]))
    for abc in same[1:].reshape(2,3)[:same[0]]:
        extra=[*abc.tolist(),int((N-1)^abc[0]^abc[1]^abc[2])]
        alt=[sorted(j+[v for i,v in enumerate(free) if (s>>i)&1]) for j,s in zip(shown,extra)]
        if alt==list(map(sorted,full)):
            continue
        assert np.array_equal(paid(alt,x[:16],extend),paid(full,x[:16],extend))
        z=np.concatenate([paid(full,u,extend).astype(int)-paid(alt,u,extend) for u in goals])
        diff=np.flatnonzero(paid(alt,x,extend)!=paid(full,x,extend))
        out.update(alternative=alt,first_separation=int(diff[0]+1) if len(diff) else None,
                   twin_cap=1-np.minimum(4,np.abs(z)).sum()/(2*NUM))
        break
    assert (out['size']>1)==('alternative' in out)
    return out


def bind(records):
    assert len(records)==40
    d={(r['g'],r['k']):r for r in records}
    assert len(d)==len(records)
    return d


def compare(r,grades,full,sign,desired,delta):
    g,k=r['g'],r['k']
    x,y=r['x'],r['y']
    assert (grades['g'],grades['k'])==(g,k)
    assert len(x)==len(y)==32 and digest([x,y])==r['sha']==grades['sha']
    clean=paid(full,x,k=='Extend')
    assert np.array_equal((clean+delta)%9*sign,y)
    q=[]
    for method,t in (('rival',16),('rival',32),('rival-cold',32)):
        u=grades['arms'][method][str(t)]
        v=np.frombuffer(bytes.fromhex(u['features']),dtype=np.uint8).astype(int)
        assert u['prefix']==digest([x[:t],y[:t]]) and u['head'] in [-1,1]
        assert u['q']==(1-np.minimum(4,np.abs(v*u['head']-desired)).sum()/NUM if u['ok'] else 0.)
        q.append(u['q'])
    return clean,q


def average(rows,key):
    return sum(r[key] for r in rows)/len(rows)


def summary(rows):
    z={}
    for b in BUYERS:
        z[b]={}
        for k in LAWS:
            v=[r for r in rows if r['buyer']==b and r['law']==k]
            assert len(v)==8
            z[b][k]=dict(bound=average(v,'upper'),missed=average(v,'omitted'),
                         identical=sum(r['paired']['size']>1 for r in v),
                         fresh_above=sum(r['observed'][2]>r['upper'] for r in v),
                         observed=np.asarray([r['observed'] for r in v]).mean(0).tolist())
    return z


def main():
    begin=time.process_time()
    buys={b:bind(archive('buy-'+b)) for b in BUYERS}
    grades={b:bind(archive('grade-alt-'+b)) for b in BUYERS}
    rows=[]
    collisions=[]
    by_key={}
    for g in sorted(set(z[0] for z in buys['active'])):
        full,shown,sign,delta=specimen(g)
        goals=make_goals(g)
        for k in LAWS:
            extend=k=='Extend'
            masks,keys,free,lookup,costs=prep(shown,goals,extend)
            gold=np.concatenate([paid(full,w,extend).astype(int) for w in goals])*sign
            for b in BUYERS:
                r=buys[b][g,k]
                clean,q=compare(r,grades[b][g,k],full,sign,gold,delta)
                x,y=r['x'],r['y']
                pid=digest([x[:16],y[:16]])
                if pid in by_key:
                    a,h,p,words,z=by_key[pid]
                    assert words==[x[:16],y[:16]]
                    c=dict(first=[a,h,p],second=[b,g,k])
                    if g==h:
                        c['twin_cap']=1-np.minimum(4,np.abs(gold-z)).sum()/(2*NUM)
                    collisions.append(c)
                else:
                    by_key[pid]=b,g,k,[x[:16],y[:16]],gold
                fit=charges(masks,x[:16],extend)
                obs=np.array(list(map(abs,y[:16])),dtype=np.uint8)
                hist,cells,same=count(fit,keys,obs,clean[:16])
                item=bound(hist,cells,lookup,fit,obs,costs)
                witness=example(same,full,shown,free,x,goals,extend)
                rows.append(dict(g=g,law=k,buyer=b,prefix=pid,shown=shown,observed=q,
                                 paired=witness,hist=hist,**item))
    return dict(cases=rows,summary=summary(rows),observed_collisions=collisions,
                completed=len(rows)*M,cpu=time.process_time()-begin,
                rss_kib=resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    print(json.dumps(main(),sort_keys=True,separators=(',',':')))
