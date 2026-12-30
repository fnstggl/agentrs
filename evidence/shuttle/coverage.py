"""Independent four-press design. No acquisition-side access to a device."""
from collections import Counter
from functools import lru_cache
from itertools import permutations,product
from math import prod
from random import Random

import numpy as np

from lab.graph import check

MASKS=tuple(u for u in range(256) if u.bit_count()==4)
PAIRS=tuple(product(range(3),repeat=2))
ALL=(1<<40320)-1


def _data(rows):
    check(2<=len(rows)<=32 and [r[0] for r in rows[:2]]==[0,255])
    flip=rows[0][2][0]
    out=[]
    for i,(u,w,r) in enumerate(rows):
        check(type(u) is int and 0<=u<256 and len(w)==len(r)==4)
        check(all(type(x) is int and 0<=x<3 for x in w))
        check(all(type(b) is int and b in (0,1) for b in r))
        bits=tuple(y^flip for y in r)
        if i<2:
            check(tuple(w)==(0,1,2,0) and bits==(i,)*4)
        else:
            out.append((u,tuple(w),bits))
    return flip,out


@lru_cache(1)
def _fixed():
    # Equal partitions of the previous codes. Every pair gets three
    # independent cuts, and the first pass also resolves single buttons.
    rng=Random("shuttle ordered pairs")
    out=[]
    for lap in range(3):
        for gap in range(3):
            for x in range(3):
                y=(x+gap)%3
                z=(y+gap+lap)%3
                w=(z+gap+2*lap+1)%3
                key=(x,y) if lap else (x,)
                deck=[u for u,q in out if q[:len(key)]==key]
                out.append((rng.choice(_balanced(tuple(deck))),(x,y,z,w)))
    for x in range(3):
        out.append((rng.choice(MASKS),(x,(x+1)%3,(x+2)%3,x)))
    return tuple(out)


@lru_cache(4096)
def _balanced(deck):
    parts=[255]
    for u in deck:
        parts=[q for v in parts for q in (v&u,v&~u) if q]
    return tuple(u for u in MASKS if all(v.bit_count()<2 or
                      2*(v&u).bit_count()==v.bit_count() for v in parts))


def fixed(rows):
    check(2<=len(rows)<32)
    return _fixed()[len(rows)-2]


@lru_cache(1)
def _universe():
    table=np.array(list(permutations(range(8))),dtype=np.uint8)
    inv=np.argsort(table,axis=1).astype(np.uint8)
    flat=tuple(tuple(int.from_bytes(np.packbits(table[:,i]==j,bitorder="little").tobytes(),"little")
                     for j in range(8)) for i in range(8))
    ids=np.lexsort(inv[:,::-1].T).astype(np.uint16)
    masks=np.arange(256,dtype=np.uint8)
    move=np.zeros((40320,256),dtype=np.uint8)
    for i in range(8):
        move|=((masks>>table[:,i,None])&1)<<i
    return table,ids,move,flat


@lru_cache(4096)
def _ones(inverse,i,u):
    cells=_universe()[3]
    return sum((cells[j][i] if inverse else cells[i][j]) for j in range(8) if u>>j&1)


def _possible(rows):
    # A branch fixes output sources for ordinary first presses, and
    # both source directions for a special button. Its first two replies
    # now factor by the FIRST permutation, including a reversed second press.
    by=[[z for z in rows if z[1][0]==x] for x in range(3)]
    def allowed(obs):
        possible=255
        for u,w,y in obs:
            possible &= u if y[0] else u^255
        return tuple(i for i in range(8) if possible>>i&1)
    regular=[allowed(obs) for obs in by]
    for origin in product(*regular):
        yield 0,-1,-1,origin,-1
        for s,t in permutations(range(3),2):
            for inv in ([0] if origin[s]==0 else range(1,8)):
                yield 1,s,t,origin,inv
    for s in range(3):
        for t in range(8):
            choices=regular.copy()
            choices[s]=allowed(v for v in by[s] if not v[0]>>t&1)
            inverses=allowed(v for v in by[s] if v[0]>>t&1)
            for origin in product(*choices):
                for inv in inverses:
                    if (inv==0)==(origin[s]==0):
                        yield 2,s,t,origin,inv


def _space(rows,stats,limit):
    cells=_universe()[3]
    out=[]
    for b,(kind,s,t,origin,inv) in enumerate(_possible(rows)):
        if b==limit:
            stats["truncated"]=True
            break
        stats["branches"]+=1
        groups=[cells[0][j] for j in origin]
        if kind:
            groups[s]&=cells[inv][0]
        for u,(x,y,_,_),bits in rows:
            stats["cuts"]+=1
            rev=kind==2 and x==s and (u>>t)&1
            z=_ones(rev,origin[y],u)
            if y==s:
                if kind==1 and x==t:
                    z=_ones(rev,inv,u)
                if kind==2:
                    z^=_ones(rev,t,u)&(z^_ones(rev,inv,u))
            groups[x]&=z if bits[1] else z^ALL
            if not groups[x]:
                break
        else:
            mass=prod(v.bit_count() for v in groups)
            out.append((kind,s,t,origin,inv,groups,mass))
            stats["pairs_mass"]+=mass
    stats["blocks"]=len(out)
    return out


def _decode(bits):
    return np.flatnonzero(np.unpackbits(np.frombuffer(bits.to_bytes(5040,"little"),np.uint8),
                                        bitorder="little")).astype(np.uint16)


def _sample(blocks,n,seed):
    weights=np.cumsum([m*(24,4,1)[k] for k,s,t,o,r,b,m in blocks],dtype=np.int64)
    rng=np.random.default_rng(seed)
    labels=np.searchsorted(weights,rng.integers(weights[-1],size=n),side="right")
    samples=np.empty((n,6),dtype=np.int32)
    seen={}
    for j in np.unique(labels):
        k,s,t,_,_,groups,m=blocks[j]
        i=np.flatnonzero(labels==j)
        samples[i,:3]=k,s,t
        for x,bits in enumerate(groups):
            if bits not in seen:
                seen[bits]=_decode(bits)
            samples[i,x+3]=rng.choice(seen[bits],size=len(i))
    return samples


def _predict(arr,u,w):
    # Each prospective experiment supplies all four bits, packed in time order.
    _,inv,move,_=_universe()
    kind,s,t=arr[:,:3].T
    h=np.maximum(t,0)
    route=arr[:,3:]
    latch=0
    out=np.zeros((len(u),len(arr)),np.uint8)
    load=u[:,None]
    for j,x in enumerate(w.T):
        p=route[:,x].T
        reverse=(s==x[:,None]) & np.where(kind==1,latch,(load>>h)&1)
        load=move[np.where(reverse,inv[p],p),load]
        out|=(load&1)<<j
        latch=latch^(x[:,None]==t)
    return out


def _menus(rows):
    decks={q:tuple(u for u,w,b in rows if w[:2]==q) for q in PAIRS}
    shortest=min(map(len,decks.values()))
    paid={(u,w) for u,w,b in rows}
    words=[]
    masks=[]
    for q,deck in decks.items():
        if len(deck)!=shortest:
            continue
        for r in PAIRS:
            w=q+r
            for u in _balanced(deck):
                if (u,w) not in paid:
                    masks.append(u)
                    words.append(w)
    return np.array(masks,np.uint8),np.array(words,np.uint8)


def design(rows):
    stats=Counter()
    if len(rows)<11:
        return fixed(rows),dict(stats)
    flip,data=_data(rows)
    blocks=_space(data,stats,4096)
    u,w=_menus(data)
    check(len(u)>0)
    if not blocks:
        return (int(u[0]),tuple(map(int,w[0]))),dict(stats)
    samples=_sample(blocks,2048,500371+len(data))
    obs=np.array([v for v,x,b in data],np.uint8)
    words=np.array([x for v,x,b in data],np.uint8)
    reply=np.array([sum(bit<<j for j,bit in enumerate(b)) for v,x,b in data],np.uint8)
    errors=_predict(samples,obs,words)^reply[:,None]
    check(not (errors&3).any())
    miss=((errors>>2&1)+(errors>>3)).sum(axis=0)
    basis=samples[np.argsort(miss,kind="stable")[:64]]
    raw=_predict(basis,u,w)
    # Brier disagreement on the entire 4-bit outcome. Integer-only ties.
    counts=np.bincount((raw+16*np.arange(len(u))[:,None]).ravel(),minlength=16*len(u))
    concentration=(counts.reshape(len(u),16)**2).sum(axis=1)
    ties=np.flatnonzero(concentration==concentration.min())
    best=int(ties[Random(len(rows)).randrange(len(ties))])
    stats.update(votes=counts.reshape(len(u),16)[best,::(-1 if flip else 1)].tolist())
    stats.update(candidates=len(u),sampled=len(samples),retained=len(basis),min_misses=int(miss.min()),
                 exact=int((miss==0).sum()),steps=4*(len(data)*len(samples)+len(basis)*len(u)))
    return (int(u[best]),tuple(map(int,w[best]))),dict(stats)


def buy(rows):
    return design(rows)[0]
