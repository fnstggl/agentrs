"""CPU experience. Each button selects an actual algorithm on a new workload.
A fixed array of potential outcomes permits paired counterfactual evaluation.
"""
import numpy as np
import zlib
import bz2
import functools
from collections import OrderedDict


def compression(rng):
    width=int(rng.choice([3,4,8,16,32]))
    modes=rng.choice(5,2,replace=False)
    kind=int(rng.integers(4))
    noise,repeat=rng.uniform(.02,.8,2)
    def draw():
        n=width*(768//width)
        b=rng.integers(256,size=n,dtype=np.uint8)
        if kind==0:
            b=b.cumsum(dtype=np.uint8) if rng.random()<.12 else (b%4).cumsum(dtype=np.uint8)
        elif kind==1:
            b=b.reshape(-1,width)
            b[rng.random(len(b))<repeat]=b[0]
            b=b.ravel()
        elif kind==2:
            b%=int(rng.choice([2,8,16,64]))
        else:
            b=np.repeat(b[:n//width],width)
        corrupt=rng.random(n)<np.clip(noise+rng.normal(0,.12),0,1)
        b[corrupt]=rng.integers(256,size=corrupt.sum(),dtype=np.uint8)
        def saved(mode):
            if mode==0:
                z=zlib.compress(b.tobytes())
            elif mode==1:
                z=zlib.compress(np.diff(b,prepend=np.uint8(0)).tobytes())
            elif mode==2:
                z=zlib.compress(b.reshape(-1,width).T.tobytes())
            elif mode==3:
                z=bz2.compress(b.tobytes())
            else:
                co=zlib.compressobj(2,strategy=zlib.Z_RLE)
                z=co.compress(b.tobytes())+co.flush()
            return max(0.,100*(1-len(z)/len(b)))
        return [saved(m) for m in modes]
    return draw


def caches(rng):
    """Second implementation. Small cache, varying temporal reuse."""
    cap=int(rng.integers(4,13))
    n=int(rng.integers(cap+1,cap*5))
    modes=rng.choice(4,2,replace=False)
    hot,stick=rng.random(2)
    def draw():
        seq=rng.integers(n,size=144)
        h=rng.random(len(seq))<np.clip(hot+rng.normal(0,.15),0,1)
        seq[h]%=max(2,cap//2)
        for i in range(1,len(seq)):
            if rng.random()<stick*.6:
                seq[i]=seq[i-1]
        def hit(mode):
            if mode==0:
                fetch=functools.lru_cache(maxsize=cap)(lambda k:k)
                for k in seq:
                    fetch(k)
                count=fetch.cache_info().hits
            else:
                count=0
                cache=OrderedDict()
                for k in seq:
                    key=k%cap if mode==1 else k
                    if cache.get(key)==k:
                        count+=1
                    else:
                        if mode in (2,3) and len(cache)==cap:
                            cache.popitem(last=mode==3)
                        cache[key]=k
            return count*100/len(seq)
        return [hit(m) for m in modes]
    return draw


def make(source,n,seed):
    rng=np.random.default_rng(seed)
    outcomes=np.empty((n,10,2))
    actions=np.zeros((n,4),int)
    for i in range(n):
        draw=source(rng)
        outcomes[i]=[draw() for _ in range(10)]
        actions[i,:int(rng.choice([1,2,2,3]))]=1
        rng.shuffle(actions[i])
    return outcomes,actions


if __name__=="__main__":
    import sys
    name,num,seed=sys.argv[1:]
    pay,act=make({"compress":compression,"cache":caches}[name],int(num),int(seed))
    print(pay.shape,pay.mean(),pay.std(),np.abs(pay.mean(axis=1)@np.array([1.,-1.])).mean())
    np.savez(f"{name}_{seed}.npz",pay=pay,act=act)
