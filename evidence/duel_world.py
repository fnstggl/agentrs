"""Two real execution domains from field_world. Reveal all candidates to
the scorer and to historical practice only. No change to old experiments.
"""
import numpy as np
import sys
import field_world as field


class AllMethods:
    """Replace only the original draw of two candidate method IDs."""
    def __init__(self,rng):
        self.rng=rng
        self.calls=0

    def choice(self,a,size=None,replace=True,**kw):
        x=self.rng.choice(a,size,replace=replace,**kw)
        if size==2 and not replace and isinstance(a,int):
            self.calls+=1
            return np.arange(a)
        return x

    def __getattr__(self,name):
        return getattr(self.rng,name)


def phases(rng):
    """Change only the request process. Same four cache algorithms as field_world."""
    cap=int(rng.integers(4,13))
    width=int(rng.integers(2,2*cap+1))
    stride=int(rng.choice([1,cap,cap+1,2,3]))
    hot=int(rng.integers(1,cap))
    scans=int(rng.integers(1,6))
    noise=rng.uniform(.0,.22)
    mode=int(rng.integers(5))
    def draw():
        run=np.arange(width)*stride+rng.integers(1,7)
        fav=rng.choice(run,size=hot,replace=True)
        if mode==0: # circular sweep
            cycle=np.tile(run,scans)
        elif mode==1: # alternating directions
            cycle=np.r_[run,run[::-1]]
        elif mode==2: # pinned prefix before a scan
            cycle=np.r_[np.tile(fav,scans),run]
        elif mode==3: # bursts that displace old items
            cycle=np.r_[run,np.tile(run[-hot:],scans)]
        else: # repeated scan and one much larger working set
            cycle=np.r_[np.tile(run,scans),np.arange(3*cap)]
        seq=np.resize(cycle,144)
        disturb=rng.random(len(seq))<noise
        seq[disturb]=rng.integers(cap*4,size=disturb.sum())
        return [hit_trace(seq,cap,m) for m in range(4)]
    return draw


def hit_trace(seq,cap,mode):
    from collections import OrderedDict
    cache=OrderedDict()
    count=0
    for k in seq:
        key=k%cap if mode==1 else k
        if cache.get(key)==k:
            count+=1
            if mode==0:cache.move_to_end(key)
        else:
            if mode!=1 and len(cache)==cap:
                cache.popitem(last=mode==3)
            cache[key]=k
    return 100*count/len(seq)


def jobs(domain,n,seed):
    rng=AllMethods(np.random.default_rng(seed))
    domain={"compress":field.compression,"cache":field.caches,"phases":phases}[domain]
    def one():
        get=domain(rng)
        return [get() for _ in range(5)]
    a=np.array([one() for _ in range(n)])
    assert rng.calls==(0 if domain is phases else n)
    return a


if __name__=="__main__":
    domain,n,seed=sys.argv[1:]
    z=jobs(domain,int(n),int(seed))
    print(domain,z.shape,z.mean(axis=(0,1)))
    np.save(f"duel_{domain}_{seed}.npy",z)
