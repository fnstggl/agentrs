"""Development host. No calls into a learner from this module."""
from dataclasses import dataclass
from scipy.ndimage import rank_filter
import numpy as np

MASK=(1<<24)-1

def check(ok):
    if not ok:
        raise ValueError('host invariant')

def rows(seed,n,blocked=()):
    rng=np.random.default_rng(seed)
    seen=set(blocked)
    out=[]
    while len(out)<n:
        u=rng.random()
        a=rng.random(24)<rng.uniform(.1,.9)
        for j in range(1,24):
            if rng.random()<.85*u:
                a[j]=a[j-1]
        h=int(a @ (1<<np.arange(24)))
        if h not in seen:
            out.append(h)
            seen.add(h)
    return out

def apply(bits,offsets,rank):
    # 15-wide footprint centered on t accesses t-lag, no future.
    footprint=np.zeros((1,15),dtype=bool)
    footprint[0,7-np.array(offsets)]=True
    return rank_filter(bits,rank=rank,footprint=footprint,mode='constant',cval=0)

@dataclass(frozen=True)
class Box:
    offsets:tuple
    rank:int
    other:tuple=()
    mode:str='single'
    flip:int=0
    def __call__(self,words):
        x=(np.asarray(words,dtype=np.int64)[:,None]>>np.arange(24)&1).astype(np.uint8)
        y=apply(x,self.offsets,self.rank)
        if self.mode=='cascade':
            y=apply(y,self.other,1)
        if self.mode=='mixed':
            # Native order statistic on three aligned sensor channels.
            a,b,c=self.other
            stack=np.stack([np.roll(y,a,1),np.roll(y,b,1),np.roll(x,c,1)],axis=1)
            y=rank_filter(stack,rank=1,size=(1,3,1))[:,1,:]
        return ((y[:,14:]^self.flip) @ (1<<np.arange(10))).tolist()

def family(seed,practice=False):
    rng=np.random.default_rng(seed)
    n=int(rng.choice([3,4])) if practice else 5
    def make():
        return (0,*sorted(map(int,rng.choice(np.arange(1,8),n-1,replace=False))))
    q=make()
    w=make()
    while w==q:
        w=make()
    rank=int(rng.integers(1,n-1))
    a,b,c=sorted(map(int,rng.choice(np.arange(1,8),3,replace=False)))
    flip=int(rng.integers(2))
    return dict(donor=Box(q,rank),wrong=Box(w,rank),cascade=Box(q,rank,(0,a,c),'cascade',flip),
                mixed=Box(q,rank,(0,b,c),'mixed',flip),misleading=Box(w,rank,(0,b,c),'mixed',flip),
                keep=Box((0,),0),relabel=Box((0,),0,flip=1))
