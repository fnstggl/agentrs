"""Evaluator. Propagate sets of reachable tracks directly."""
import numpy as np


def device(g,k):
    r=np.random.default_rng(g)
    p=r.permutation(30).tolist()
    j=int(r.integers(1,30))
    h=int(r.integers(2))
    return {'Keep':([0,[0]],0),'Invert':([0,[0]],1),'Rebind':([0,[j]],h),
            'Through':([1,p],h),'Staged':([2,p],h)}[k]


def goals(g):
    r=np.random.default_rng(g+1000000)
    x=r.integers(0,1<<30,(256,16))
    copy=r.random((128,15))<.4
    for j in range(15):
        x[128:,j+1]=np.where(copy[:,j],x[128:,j],x[128:,j+1])
    return x


def response(spec,h,x):
    m,p=spec
    if not m:
        return (((np.asarray(x)>>p[0])&1)^h).astype(np.uint8)
    words=[]
    for row in x:
        transit=set()
        word=[]
        for v in row:
            open_mask=int(v)
            tracks={0,1,2}
            for i in range(5):
                tracks={(j+d)%3 for j in tracks for d in (0,1)
                        if open_mask & (1<<p[6*i+2*j+d])}
                if i==1 and m==2:
                    tracks,transit=transit,tracks
            word.append(int(bool(tracks))^h)
        words.append(word)
    return np.array(words,np.uint8)
