"""Evaluate the local trail by literal moves between coordinate pairs."""
import numpy as np


def device(g,k):
    rng=np.random.default_rng(g)
    p=rng.permutation(np.arange(1,49)).tolist()
    h=int(rng.integers(2))
    return {'Keep':([0,[]],0),'Flip':([0,[]],1),'Recode':([1,[]],h),
            'Paint':([2,p],h),'Toggle':([3,p],h)}[k]


def report(spec,h,word):
    m,p=spec
    if m<2:
        return [h^int(j>m and v==word[j-1-m]) for j,v in enumerate(word)]
    pos=(0,0)
    marks={pos}
    out=[]
    for v in word:
        a,b=divmod(p[v],7)
        pos=((pos[0]+a)%7,(pos[1]+b)%7)
        hit=pos in marks
        out.append(int(hit)^h)
        if hit and m==3:
            marks.remove(pos)
        else:
            marks.add(pos)
    return out


def goals(g):
    rng=np.random.default_rng(g+1000000)
    x=rng.integers(48,size=(256,56))
    u=rng.random(x.shape)
    lags=rng.integers(1,8,size=x.shape)
    for j in range(1,56):
        mask=(u[:,j]<.2)&(lags[:,j]<=j)
        x[mask,j]=x[np.nonzero(mask)[0],j-lags[mask,j]]
    return x


def flags(spec,h,scripts):
    return np.array([report(spec,h,x) for x in scripts],np.uint8)
