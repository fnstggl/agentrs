"""Private simulator. Preserve either the materialized bit or the conditional rule."""
from functools import lru_cache
import numpy as np


@lru_cache(None)
def draw(g):
    r=np.random.default_rng(g)
    deck=np.repeat(np.arange(8),3)
    while True:
        a,b,c=(r.permutation(deck) for _ in range(3))
        if ((a!=b)&(b!=c)&(a!=c)).all():
            break
    table=np.column_stack([a,b,c,r.integers(2,size=(24,2))])
    return table,int(r.integers(1,8)),int(r.integers(2))


def device(g,k):
    p,j,h=draw(g)
    return {'Keep':([0,[0]],0),'Invert':([0,[0]],1),'Rebind':([0,[j]],h),
            'Capture':([1,p.tolist()],h),'Reference':([2,p.tolist()],h)}[k]


def apply(rule,value):
    a,b,c,s,t=rule
    return ((value>>b)&1)^s if value&(1<<a) else ((value>>c)&1)^t


def response(spec,h,x):
    mode,p=spec
    if not mode:
        return (((np.asarray(x)[:,:,1]>>p[0])&1)^h).astype(np.uint8)
    output=[]
    for row in x:
        current=None
        saved=[]
        line=[]
        for op,v in row:
            op,v=int(op),int(v)
            if op<48:
                if op>=24:
                    saved.append(current)
                key=p[op%24]
                current=apply(key,v) if mode==1 else key
            elif op==48:
                current=saved.pop()
            bit=(v&1) if current is None else (current if mode==1 else apply(current,v))
            line.append(bit^h)
        output.append(line)
    return np.array(output,np.uint8)


def goals(g):
    r=np.random.default_rng(g+1000000)
    u=r.random((256,24))
    keys=r.integers(24,size=u.shape)
    colours=r.integers(256,size=u.shape)
    cmd=np.zeros_like(keys)
    depth=np.zeros(len(u),int)
    for i in range(24):
        v=u[:,i]
        opening=(v>=.32)&(v<.56)&(depth<5)
        closing=(v>=.56)&(v<.78)&(depth>0)
        cmd[:,i]=np.where(v<.56,keys[:,i]+24*opening,np.where(closing,48,49))
        depth+=opening.astype(int)-closing
    return np.stack((cmd,colours),axis=-1)
