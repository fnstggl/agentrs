"""The black box. Every answer comes from a call, never a formula label."""
from random import Random
from collections import Counter
import numpy as np

def check(x):
    if not x:raise ValueError('invalid transcript')

def call(task,row):
    a,b,c,d,e,f=row
    z=lambda *shape:np.zeros(shape,dtype=np.uint8)
    try:
        if task=='join':
            np.concatenate((z(a,b),z(a,c)),axis=1) @ z(d,e)
        elif task=='batch':
            np.broadcast_arrays(np.concatenate((z(a,b),z(a,c)),axis=1),z(d,e))
        elif task=='nested':
            np.broadcast_arrays(np.concatenate((z(a,b),z(a,c),z(a,d)),axis=1),z(e,f))
        elif task=='both':
            np.matmul(np.concatenate((z(a,b),z(a,c)),axis=1),np.concatenate((z(d,f),z(e,f)),axis=0))
        elif task=='stack':
            np.stack((z(a,b),z(c,d)))
        elif task=='product':
            np.matmul(z(a,b),z(c,d))
        elif task=='align':
            np.broadcast_arrays(z(a),z(b))
        elif task=='pair':
            np.broadcast_arrays(z(a,b),z(c,d))
        elif task=='repeat':
            np.broadcast_arrays(np.stack((z(a),z(a))),z(b,c))
        elif task=='inverse':
            np.matmul(z(a,b),z(c,d))
            return 0
        else:
            raise KeyError(task)
    except ValueError:
        return int(task=='inverse')
    return 1

def bind(task,p):
    return lambda x:call(task,tuple(x[i] for i in p))

def family(task,seed):
    p=Random(seed).sample(range(6),6)
    r=p.copy()
    if task in ('nested','batch','both'):
        j={'nested':5,'batch':4,'both':4}[task]
        r[1],r[j]=r[j],r[1]
    return bind(task,p),bind(task,r)

def row(r,large=False):
    draw=lambda:r.randint(10,22) if large else r.randint(2,8)
    vals=[1,draw(),draw(),draw(),draw(),draw()]
    x=[r.choice(vals) for j in range(6)]
    if r.random()<.65:
        i,j,k=r.sample(range(6),3)
        x[k]=x[i]+x[j]
        if r.random()<.5:
            x[k]+=x[r.randrange(6)]
    return tuple(x)

def passive(seed,n,excluded=()):
    seen=set(excluded)
    r=Random(seed)
    w=[]
    while len(w)<n:
        t=row(r)
        if t not in seen and max(t)<=8:
            seen.add(t)
            w.append(t)
    return w

def opening(twins,seed):
    # Charge selection of the commissioning distribution to the host.
    f,g=twins
    r=Random(seed)
    w=[(1,)*6]
    examined=0
    while len(w)<8:
        x=row(r)
        if x in w or max(x)>8:continue
        examined+=1
        if f(x)==g(x):
            w.append(x)
    return w,examined

def test(f,seed,n=64):
    r=Random(seed)
    groups=[[],[]]
    seen=set()
    count=0
    for _ in range(60000):
        x=row(r,True)
        if x in seen or max(x)<=8 or any(1<i<9 for i in x):continue
        seen.add(x)
        y=f(x)
        count+=1
        if len(groups[y])<n:
            groups[y].append(x)
        if min(map(len,groups))>=n:break
    check(list(map(len,groups))==[n,n])
    return groups[0]+groups[1],[0]*n+[1]*n,count
