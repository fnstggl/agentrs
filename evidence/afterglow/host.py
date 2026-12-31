"""Evaluator-side wiring, simultaneous evolution, readings and goals."""
import numpy as np
from .records import RULES,require


def device(g,k):
    require(k in RULES,'installation')
    if k in RULES[:2]:
        return [0,[],[]],(-1. if k=='Code' else 1.),0.
    r=np.random.default_rng(g)
    p=[r.permutation(5).tolist() for _ in range(8)]
    a=r.integers(1,4,size=(8,5)).tolist()
    older=[int(r.choice([i for i in range(5) if i!=j])) for j in range(5)]
    gain=r.uniform(.85,1.15)*(1-2*int(r.integers(2)))
    if k=='Route':
        s=[1,p[:1],[]]
    else:
        s=[2 if k=='Fade' else 3,[v+w for v,w in zip(p,a)],[] if k=='Fade' else older]
    return s,gain,r.uniform(-2,2)


def reference(d):
    return d[0]


def evolve(s,w):
    m,rows,older=s
    u=v=[0]*5
    for cmd in w:
        p,a=divmod(cmd,1024)
        x,mask=divmod(a,32)
        if m<=1:
            board=[8*((x>>i)&1) for i in (rows[0] if m else range(5))]
        else:
            r=rows[p]
            board=[]
            for j in range(5):
                rate=r[j+5]
                h=u[j] if m==2 else (u[j]+v[older[j]]+1)//2
                bit=(x>>r[j])&1
                board.append(((4-rate)*h+8*rate*bit+2)//4)
        u,v=board,u
        yield sum(a for j,a in enumerate(u) if (mask>>j)&1),u


def answer(d,w):
    s,a,b=d
    return [a*z+b for z,_ in evolve(s,w)]


def noise(g):
    return np.random.default_rng([926025,g]).normal(0,.8,size=(32,6)).tolist()


def meter(d,e):
    def reply(w,j):
        return [z+a for z,a in zip(answer(d,w),e[j],strict=True)]
    return reply


def goals(g,k):
    d=device(g,k)
    r=np.random.default_rng([926026,g])
    out=[]
    for n in (12,16):
        x=r.integers(8192,size=(64,n)).tolist()
        out.append((x,[answer(d,w) for w in x]))
    return out
