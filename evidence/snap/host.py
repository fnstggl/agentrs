"""Local instrument and unseen trajectories. No solver may read this module."""
import numpy as np
from .records import require,RULES


def squared(i,j):
    return (i%16-j%16)**2+(i//16-j//16)**2


def handles(r,count=8):
    q=[]
    while len(q)<count-1:
        v=int(r.integers(256))
        if squared(v,0)>=16 and all(squared(v,t)>=9 for t in q):
            q.append(v)
    a=r.permutation([0]*((count-1)//2)+[1]*(count//2)).tolist()
    return [[0,0]]+sorted([i,c] for i,c in zip(q,a,strict=True))


def device(g,k):
    require(k in RULES,'class')
    r=np.random.default_rng(g)
    b=int(r.choice([4,5,6,7,9,10,11,12]))
    u=int(r.integers(2))
    if k in RULES[:2]:
        return [8,0,[]],int(k=='Invert')
    if k=='Shift':
        return [b,0,[]],u
    return [0,16 if k=='Capture' else 0,handles(r)],u


def evolve(spec,w):
    b,c,h=spec
    last=0
    for q in w:
        if b:
            yield int(q%16>=b),0
        else:
            last=min(range(len(h)),key=lambda i:squared(h[i][0],q)-c*(i==last))
            yield h[last][1],last


def answer(device,w):
    spec,u=device
    return [v^u for v,_ in evolve(spec,w)]


def noise(g):
    return (np.random.default_rng([45370,g]).random((32,4))<.05).astype(int).tolist()


def meter(d,e):
    def reply(w,j):
        return [a^v for a,v in zip(answer(d,w),e[j],strict=True)]
    return reply


def paths(g):
    r=np.random.default_rng([45371,g])
    x=r.integers(256,size=(128,12))
    points=r.integers(16,size=(128,2))
    steps=r.integers(-3,4,size=(128,11,2))
    local=[]
    for j in range(12):
        if j:
            points=np.clip(points+steps[:,j-1],0,15)
        local.append(points[:,0]+16*points[:,1])
    return x.tolist(),np.stack(local,1).tolist()


def goals(g,k):
    d=device(g,k)
    return [(x,[answer(d,w) for w in x]) for x in paths(g)]
