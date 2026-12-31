"""Public script purchases with no feedback inside a single order."""
import sys
import numpy as np
from . import host,port
from .records import archive,canonical,digest,require,measure,eligible,FIRST,DESIGNS

WITNESS=[np.repeat(np.arange(12),2).tolist(),
         list(range(12))+np.repeat(np.arange(12,18),2).tolist()]


def probe(x,y,r):
    # The first 48 clean conflict bits are zero for either structural rule.
    h=int(np.mean(y[:2])>.5)
    v=np.asarray(y[2:])^h
    counts=int(v[0,1::2].sum()+v[1,13::2].sum())
    joint=np.zeros((30,30))
    seen=np.zeros_like(joint)
    uses=np.zeros(30)
    for w,ans in zip(x[2:],v):
        for i,k in enumerate(w):
            uses[k]+=1
            for j in range(i):
                other=w[j]
                if k!=other:
                    weight=1. if counts>=4 else 1./(i-j)
                    seen[k,other]+=weight
                    seen[other,k]+=weight
                    d=weight*(1 if ans[i]!=ans[j] else -1)
                    joint[k,other]+=d
                    joint[other,k]+=d
    value=(joint-2*seen**.5)/(1+seen)
    available=list(range(30))
    pairs=[]
    for j in range(8):
        a=min(available,key=lambda t:uses[t]+r.random())
        available.remove(a)
        b=max(available,key=lambda t:value[a,t]-.045*uses[t]+.25*r.random())
        available.remove(b)
        pairs.append([a,b,float(value[a,b])])
    word=[i for a,b,_ in pairs for i in (a,b,a)]
    return word,dict(head=h,duplicates=counts,pairs=pairs)


def play(ask,name,seed):
    require(name in DESIGNS,'buyer')
    if name=='active':
        from .review.rival import active
        return active(ask)
    x,y,events=[],[],[]
    r=np.random.default_rng(seed if name=='plain' else 810714)
    for j in range(32):
        info={}
        if j<2:
            word=port.OPEN[j]
        elif name=='plain':
            word=r.integers(30,size=24).tolist()
        elif name=='review':
            p=r.permutation(30).tolist()
            word=p[:18]+p[12:18]
        elif j<4:
            word=WITNESS[j-2]
        else:
            word,info=probe(x,y,r)
        events.append(dict(before=digest(canonical([x,y,word])),proposal=info))
        reply=ask(word.copy())
        x.append(word.copy())
        y.append(reply)
    return dict(x=x,y=y,events=events,work=dict(adaptive=28 if name=='probe' else 0),
                seed=seed if name=='plain' else 810714)


def acquire(spec,h,noise,name,seed):
    x,y=[],[]
    def ask(word):
        port.validate(word)
        j=len(x)
        require(j<32 and (j>=2 or word==port.OPEN[j]),'order')
        x.append(word.copy())
        y.append((np.array(host.labels(spec,h,word))^noise[j]).tolist())
        return y[-1].copy()
    a=play(ask,name,seed)
    require(x==a['x'] and y==a['y'] and len(x)==32,'archive')
    return dict(a,sha=digest(canonical([x,y])),moves=832,replies=768,requests=768,orders=32)


def run(name):
    def do(g,k):
        a,c=measure(acquire,*host.device(g,k),host.noise(g),name,239914+g-FIRST)
        return dict(a,g=g,k=k,cost=c,ok=eligible(c))
    archive('buy-'+name,do)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
