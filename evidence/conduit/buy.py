"""Measure complete acquisition. A buyer gets public frames and a one-order reply."""
import sys
import numpy as np
from .records import FIRST,archive,canonical,digest,eligible,measure,require
from . import host,port


def classify():
    ports=list(range(8,30))
    group=[j//4 for j in range(20)]
    closed=[{ports[j] for j,v in enumerate(group) if v==i} for i in range(5)]
    for i in range(4):
        closed[i].add(28+i//2)
    lo=[sum(1<<j for j in ports if (j>>b)&1) for b in (0,1)]
    return [port.FULL]+[port.FULL^sum(1<<j for j in s) for s in closed]+lo


def blind(ask,name,seed):
    r=np.random.default_rng(seed)
    x,y=[],[]
    for i in range(32):
        if i<2:
            word=port.OPEN[i][:]
        elif name=='uniform':
            word=r.integers(1<<30,size=8).tolist()
        elif name=='density':
            if i==2:
                word=classify()
            else:
                prob=(.25,.35,.4,.45,.5,.55,.6,.7)[(i-3)%8]
                word=((r.random((8,30))<prob)@(1<<np.arange(30))).tolist()
        else:
            raise ValueError(name)
        x.append(word)
        y.append(ask(word))
    return dict(x=x,y=y,work=dict(settings=240*32),seed=seed)


def collect(spec,h,name,seed):
    x,y=[],[]
    def ask(word):
        port.validate(word)
        require(len(x)<32,'limit')
        if len(x)<2:
            require(word==port.OPEN[len(x)],'anchors')
        x.append(word.copy())
        y.append(host.response(spec,h,[word])[0].tolist())
        return y[-1].copy()
    if name=='design':
        from .review.design import design
        result=design(ask)
    else:
        result=blind(ask,name,seed)
    require(len(x)==32 and result['x']==x and result['y']==y,'tape')
    return dict(result,sha=digest(canonical([x,y])),moves=len(x)*26,
                replies=len(x)*8,bits=len(x)*240)


def run(name):
    def do(g,k):
        a,c=measure(collect,*host.device(g,k),name,82100+g-FIRST)
        return dict(a,g=g,k=k,cost=c,ok=eligible(c))
    archive('buy-'+name,do)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
