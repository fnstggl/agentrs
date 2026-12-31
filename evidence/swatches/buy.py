"""One response per committed script, with a separate acquisition replay."""
import sys
import numpy as np
from . import port
from .records import FIRST,DESIGNS,digest,canonical,require,read,archive,measure,eligible


def observe(matrix,word,reply,h):
    root=0
    for j in range(1,len(word)):
        hit=reply[j]^h
        a,b=word[root],word[j]
        if j-root<=2 and a!=b:
            matrix[a,b]=matrix[b,a]=hit
        if not hit:
            root=j


def chain(matrix,frequency,rng,settled):
    pos=(matrix==1).astype(int)
    both=pos@pos
    know=(matrix==0)&(both>0)
    maybe=(matrix<0)&(both>0)
    np.fill_diagonal(maybe,False)
    forecast={}
    prefix=[]
    if not settled and (know.any() or maybe.any()):
        choice=know if know.any() else maybe
        a,c=map(int,np.argwhere(choice)[rng.integers(choice.sum())])
        b=int(np.flatnonzero(pos[a]*pos[c])[0])
        prefix=[a,b,b,c]
        forecast=dict(confirmed=bool(know.any()),path=[a,b,c],votes=[int(matrix[a,c]),1])
    # Cover internally distinct pairs. Which of these will be direct
    # comparisons depends on the as-yet unknown run boundaries.
    word=prefix.copy()
    cost=frequency.astype(float)
    cost[prefix]=1.e6
    while len(word)<32:
        value=cost+.7*rng.random(64)
        for j in word[-2:]:
            value=value+2.*(matrix[j]>=0)
        key=int(value.argmin())
        word.append(key)
        cost[key]=1.e6
    return word,dict(observed=int((matrix>=0).sum()//2),forecast=forecast)


def play(name,ask,seed):
    require(name in DESIGNS,'buyer')
    if name=='active':
        from .review.rival import active,next_edge
        next_edge.cache_clear()
        return active(ask)
    x,y,events=[],[],[]
    rng=np.random.default_rng(seed if name=='plain' else 925801)
    matrix=np.full((64,64),-1,np.int8)
    frequency=np.zeros(64,np.int32)
    settled=False
    for j in range(32):
        z={}
        if j<2:
            v=port.OPEN[j]
        elif name=='plain':
            v=rng.integers(64,size=32).tolist()
        elif name=='deck':
            v=rng.permutation(64)[:32].tolist()
        elif name in ('star','spread'):
            a=((j-2)*(17 if name=='spread' else 1))%64
            v=[c for i in range(1,17) for c in (a,(a+i)%64)]
        else:
            v,z=chain(matrix,frequency,rng,settled)
        events.append(dict(before=digest(canonical([x,y,v])),work=z))
        r=ask(v.copy())
        x.append(v.copy())
        y.append(r)
        if name in ('chain','balanced'):
            if j>=2 or name=='chain':
                frequency+=np.bincount(v,minlength=64).astype(np.int32)
            observe(matrix,v,r,y[0][0])
            settled|=z.get('forecast',{}).get('confirmed',False)
    return dict(x=x,y=y,events=events,work=dict(confirmed=settled))


def acquire(g,k,name):
    from . import host
    spec,h=host.device(g,k)
    x,y=[],[]
    def ask(w):
        port.word(w,len(x))
        x.append(w.copy())
        y.append(host.report(spec,h,w))
        return y[-1].copy()
    z=play(name,ask,152091+g-FIRST)
    require(x==z['x'] and y==z['y'] and len(x)==32,'purchase')
    return dict(z,sha=digest(canonical([x,y])),moves=1088,orders=32,replies=1024,keys=1024)


def replay(t,name):
    steps=[]
    def ask(w):
        j=len(steps)
        port.word(w,j)
        require(w==t['x'][j],'order mismatch')
        steps.append(j)
        return t['y'][j].copy()
    z=play(name,ask,152091+t['g']-FIRST)
    require(len(steps)==32 and all(t[k]==v for k,v in z.items()),'trace')
    return digest(canonical(z))


def run(name):
    def task(g,k):
        z,c=measure(acquire,g,k,name)
        return dict(z,g=g,k=k,cost=c,ok=eligible(c))
    archive('buy-'+name,task)
    rows=read('buy-'+name)
    def audit(g,k):
        t=rows[g,k]
        z,c=measure(replay,t,name)
        return dict(g=g,k=k,sha=t['sha'],trace=z,cost=c,additional_moves=0)
    archive('check-'+name,audit)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
