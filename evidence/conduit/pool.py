"""Additional conventional controls. Marginalization over unknown within-phase order."""
import sys
from collections import Counter
from math import comb
import numpy as np
from bookflow.compile import Emitter
from .compile import emit,BITS
from .records import archive,read,canonical,digest,require,measure
from .port import columns
from .fit import single


def marginals():
    counts=Counter({(7,0,0):1})
    steps=Counter()
    for state in range(8):
        for v in range(64):
            nxt=0
            for j in range(3):
                if (state>>j)&1:
                    nxt|=((v>>(2*j))&3)<<j
            steps[state,(nxt&7)|(nxt>>3),v.bit_count()]+=1
    for layer in range(5):
        after=Counter()
        for (state,a,b),n in counts.items():
            for (s,k,j),u in steps.items():
                if s==state and k:
                    key=(k,a+j,b) if layer<2 else (k,a,b+j)
                    after[key]+=n*u
        counts=after
    return np.array([[sum(counts[s,i,j] for s in range(1,8))/(comb(12,i)*comb(18,j))
                      for j in range(19)] for i in range(13)])


def sample(x,b,p):
    r=np.random.default_rng(252290)
    paths,steps=16,2048
    a=columns(x)
    new,old=a[:,:30].T.copy(),a[:,30:].T.copy()
    choose=np.stack([r.permutation(30) for i in range(paths)])
    early=old[choose[:,:12]].sum(axis=1)
    late=new[choose[:,12:]].sum(axis=1)
    weights=np.log(np.maximum(.0001,np.stack((1-p,p))))
    loglike=weights[b,early,late].sum(1)
    ii=r.integers(12,size=(steps,paths))
    jj=r.integers(12,30,size=(steps,paths))
    uu=np.log(r.random((steps,paths)))
    chain=np.arange(paths)
    kept=0
    total=np.zeros(30,int)
    for t,(i,j,u) in enumerate(zip(ii,jj,uu)):
        e,l=choose[chain,i],choose[chain,j]
        left=early-old[e]+old[l]
        right=late-new[l]+new[e]
        ll=weights[b,left,right].sum(1)
        yes=ll-loglike>u
        good=chain[yes]
        kept+=len(good)
        early[yes],late[yes],loglike[yes]=left[yes],right[yes],ll[yes]
        choose[good,i[yes]],choose[good,j[yes]]=l[yes],e[yes]
        if t>=steps//2:
            total+=np.bincount(choose[:,:12].ravel(),minlength=30)
    den=paths*(steps//2)
    w=6*total//den
    w[np.argsort(-(6*total%den),kind='stable')[:72-w.sum()]]+=1
    return w,dict(attempts=steps*paths,accept=kept,draws=den,votes=total.tolist())


def threshold(p,scale):
    t=np.arange(18*scale+1)/scale
    u=np.arange(12*scale+1)/scale
    rows=np.array([np.interp(t,np.arange(19),row) for row in p])
    grid=np.array([np.interp(u,np.arange(13),col) for col in rows.T]).T
    require(np.all(np.diff(grid,axis=1)>=-1e-12),'monotonicity')
    return (grid<.5).sum(1).tolist()


def solve(x,y,method):
    spec,w=single(x,y)
    if not w['error']:
        return spec,w
    b=np.asarray(y).ravel()^y[0][0]
    if b[::8].any():
        return [4,[[0]*30,[1]*30,[14]]],dict(singles=30,instant=True)
    p=marginals()
    if method=='role':
        scale=6
        a,stats=sample(x,b,p)
    else:
        scale=5
        a,stats=np.full(30,2),{}
    return [4,[a.tolist(),(scale-a).tolist(),threshold(p,scale)]],dict(stats,singles=30,instant=False)


def aggregate(c,chunks,w):
    values=[]
    for i,chunk in enumerate(chunks):
        # Integer weighted totals for this ten-bit token.
        table=np.array(w[10*i:10*i+10])@np.array(BITS)
        values.append(c.gather(chunk,table.tolist()))
    return c.add(values[0],c.add(values[1],values[2]))


def artifact(c,out,spec):
    vm=c.finish(out)
    raw=vm.dump()
    return dict(raw=raw,sha=digest(raw.encode()),spec=spec,bytes=len(raw),
                nodes=len(vm.ops),cells=len(vm.initial),
                charge=len(vm.ops)+sum(len(op[-1]) for op in vm.ops if op[0]=='gather'))


def inputs(c):
    phase,end=c.clock(3)
    now=c.node('input')
    return [c.latch(c.eq(phase,c.literal(i)),now) for i in range(2)]+[now],end


def build(spec):
    if not spec[0]:
        return emit(spec)
    a,b,cut=spec[1]
    require(len(a)==len(b)==30 and all(type(v) is int and v>=0 for v in a+b+cut)
            and len(cut)==sum(a)+1 and max(cut)<=sum(b)+1,'counts')
    c=Emitter()
    chunks,end=inputs(c)
    j=aggregate(c,chunks,b)
    width=sum(b)+1
    if sum(a):
        i=c.latch(end,aggregate(c,chunks,[v*width for v in a]))
        j=c.add(i,j)
    return artifact(c,c.gather(j,[int(u>=v) for v in cut for u in range(width)]),spec)


def release(x,y,method):
    spec,w=solve(x,y,method)
    return dict(build(spec),work=w,prefix=digest(canonical([x,y])))


def unit(t):
    arms={}
    for method in ['mass','role']:
        for n,key in ((16,method),(32,method+'-cold')):
            z,c=measure(release,t['x'][:n],t['y'][:n],method)
            arms[key]=dict(z,cost=c)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    for name in sys.argv[1:]:
        t=read('buy-'+name)
        archive('pool-'+name,lambda g,k:unit(t[g,k]))
