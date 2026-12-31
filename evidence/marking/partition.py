"""Two supplied designers over a common version space of candidate programs."""
import sys
import numpy as np
from .scan import scan
from .records import read,archive,canonical,digest,measure,require
from .port import price,check
from .host import port,schedule

METHODS=('ent','disagree')


def menu(g,i):
    a=np.random.default_rng([428274,g,i]).integers(4096,size=(128,8))
    b,c=a[:32].copy(),a[32:64].copy()
    b[:,-2:]=4095
    c[:,1::2]=4095
    return np.concatenate((a,b,c))


def outputs(ids,static,x):
    # One byte per order and hypothesis. The first mark is the low bit.
    cols=((np.asarray(x)[:,:,None]>>np.arange(12))&1).astype('uint8')
    t=np.packbits(cols,axis=1,bitorder='little')[:,0]
    if static:
        return t[:,ids]
    def part(a,b):
        return t[:,(ids>>(4*a))&15]&~t[:,(ids>>(4*b))&15]
    def prior(z,stop):
        gate=(~stop)&254
        for step in (1,2,4):
            z=z|((z<<step)&gate)
            gate=gate&(gate<<step)
        return z<<1
    p=prior(part(8,7),part(6,5))
    c=part(4,3)
    d=part(2,1)
    return t[:,ids&15]&np.where((ids>>36)!=0,p&prior(c,d),prior(p&c,d))


def evaluate(ids,stat,words,sign,m):
    n=min(len(ids),512)
    sample=ids[((2*np.arange(n)+1)*len(ids))//(2*n)]
    replies=outputs(sample,stat,words)^(255*sign)
    tally=np.bincount((replies+256*np.arange(len(words))[:,None]).ravel(),
        minlength=256*len(words)).reshape(len(words),256)
    bits=np.unpackbits(replies[:,:,None],axis=2,bitorder='little').mean(1)
    if m=='ent':
        prob=tally/n
        values=-(prob*np.log(np.maximum(prob,1/n))).sum(1)
    else:
        require(m=='disagree','policy')
        values=(bits*(1-bits)).sum(1)
    idx=int(np.argmax(values))
    return idx,dict(sample=digest(sample.tobytes()),forecast=bits[idx].tolist(),
        joint=digest(tally.tobytes()),menu=digest(canonical(words.tolist())),values=values.tolist())


def acquire(m,g,answer):
    intro=schedule(g,'uniform')[:8]
    x,y,logs=[],[],[]
    ids=None
    for i in range(32):
        detail={}
        if i<8:
            w=intro[i]
        else:
            if ids is None or (not complete and len(ids)<256):
                ids,v=scan(x,y)
                stat=bool(v['static'])
                complete=v['complete']
                detail['scan']=v
            require(len(ids)>0,'lost support')
            words=menu(g,i)
            j,details=evaluate(ids,stat,words,y[0][0],m)
            w=words[j].tolist()
            detail.update(details,selected=j,count=len(ids),complete=complete)
        detail['prefix']=digest(canonical([x,y]))
        detail['order']=w
        log=dict(plan=detail,commit=digest(canonical(detail)))
        reply=answer(w.copy())
        log['reply']=digest(canonical(reply))
        if i>=8:
            observed=sum((b^y[0][0])<<t for t,b in enumerate(reply))
            ids=ids[outputs(ids,stat,[w])[0]==observed]
            log['left']=len(ids)
        x.append(w)
        y.append(reply)
        logs.append(log)
    check(x,y)
    return dict(x=x,y=y,orders=logs,sha=digest(canonical([x,y])),
                prices={str(n):price(n) for n in (16,32)})


def unit(m,g,k):
    r,c=measure(acquire,m,g,port(g,k))
    return dict(g=g,k=k,**r,cost=c)


def replay(t,m):
    j=0
    def answer(w):
        nonlocal j
        require(w==t['x'][j],'decision '+str(j))
        j+=1
        return t['y'][j-1].copy()
    r,c=measure(acquire,m,t['g'],answer)
    require(j==32 and all(v==t[k] for k,v in r.items()),'replay')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],seal=digest(canonical(r)),cost=c,actions=0)


if __name__=='__main__':
    for b in sys.argv[1:]:
        require(b in METHODS,'policy')
        archive('tapes-'+b,lambda g,k:unit(b,g,k))
        t=read('tapes-'+b)
        archive('check-'+b,lambda g,k:replay(t[g,k],b))
