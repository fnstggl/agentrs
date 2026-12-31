"""A single port choice, rebound to fresh local evidence."""
from functools import lru_cache
import numpy as np
from .records import FIRST,read,measure,digest,canonical,archive,total,require
from .host import install,marks,schedule
from .port import check,price
from .search import model,prepare,propose
from .learn import predict
from .bind import LIMIT,best,materialize
from .edits import UNARY,proposals

START=FIRST+20000


def instance(g,k):
    ids,_=install(g,k)
    _,old=install(g-20000,k)
    return [(j+1)%12 for j in ids],1-old


def packet(arm):
    _,_,place,index=arm['code']
    return place+1 if index>=UNARY else 0


def send(source,other):
    loc=packet(source)
    bad=packet(other)
    wrong=(0,2,1,1)[loc]
    # Use -1 locally to distinguish free construction from zero (deleted).
    data=dict(intact=loc,deleted=0,wrong=wrong,restored=loc,local=-1,misleading=bad)
    return {m:bytes([v]).hex() if v>0 else '' if v==0 else None for m,v in data.items()}


def donor(d,g,k):
    a=d[g-20000,k]['arms']['live']
    b=d[g-20000,'Sequence' if k=='Concurrent' else 'Concurrent']['arms']['live']
    w,c=measure(send,a,b)
    return dict(g=g,k=k,source=a['sha'],other=b['sha'],charge=a['cost'],alternative=b['cost'],
                wires=w,cost=c)


def acquire(g,k):
    ids,s=instance(g,k)
    x=schedule(g,'uniform')[:16]
    y=[]
    seals=[]
    for i,w in enumerate(x):
        seals.append(digest(canonical([x[:i],y,w])))
        y.append(marks(k,ids,s,w))
    check(x,y)
    return dict(x=x,y=y,sha=digest(canonical([x,y])),seals=seals,prices={str(n):price(n) for n in (12,16)})


@lru_cache(1)
def receiver(h):
    return measure(model,h,'live',1000)


def force(inputs,network,msg):
    if msg is None:
        return propose(inputs,'live',network)
    v,y,flag,rows,residual,features,terms=inputs
    if not msg or not len(rows):
        code,loss=best(v,y,flag,rows,residual,[])
        return code,dict(loss=loss,offers=[])
    pos,=bytes.fromhex(msg)
    require(1<=pos<=3,'position')
    j=pos-1
    values=predict(network[0],features)[:,j]
    pick=np.argsort(values,kind='stable')[:LIMIT]
    offers=[]
    for start in range(0,len(pick),8):
        selected=rows[pick[start:start+8]]
        scores=proposals(v,y,selected,terms[UNARY:],j)
        for (flag,r),z in zip(selected,scores):
            f=int(z.argmin())
            offers.append(dict(code=[int(flag),int(r),j,UNARY+f],
                               loss=int(z[f]),losses=digest(z.tobytes())))
    winner=min(offers,key=lambda a:a['loss'])
    return winner['code'],dict(loss=winner['loss'],offers=offers,scores=digest(values.tobytes()))


def bind(x,y,wires,prior):
    data,c=measure(prepare,x,y)
    net,fee=prior
    decisions={}
    for m,w in wires.items():
        (code,log),p=measure(force,data,net,w)
        d,q=measure(materialize,code,x,y)
        require(d['head']['errors']==min(log['loss'],8*len(y)-log['loss']),'bound')
        decisions[m]=dict(d,code=code,log=log,fit=p,release=q,cost=total(fee,c,p,q))
    require(decisions['restored']['sha']==decisions['intact']['sha'],'restore')
    return dict(arms=decisions,prefix=digest(canonical([x,y])),prior=net[1],load=fee,prepare=c)


def unit(g,k,z):
    t,c=measure(acquire,g,k)
    prior=receiver((g-START+1)%8)
    fits={str(n):bind(t['x'][:n],t['y'][:n],z['wires'],prior) for n in (12,16)}
    return dict(g=g,k=k,**t,cost=c,fits=fits)


if __name__=='__main__':
    d=read('search-ent')
    archive('wire',lambda g,k:donor(d,g,k),start=START)
    wires=read('wire',START)
    archive('recipient',lambda g,k:unit(g,k,wires[g,k]),start=START)
