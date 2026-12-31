"""Transfer the routing expression with the ranking and all donor slots unbound."""
import json
import numpy as np
from . import host,grade,port,proposal as p
from .review import rival
from .records import read,archive,measure,digest,canonical,require,total,eligible
from .compile import emit
from .fit import package


def buy(g,k):
    d=host.device(g+1000,k)
    x,y,seals,bills=[],[],[],[]
    def tick(i):
        if i<2:
            q=[1<<i]*3
        elif i==2:
            q=[255]*3
        else:
            q=rival._test(rival._clear(y[2],y[0].index(6)))[0]
        port.order(i,q)
        seals.append(digest(canonical([x,y,q])))
        x.append(q)
        y.append(host.answer(d,q))
    for i in range(4):
        _,c=measure(tick,i)
        bills.append(c)
    return dict(g=g,k=k,installation=g+1000,x=x,y=y,seals=seals,bills=bills,
                moves=20,fields=96,replies=32,resets=4,sha=digest(canonical([x,y])))


def strip(v):
    require(emit(v['spec'])['raw']==v['raw'],'donor')
    raw=json.loads(v['raw'])
    nodes=raw['nodes']
    tests=[j for j,z in enumerate(nodes) if z[0]=='select' and nodes[z[2]][0]=='read']
    require(len(tests)==6*v['spec'][0],'recipient slots')
    # A stateless graph contributes only its default identity on the top choice.
    return [0,1 if tests else 2,2]


def simulate(programs,x):
    rows=np.array([r[1] for r in programs])
    sticky=np.array([r[0] for r in programs],bool)
    last=np.full((len(rows),len(x),6),8)
    for mask in x.T:
        good=mask[None,:,None,None]>>rows[:,None]&1
        idx=good.argmax(-1)
        top=rows[np.arange(len(rows))[:,None,None],np.arange(6),idx]
        last=np.where(sticky[:,None,None] & ((mask[None,:,None]>>last&1)>0),last,top)
    return (last[:,:,:,None]==np.arange(8)).sum(2)


def alternatives(x,y):
    port.check(x,y)
    c=y[0].index(6)
    obs=np.roll(y,-c,axis=1)
    tops=np.repeat(np.arange(8),obs[2]).tolist()
    rng=np.random.default_rng(772131)
    def order(j):
        return [j]+rng.permutation([v for v in range(8)if v!=j]).tolist()
    if len(set(tops))==1:
        sets=[[order(tops[0])]*6 for _ in range(128)]
        if tops[0]==0 and c<2:
            sets[0]=[list(range(8))]*6
    else:
        sets=[[order(j)for j in tops] for _ in range(128)]
    offers=[[m,r]for r in sets for m in (0,1)]
    pred=simulate(offers,np.array(x))
    loss=np.abs(pred-obs).sum((1,2))
    ids=np.flatnonzero(loss==loss.min())
    goal=simulate(offers,p.scenarios())
    return offers,ids,goal,dict(offers=digest(canonical(offers)),loss=loss.tolist(),choices=ids.tolist())


def select(data,wire):
    programs,ids,forecast,log=data
    if wire is not None:
        require(wire in ([0,1,2],[0,2,2]),'instruction')
        filtered=np.array([i for i in ids if programs[i][0]==int(wire[1]==1)],int)
        if len(filtered):
            ids=filtered
    z=forecast[ids]
    loss=np.zeros(len(z),int)
    for k in range(6):
        on=z>k
        n=on.sum(0,keepdims=True)
        loss+=np.where(on,len(z)-n,n).sum((1,2))
    j=int(ids[loss.argmin()])
    return programs[j],dict(wire=wire,index=j,eligible=ids.tolist(),costs=loss.tolist())


def unit(t,primary,other):
    a,ca=measure(strip,primary)
    b,cb=measure(strip,other)
    wrong=[0,3-a[1],2]
    wires=dict(intact=a,deleted=None,absent=None,wrong=wrong,restore=a,misleading=b)
    goal=host.goals(t['installation'],t['k'])
    outcomes={}
    for n in (3,4):
        x,y=t['x'][:n],t['y'][:n]
        r=dict(x=x,y=y,ok=eligible(total(*t['bills'][:n])))
        data,c=measure(alternatives,x,y)
        row={}
        for key,msg in wires.items():
            (s,w),fee=measure(select,data,msg)
            v=package(s,w,total(c,fee),digest(canonical([x,y])))
            a1=grade.one(r,v,n,goal)
            row[key]=dict(spec=s,work=w,cost=v['cost'],result=a1)
        for i,j in [('intact','restore'),('deleted','absent')]:
            require(all(row[i]['result'][z]==row[j]['result'][z] for z in ('artifact','prediction')),
                    'restoration')
        outcomes[n]=dict(candidates=data[3],shared=c,arms=row)
    return dict(t,donor=dict(artifact=primary['sha'],discovery=primary['cost'],wire=a,strip=ca),
                other=dict(artifact=other['sha'],discovery=other['cost'],wire=b,strip=cb),
                wire_bytes=len(canonical(a)),steps=outcomes)


if __name__=='__main__':
    archive('buy-reuse',buy)
    tapes=read('buy-reuse')
    donor=read('joint-rival')
    def source(g,k):
        return donor[g,k]['arms']['learned']
    archive('reuse',lambda g,k:unit(tapes[g,k],source(g,k),
                                    source(g,'Static' if k=='Sticky' else 'Sticky')))
