"""Compare forecasts on the same contact alternatives. No judge access."""
import json,sys
import numpy as np
from lab.graph import Program
from . import edits,credit as c,port,search,train
from .records import (archive,canonical,digest,read,require,total,measure,FIRST)
from .fit import package

ARMS=('none','zero','early','middle','learned','exchange','marginal','paid','random','identity')
LEVEL=dict(zero=0,early=1,middle=10)


def build(x,y,rows):
    _,_,_,baseline=search.start(x,y)
    links=np.vstack([edits.SINGLES,edits.PAIRS])[None]
    if baseline['direct']:
        require(rows==[port.BASE]*6,'default')
        return links,None,dict(baseline,proposals=0)
    t=np.array(rows)[None,None]
    features,r,a=c.proposal(t,links,np.array(x)[None],np.array(y)[None])
    log=dict(baseline,proposals=len(links[0]),feature=digest(features.tobytes()),
             rotation=digest(r.tobytes()),responses=digest(a.tobytes()))
    return links,features,log


def choose(h,m,rows,n,bank):
    links,f,log=bank
    info={}
    j=0
    if f is not None:
        if m=='random':
            j=int(np.random.default_rng([18912,n]).integers(31,len(links[0])))
        elif m=='paid':
            scores=f[:,31:,3]
            j=int(c.choose(scores)[0])
            info.update(scores=digest(scores.tobytes()))
        elif m!='none':
            prior=train.load(h,LEVEL.get(m,100))
            label=m if m in ('marginal','exchange') else 'learned'
            scores=c.estimates(prior,f,links)[label]
            j=int(c.choose(scores)[0])
            info.update(scores=digest(scores.tobytes()),parameter=train.seal(prior),
                        top=float(scores.max()),positive=int((np.round(scores,12)>0).sum()))
    model=edits.emit([links[0,j].tolist(),rows])
    return dict(model,work=dict(log,index=j,**info))


def change(v,kind):
    if kind=='restore':
        return edits.lower(v['spec'])
    z=json.loads(v['raw'])
    ops=z['nodes']
    gates=[]
    for i,node in enumerate(ops):
        if node[0]=='compare' and all(ops[k][0]=='gather' and len(ops[k][2])==15 for k in node[1:]):
            gates.append(i)
            if kind=='sham':
                node[1],node[2]=node[2],node[1]
    require(len(gates)==sum(j!=0 for j in v['spec'][0]),'contact sites')
    touched=[]
    for i,node in enumerate(ops):
        if node[0]=='select' and node[1] in gates:
            if kind=='cut':
                node[2]=node[3]
            touched.append(i)
    require(set(ops[i][1] for i in touched)==set(gates),'active gates')
    raw=Program(z).dump()
    return dict(v,raw=raw,sha=digest(raw.encode()),bytes=len(raw),sites=gates,selectors=touched)


def interventions(v):
    out={}
    for m in ('cut','sham','restore'):
        item,price=measure(change,v,m)
        out[m]=dict(item,work=v['work'],cost=total(v['cost'],price),prefix=v['prefix'])
    require(out['restore']['raw']==v['raw'],'restoration')
    return out


def release(h,x,y,parent):
    prefix=digest(canonical([x,y]))
    require(parent['prefix']==prefix,'anchor fit')
    rows=parent['spec'][1]
    def inputs():
        return build(x,y,rows)
    bank,bill=measure(inputs)
    out={}
    for m in ARMS:
        if m=='none':
            v,price=measure(edits.emit,[[0,0],rows])
            out[m]=dict(v,work=dict(index=0,proposals=0),prefix=prefix,upstream=parent['sha'],
                        selection=price,cost=total(parent['cost'],price))
            continue
        if m=='identity':
            bank,bill=measure(inputs)
        v,price=measure(choose,h,m,rows,len(x),bank)
        out[m]=dict(v,prefix=prefix,upstream=parent['sha'],shared=bill,selection=price,
                    cost=total(parent['cost'],bill,price))
    require(out['identity']['raw']==out['learned']['raw'] and
            out['identity']['work']==out['learned']['work'],'chooser replay')
    out.update(interventions(out['learned']))
    out['stationary']=package([0,[[0]*7 for _ in range(6)]],dict(fixed=True),
                              dict(cpu=0.,wall=0.,kib=0),prefix)
    return out


def unit(t,parents):
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        v=release(t['g']-FIRST,t['x'][:n],t['y'][:n],parents['arms']['medoid'+suffix])
        arms.update({k+suffix:q for k,q in v.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,audit='learned')


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,r=read('buy-'+b),read('challenge-'+b)
        archive('contact-'+b,lambda g,k:unit(t[g,k],r[g,k]))
