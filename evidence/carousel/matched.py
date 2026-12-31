"""Reuse only the public practice tapes. Resample one compatible anchor for pulse batches."""
import gzip,json,sys
from itertools import product
import numpy as np
from . import train,credit as c,search
from .records import (canonical,digest,measure,path,pack,require,total,CACHE,commit_once)


def menu():
    cols=np.array(list(product((-1,0,1),repeat=6)),np.int8)
    w=np.array([[(mask>>j)&1 for j in range(5)]+[p]
                for mask in range(1,32)for p in range(13)],np.int8)
    bank=np.zeros((3,729,43),np.int8)
    bank[:,:,0]=np.arange(3)[:,None]
    bank[:,:,1::7]=cols
    sim=search.simulate(bank.reshape(-1,43),w)
    return cols,sim.reshape(3,729,-1)


def condition(h,b,roots,x,y,tables):
    cols,pred=tables
    active=x[:,2:,:5]
    cmd=active.max(2)
    require(((cmd>0)&(cmd<=4)).all() and ((active==0)|(active==cmd[:,:,None])).all(),'pulse only')
    index=((active>0)@(1<<np.arange(5))-1)*13+x[:,2:,5]
    a=(y[:,2:]-y[:,:1]+2)%7
    ids=np.arange(len(x))
    support=np.ones((len(x),3,4,729),bool)
    for j in range(cmd.shape[1]):
        support[ids,:,cmd[:,j]-1,:]&=pred[:,:,index[:,j]].transpose(2,0,1)==a[:,j,None,None]
    sizes=support.sum(3)
    mass=sizes.prod(2)
    require((mass.sum(1)>0).all(),'no table')
    draws=np.random.default_rng([710316,h,b]).random((len(x),5))
    law=(mass.cumsum(1)<=draws[:,:1]*mass.sum(1)[:,None]).sum(1)
    keep=support[ids,law]
    idx=(keep.cumsum(2)<=draws[:,1:,None]*keep.sum(2)[:,:,None]).sum(2)
    require(np.take_along_axis(keep,idx[:,:,None],axis=2).all(),'sampled support')
    t=roots.copy()
    t[:,0,:,:4]=cols[idx].transpose(0,2,1)
    return t,dict(count=digest(sizes.tobytes()),masses=digest(mass.tobytes()),
                  chosen=digest(idx.tobytes()),weights=digest(draws.tobytes()),
                  changed=int((t!=roots).any((1,2,3)).sum()))


def batch(h,b,old,tables):
    require(old['b']==b,'batch')
    x=np.frombuffer(bytes.fromhex(old['x']),np.int8).reshape(100,24,6)
    y=np.frombuffer(bytes.fromhex(old['paid']),np.int8).reshape(100,16)
    a,v,q=c.initial(h,b,x[:,:16],y)
    require(q==old['starts'] and digest(a.tobytes())==old['anchors'] and
            digest(v.tobytes())==old['links'],'baseline')
    lookup={}
    if b%2:
        a,lookup=condition(h,b,a,x[:,:16],y,tables)
    f,r,p=c.proposal(a,v,x[:,:16],y)
    future=(c.simulate(a,v,x[:,16:])+r[:,:,None])%7
    event=dict(b=b,source=old['pre'],anchors=digest(a.tobytes()),conditional=lookup,
               feature=digest(f.tobytes()),forecast=digest(future.tobytes()),
               shift=digest(r.tobytes()),prefix=digest(p.tobytes()))
    event['pre']=digest(canonical(event))
    obs=np.frombuffer(bytes.fromhex(old['reply']),np.int8).reshape(100,8)
    t=c.targets(future,obs)
    s=c.targets(future,np.roll(obs,-1,axis=0))
    event.update(credit=digest(t.tobytes()),swap=digest(s.tobytes()))
    if not b%2:
        require(all(event[k]==old[k]for k in ('feature','forecast','prefix','shift','credit','swap')),
                'even batch drift')
    return (f,t,s,v),event


def setup(h):
    raw=path('practice-'+str(h)).read_bytes()
    old=json.loads(gzip.decompress(raw))
    require(old['h']==h,'tape')
    tables=menu()
    valid,ve=batch(h,100,old['valid'],tables)
    return old['events'],tables,valid,digest(raw),ve


def chunk(h,b,data,state):
    events,tables,valid=data[:3]
    step={}
    if b:
        (f,t,s,_),step=batch(h,b-1,events[b-1],tables)
        state=c.accumulate(state,f,t,s)
    params=c.coefficients(state)
    score=train.assess(params,valid) if b in train.STOPS else {}
    return dict(h=h,b=b,state={k:t.tobytes().hex()for k,t in state.items()},
                stat=train.seal(state),parameter=train.seal(params),event=step,validation=score)


def location(h,b):
    return CACHE/'matched'/str(h)/(str(b)+'.json')


def load(h,b=100):
    z=json.loads(location(h,b).read_bytes())
    p=c.coefficients(train.decode(z))
    require(z['h']==h and z['b']==b and train.seal(p)==z['parameter'],'prior')
    return p


def run(h,stop=100):
    require(0<=h<8,'history')
    p=path('matched-'+str(h))
    archived=json.loads(gzip.decompress(p.read_bytes()))if p.exists() else None
    data,setup_bill=measure(setup,h)
    if archived:
        setup_bill=archived['setup']
    parent=data[3]
    results=[]
    bills=[]
    validation={}
    state=train.empty()
    for b in range(101):
        f=location(h,b)
        if not f.exists():
            z,t=measure(chunk,h,b,data,state)
            z.update(parent=parent,bill=archived['bills'][b] if archived else t)
            f.parent.mkdir(parents=True,exist_ok=True)
            commit_once(f,canonical(z))
        z=json.loads(f.read_bytes())
        require((z['h'],z['b'],z['parent'])==(h,b,parent),'chain')
        state=train.decode(z)
        require(train.seal(c.coefficients(state))==z['parameter'],'replay')
        if b:
            results.append(dict(z['event'],parameter=z['parameter'],stat=z['stat']))
        if b in train.STOPS:
            validation[str(b)]=z['validation']
        bills.append(z['bill'])
        parent=digest(f.read_bytes())
        if b==stop and b<100:
            return parent
    out=dict(h=h,setup=setup_bill,source=data[3],valid=data[4],events=results,validation=validation,
             bills=bills,cost=total(setup_bill,*bills),end=parent,orders=0,moves=0)
    if archived:
        require(archived==out,'matched replay')
    else:
        commit_once(p,pack(out))
    print(h,out['cost']['cpu'],out['end'],flush=True)
    return parent


if __name__=='__main__':
    for h in sys.argv[1:]:
        run(int(h))
