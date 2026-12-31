"""Repeated decisions at real prefixes. No goal is available to this process."""
import json
import numpy as np
from .records import canonical,digest,require,read,archive,measure,total,FIRST
from . import follow,guide,search,fit,gates,partial
from .review import rival

TIMES=(4,8,16,32)
METHODS=('retain','erase','cache','incremental','fresh','quick','population',
         'final','single','early')


def counts(x,y,memory):
    n=memory.get('n',0)
    a=np.array(x[n:])
    b=y[n:]
    raw=memory.get('errors',[0,0]).copy()
    for j in (1,2):
        f=np.zeros_like(a)
        f[:,j:]=a[:,j:]==a[:,:-j]
        raw[j-1]+=int(np.count_nonzero(f!=b))
    loss=[min(r,24*len(x)-r) for r in raw]
    return (int(np.argmin(loss)),loss,min(loss)<=.19*24*len(x)),dict(n=len(x),errors=raw)


def learned(x,y,params,saved):
    if not saved:
        return follow.run(x,y,params)
    theta,w=params
    i,loss,lag=fit.lag_control(x,y)
    if lag:
        return dict(partial.issue([i,[]]),work=dict(errors=loss))
    new,log=guide.offer(x,y,theta,'true',3)
    start=np.concatenate([np.array([saved['2'],saved['3']],np.int32),new],axis=1)
    return choose(x,y,start,log,w)


def choose(x,y,start,log,w=None):
    end=search.solve(x,y,64483,1,6,2048,start)
    ix=int(end[:,31].argmin())
    row=end[ix].tolist()
    a=[row[0],row[1:31]]
    log=dict(log,terminal=end.tolist(),rank=ix,evaluations=24576,starts=start.tolist())
    if w is None:
        return dict(partial.issue(a),work=log)
    menu=gates.menu(a,x,y,w)
    return dict(gates.issue(a,menu,'gate'),work=log,layout=a,menu=menu)


def ordinary(x,y,memory,increment):
    control,mem=counts(x,y,memory)
    i,loss,lag=control
    if lag:
        return dict(partial.issue([i,[]]),work=dict(errors=loss)),mem
    start=np.random.default_rng(844222+len(x)).random((2,6,30)).argsort(2)
    if increment and 'saved' in memory:
        for m in (2,3):
            start[m-2,0]=memory['saved'][str(m)][0]
    z=choose(x,y,start,dict(errors=loss))
    if increment:
        mem['saved']=follow.retain(z['work'],1)
    return z,mem


def cached(x,y,state):
    if 'layout' in state:
        a,n=state['layout'],state['n']
        pred=search.simulate(a,x[n:])
        err=state['paid']+int(np.count_nonzero(pred!=y[n:]))
        if min(err,len(x)*24-err)<=.19*24*len(x):
            _,mem=counts(x,y,state)
            mem.update(layout=a,paid=err)
            return dict(partial.issue(a),work=dict(reuse=True,paid=err)),mem
    z,mem=ordinary(x,y,state,False)
    if z['spec'][0]>=2:
        a=z['spec']
        mem.update(layout=a,paid=int(np.count_nonzero(search.simulate(a,x)!=y)))
    return z,mem


def population(x,y,state):
    loss=rival.controls(x,y)
    if min(loss)<.18*len(x)*24:
        return dict(partial.issue([int(np.argmin(loss)),[]]),work=dict(errors=loss)),state
    if len(x)<16:
        return ordinary(x,y,{},False)[0],state
    # Save exactly the continuation population that a full restart recomputes.
    bank=state.get('bank',[])
    logs=[]
    for h in range(state.get('next',8),len(x),4):
        bank,r=rival.fit(x[:h],y[:h],bank,50000,True)
        logs.append(r)
    saved=dict(bank=bank,next=len(x))
    final,r=rival.fit(x,y,bank,160000,False)
    row=final[0]
    a=[row[0],row[1:31]]
    if min(loss)<=min(row[-1],len(x)*24-row[-1])+10:
        a=[int(np.argmin(loss)),[]]
    return dict(partial.issue(a),work=dict(stages=logs+[r],selected=row)),saved


def decide(x,y,packet,method,params):
    state=json.loads(packet)
    mem={}
    if method=='early':
        z=partial.issue([0,[]])
    elif method in ('retain','erase','final','single'):
        z=learned(x,y,params,state)
        if method in ('retain','final'):
            mem=follow.retain(z['work'],3)
    elif method=='fresh':
        z=fit.release(x,y,'anneal')
    elif method=='population':
        z,mem=population(x,y,state)
    elif method in ('incremental','quick'):
        z,mem=ordinary(x,y,state,method=='incremental')
        if method=='quick':
            mem={}
    elif method=='cache':
        z,mem=cached(x,y,state)
    else:
        raise ValueError('service')
    return z,canonical(mem)


def unit(t,models,reference):
    (params,part),load=models
    routines={}
    for m in METHODS:
        state=b'{}'
        calls={}
        costs=[load] if m in ('retain','erase','final','single') else []
        for n in ((32,) if m in ('final','single') else (0,1,2) if m=='early' else TIMES):
            x,y=t['x'][:n],t['y'][:n]
            (z,data),fee=measure(decide,x,y,state,m,params)
            costs.append(fee)
            calls[n]=dict(z,prefix=digest(canonical([x,y])),pre=digest(state),post=digest(data),
                          storage=len(data),state=json.loads(data),build=fee,cost=total(*costs))
            state=data
        routines[m]=calls
    require(routines['final'][32]['raw']==routines['single'][32]['raw']==
            routines['erase'][32]['raw'],'single decision')
    for n in (16,32):
        expected=reference['arms']['rival'+('-cold' if n==32 else '')]['raw']
        require(routines['population'][n]['raw']==expected,'conventional continuation')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],methods=routines,load=load,select=part)


if __name__=='__main__':
    t=read('buy-active')
    r=read('rivals-active')
    cache={}
    def do(g,k):
        if g not in cache:
            cache[g]=measure(follow.priors,g-FIRST)
        return unit(t[g,k],cache[g],r[g,k])
    archive('service',do)
