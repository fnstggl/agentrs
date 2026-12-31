"""Repeated release requests. Cost every attempted cache hit and rebuild."""
import json
import numpy as np
from . import walk,terminal,survivors as s,search,grade,host,diagnose as d,retrain,service_alt
from .compile import emit
from .records import require,measure,total,canonical,digest,archive,FIRST,read

STEPS=(16,20,24,32)
MODES=('fresh','cache','increment','warm','erase','alt','fast')


def rebuild(h,x,y):
    _,work=search.solve(x,y,20,6600,1)
    start=work['minimum']
    inputs=walk.prepare(h,start,x,y)
    bank,info=terminal.proposals(start,x,y,inputs,'joint')
    if info is None:
        return bank,0
    keep,f,_=info
    j=s.predict(f,retrain.load(h,100),keep)['learning'][0]
    return bank[keep[0]],int(keep[0,:j].sum())


def statistic(bank,x,y):
    z=search.simulate(bank,x).reshape(len(bank),-1).astype(float)
    return np.column_stack([z.sum(1),(z*z).sum(1),(z*np.ravel(y)).sum(1)])


def mse(stats,y):
    u,v,w=stats.T
    target=np.ravel(y)
    ss=v-u**2/len(target)
    slope=(w-target.mean()*u)/np.where(ss,ss,1)
    return np.maximum(0.,np.var(target)-slope*slope*ss/len(target))


def recall(h,x,y,state,mode):
    r=json.loads(state)
    bank=np.array(r['bank'],np.int32)
    m=r['n']
    require(len(x)>m and r['prefix']==digest(canonical([x[:m],y[:m]])),'history')
    stats=None
    if mode=='increment':
        stats=statistic(bank,x[m:],y[m:])+np.array(r['stats'])
        errors=mse(stats,y)
        j=int(errors.argmin())
    elif mode=='warm':
        keep=np.ones((1,len(bank)),bool)
        rng=np.random.default_rng([933122,len(x)])
        future=rng.integers(8192,size=(1,4,6))
        future[0,1]=future[0,0]
        future[0,1,0]^=32
        f=s.describe(bank[None],keep,np.array([x]),np.array([y]),future)
        j=int(s.predict(f,retrain.load(h,100),keep)['learning'][0])
        errors=search.calibrate(bank,x,y)[2]/(6*len(x))
    else:
        require(mode in ('cache','fast','erase'),'memory')
        j=0
        errors=search.calibrate(bank,x,y)[2]/(6*len(x))
    return bank,j,float(errors[j]),stats


def remember(x,y,mode,bank,j,stats):
    if mode in ('fresh','alt'):
        return b''
    if mode in ('cache','fast','erase'):
        bank=bank[j:j+1]
    if mode=='increment' and stats is None:
        stats=statistic(bank,x,y)
    return canonical(dict(bank=bank.tolist(),prefix=digest(canonical([x,y])),n=len(x),
                          stats=None if stats is None else stats.tolist()))


def issue(h,x,y,mode,state):
    stats=None
    error=None
    if state:
        bank,j,error,stats=recall(h,x,y,state,mode)
    miss=error is None or error>1.2
    if miss:
        stats=None
        if mode in ('alt','fast'):
            body,_=service_alt.other(x,y)
            bank=search.pack(body['s'])[None]
            j=0
        else:
            bank,j=rebuild(h,x,y)
    if not (miss and mode in ('alt','fast')):
        body=emit(search.unpack(bank[j]))
    data=remember(x,y,mode,bank,j,stats)
    work=dict(reason='start' if not state else 'rebuild' if miss else 'reuse',error=error,
              index=j,count=len(bank),memory=digest(data),bytes=len(data),prior=digest(state))
    return body,work,data


def unit(t,r):
    g,k=t['g'],t['k']
    goals=host.goals(g,k)
    out={}
    for mode in (*MODES,'final'):
        state=b''
        deeds={}
        prices=()
        for n in (STEPS if mode!='final' else (32,)):
            args=(g-FIRST,t['x'][:n],t['y'][:n],'fresh' if mode=='final' else mode,state)
            (v,w,state),bill=measure(issue,*args)
            if mode in ('fresh','final') and n in (16,32):
                name='joint-learning'+('-cold' if n==32 else '')
                require(v['raw']==r['arms'][name]['raw'],'service start')
            step=d.bill(t,v,bill,w,goals,n,prices)
            prices=(step['cumulative'],)
            deeds[n]=step
        out[mode]=deeds
    for n in STEPS:
        require(out['cache'][n]['body']==out['erase'][n]['body'],'erase bank to selection')
    return dict(g=g,k=k,sha=t['sha'],buy=t['cost'],arms=out)


if __name__=='__main__':
    t,r=read('buy-active'),read('last-active')
    archive('service',lambda g,k:unit(t[g,k],r[g,k]))


def shard(index,parts=2):
    from .records import CACHE,units,commit_once
    require(index in range(parts),'service shard')
    t,r=read('buy-active'),read('last-active')
    for g,k in units()[index::parts]:
        p=CACHE/'service'/f'{g}-{k}.json'
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            commit_once(p,canonical(unit(t[g,k],r[g,k])))
        print(g,k,flush=True)
