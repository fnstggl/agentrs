"""Repeated capacity decisions including sufficient information and cold controls."""
import sys,json
import numpy as np
from .records import read,archive,require,digest,canonical,measure,total,eligible
from . import host,grade,fit
from .constraints import controls,options,Evidence
from .compile import emit

TIMES=(4,8,16,32)
MODES=('retain','erase','fresh','cache','incremental','final','early')


def extend(x,y,mem):
    n=mem.get('n',0)
    fitted=[]
    saved={}
    for m in (2,3):
        if n and str(m) not in mem['sets']:
            continue
        a=Evidence(x[n:],y[n:],m)
        if a.hard:
            continue
        if n:
            old=np.array(mem['sets'][str(m)],np.int32).reshape(-1,6)
            a.checks[:,0]+=n
            a.checks=np.concatenate((old,a.checks))
            a.n=len(x)
            a.parts=[]
            for hit in (0,1):
                v=a.checks[a.checks[:,1]==hit]
                ix,b=np.unique(v[:,0],return_index=True)
                a.parts.append((ix,b,v[:,2:].T))
        saved[str(m)]=a.checks.tolist()
        fitted.append(a)
    require(fitted,'no feasible update')
    return fitted,dict(n=len(x),sets=saved)


def decide(x,y,raw,method):
    state=json.loads(raw)
    mem={}
    if method in ('fresh','final'):
        p,w=fit.infer(x,y,'center')
        return emit(p),b'{}',w
    loss=controls(x,y) if x else [0,0]
    if method=='early' or min(loss)==0:
        p=[int(np.argmin(loss)),[]]
        return emit(p),b'{}',dict(errors=loss)
    if method=='incremental':
        modes,mem=extend(x,y,state)
    else:
        modes=options(x,y)
    detail={}
    best=None
    for s in modes:
        if method=='cache' and 'issue' in state:
            old=state['issue']
            m,sizes=old['spec']
            if m==s.mode and s.verify(sizes)['consistent']:
                return old,raw,dict(cached=True)
        r=np.random.default_rng(270472+len(x))
        initial=r.integers(4,9,size=(16,20),dtype=np.int8)
        if method=='retain' and state.get('mode')==s.mode:
            initial[0]=state['weights']
        w,val,log=fit.coordinate(s,r,'center',16,4,initial)
        detail[str(s.mode)]=dict(log,calls=s.calls)
        if best is None or val<best[0]:
            best=val,[s.mode,w.tolist()]
    issue=emit(best[1])
    if method=='cache':
        mem=dict(issue=issue)
    if method=='retain':
        mem=dict(mode=best[1][0],weights=best[1][1])
    return issue,canonical(mem),detail


def unit(t):
    methods={}
    for m in MODES:
        state=b'{}'
        calls={}
        charge=[]
        for n in ((32,) if m=='final' else ((0,1,2) if m=='early' else TIMES)):
            x,y=t['x'][:n],t['y'][:n]
            (z,data,detail),cost=measure(decide,x,y,state,m)
            charge.append(cost)
            calls[n]=dict(z,prefix=digest(canonical([x,y])),detail=detail,build=cost,
                          cost=total(*charge),pre=digest(state),post=digest(data),storage=len(data))
            state=data
        methods[m]=calls
    for n in TIMES:
        require(methods['incremental'][n]['raw']==methods['erase'][n]['raw'],'order constraints')
    require(methods['fresh'][32]['raw']==methods['final'][32]['raw'],'single final call')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],methods=methods)


def evaluate(t,z):
    require(t['sha']==z['sha'],'tape')
    g,k=t['g'],t['k']
    goal=host.goals(g)
    actual=host.expected(*host.device(g,k),goal)
    arms={}
    for m,calls in z['methods'].items():
        fees=[]
        scores={}
        for n in sorted(map(int,calls)):
            a=calls[str(n)]
            out=grade.grade_one(t,a,n,goal,actual)
            fees.append(out['fee'])
            cost=total(a['cost'],*fees)
            out.update(cumulative=cost,moves=18*n)
            if not eligible(cost):
                out.update(ok=False,q=0.)
            scores[n]=out
        arms[m]=scores
    return dict(g=g,k=k,sha=t['sha'],arms=arms)


if __name__=='__main__':
    t=read('buy-adapt')
    if sys.argv[1]=='fit':
        archive('service',lambda g,k:unit(t[g,k]))
    elif sys.argv[1]=='grade':
        z=read('service')
        archive('grade-service',lambda g,k:evaluate(t[g,k],z[g,k]))
    else:
        raise ValueError('action')
