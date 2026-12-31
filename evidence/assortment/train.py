"""Atomic paired updates. Only performance, gradients' checksums and bills are public."""
from pathlib import Path
import json,sys
import numpy as np
from .learn import initial,tape,prepare,objective,grammar
from .records import CACHE,digest,canonical,require,measure,commit_once,path,pack,total

STOPS=(0,5,50,*range(100,501,50))
BANK=(0,5,50,500)
NAMES=('real','swap')


def signature(a):
    return digest(a.astype('<f8').tobytes())


def initialize(h):
    w=initial(h)
    return {k:np.stack((w,w*0,w*0)) for k in NAMES}


def step(state,j,batch):
    row=[]
    for k in NAMES:
        theta,m,v=state[k]
        loss,grad,pred=objective(theta,batch,k=='swap')
        m[:]=.9*m+.1*grad
        v[:]=.999*v+.001*grad*grad
        theta-=.004*(m/(1-.9**j))/(np.sqrt(v/(1-.999**j))+1e-8)
        require(np.isfinite(theta).all(),'numerics')
        row.append([loss,float(np.linalg.norm(grad)),signature(pred),signature(grad),signature(theta)])
    return row


def validate(state,rows):
    def losses(w):
        return [objective(w,r)[0] for r in rows]
    return {k:losses(a[0]) for k,a in state.items()}


def encode(state):
    return {k:a.astype('<f8').tobytes().hex() for k,a in state.items()}


def decode(raw):
    return {k:np.frombuffer(bytes.fromhex(a),'<f8').reshape(3,-1).copy() for k,a in raw.items()}


def savepoint(h,j):
    return CACHE/'checks'/str(h)/(str(j)+'.json')


def load(h,j):
    v=json.loads(savepoint(h,j).read_bytes())
    require(v['h']==h and v['step']==j and v['seal']==digest(canonical(v['weights'])),'state')
    return decode(v['weights'])


def fit_chunk(h,rows,check,state,last,j):
    events=[]
    for b in range(last,j):
        events.append(step(state,b+1,prepare(h,rows[b])))
    hold=validate(state,check) if j in BANK else {}
    return events,hold


def setup(h):
    grammar()
    rows=tape(h)
    return rows,[prepare(h,r) for r in rows[500:]]


def run(h,stop=500):
    if path('trained-'+str(h)).exists():
        return
    (rows,check),setup_cost=measure(setup,h)
    log=[]
    costs=[]
    hold={}
    last=0
    parent=digest(canonical(rows))
    savepoint(h,0).parent.mkdir(parents=True,exist_ok=True)
    for j in STOPS:
        p=savepoint(h,j)
        if not p.exists():
            state=initialize(h) if not j else load(h,last)
            (events,valid),bill=measure(fit_chunk,h,rows,check,state,last,j)
            raw=encode(state)
            chunk=dict(h=h,step=j,parent=parent,events=events,validation=valid,
                       cost=bill,weights=raw,seal=digest(canonical(raw)))
            if not j:
                chunk['setup']=setup_cost
            commit_once(p,canonical(chunk))
        chunk=json.loads(p.read_bytes())
        require(chunk['parent']==parent and chunk['step']==j and chunk['h']==h
                and chunk['seal']==digest(canonical(chunk['weights'])),'checkpoint')
        if not j:
            cost=chunk['setup']
        if j in BANK:
            hold[20*j]=chunk['validation']
        log.extend(chunk['events'])
        costs.append(chunk['cost'])
        parent=digest(p.read_bytes())
        last=j
        if stop==j and j<500:
            return
    require(len(log)==500,'coverage')
    out=dict(h=h,validation=hold,costs=costs,setup=cost,updates=log,
             tape=digest(canonical(rows)),end=parent,cost=total(cost,*costs))
    commit_once(path('trained-'+str(h)),pack(out))
    print(h,out['cost']['cpu'],{n:[round(float(np.mean(v[k])),7)for k in NAMES]
                              for n,v in hold.items()},flush=True)


if __name__=='__main__':
    for s in sys.argv[1:]:
        run(int(s))
