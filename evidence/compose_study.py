"""Composition study. Run python evidence/compose_study.py PATH_PREFIX."""
from dataclasses import replace
import argparse
import time
import json

import numpy as np
import torch

from assembly_study import A, r, law, task, host, history, paired
from swm2.v3gpu import branch as B, combine as C


def switched(rng,axis):
    a,b,c=rng.uniform(.82,1.18,3)
    slope,shift=(0.,0.) if axis else (rng.uniform(.3,.65),rng.uniform(-.15,.15))
    return lambda x,y: np.where(x+slope*y>shift,np.tanh(a*x+b*y),np.tanh(c*x-y))


def memory(seed,f,replay=False):
    t=time.process_time()
    X,Y=history(seed,f,4 if replay else 16)
    if replay:
        X,Y=X.repeat(4,1,1),Y.repeat(4,1)
    # Separate selection tasks. No final labels used for operation choice.
    vx,vy=history(seed+30,f,4)
    pool,_=A.propose(X,Y,seed+60,steps=160)
    piece=B.candidates(X,Y,seed+60,steps=160)
    sp,sc=B.predictive(pool,vx,vy),B.predictive(piece,vx,vy)
    plain,cond=pool.take(sp.argmin()),piece.take(sc.argmin())
    win=cond if sc.min()<sp.min() else plain
    return win,plain,cond,dict(time=time.process_time()-t,plain=float(sp.min()),split=float(sc.min()),
                               chosen='piece' if win is cond else 'plain')


def make(seed,f,g,case):
    if case in ['old','switch']:
        return task(seed,f if case=='old' else g,5,4,152)
    gen=np.random.default_rng(seed)
    X=gen.uniform(-1,1,(152,5))
    i,j,k,l=gen.choice(5,4,replace=False)
    if gen.random()<.5:
        f,g=g,f
    y=f(g(X[:,i],X[:,j]),f(X[:,k],X[:,l]))
    y=y*gen.choice([-1,1])*gen.uniform(.7,1.4)+gen.uniform(-.5,.5)+gen.normal(0,.03,len(X))
    return torch.tensor(X,dtype=torch.float32),torch.tensor(y,dtype=torch.float32),tuple(map(int,[i,j,k,l]))


def conventional(X,Y,Q):
    # Gaussian and polynomial kernel ridge, CV selected only on support.
    n=len(Y)
    dist=torch.cdist(X,X).square()
    test=torch.cdist(Q,X).square()
    blocks=[(1+(-dist/k).exp(),1+(-test/k).exp()) for k in (1,3,8)]
    blocks.extend([((1+X@X.T/X.shape[1])**k,(1+Q@X.T/X.shape[1])**k) for k in (1,2)])
    scores=[]
    for a,b in blocks:
        for reg in (.003,.06,.5):
            inv=torch.linalg.inv(a+torch.eye(n)*reg)
            v=inv@Y
            scores.append((float((v/inv.diag()).square().mean()),b@v))
    return min(scores,key=lambda z:z[0])[1]


def test(seed,case,f,g,ops,plain,replay,detail):
    x,y,roles=make(seed,f,g,case)
    out=dict(seed=seed,case=case,curves={},ms={})
    def measure(name,bank,policy,foreign=None):
        start=time.process_time()
        h=host(x,y)
        if foreign is not None:
            h.reveal=lambda i:foreign[8+i]
        p,tr,stats=r.E.research_episode(bank,h,24,None,policy=policy)
        out['ms'][name]=round((time.process_time()-start)*1e3,3)
        if foreign is not None:
            h.y=torch.cat([y[:8],y[torch.tensor([8+t['row'] for t in tr])]])
        def loss(P,n):
            u=A.Host(h.X[:n],h.y[:n],h.offers,None)
            prediction=r.E.deploy(P,u,None,None,x[56:])
            return round(float((prediction-y[56:]).square().mean()),7)
        out['curves'][name]=[loss(tr[n-8]['before'] if n-8<len(tr) else p,n) for n in (8,12,16,24,32)]
        if name=='new':
            out.update(locked=loss(tr[0]['before'],32),graphs=stats['proposals'],first=tr[0]['before'].tree,final=p.tree)
            if detail:
                out.update(roles=roles,trace=[{k:v for k,v in t.items() if k!='before'} for t in tr])
        if name=='stop':
            out.update(labels=len(h.y),fits=stats['fits'])
        return p,tuple(t['row'] for t in tr)
    policy=C.Search()
    p,ix=measure('new',ops,policy)
    t=time.process_time()
    at=torch.tensor([*range(8),*(8+j for j in ix)])
    out['curves']['kernel']=[round(float((conventional(x[at[:n]],y[at[:n]],x[56:])-y[56:]).square().mean()),7)
                            for n in (8,12,16,24,32)]
    out['ms']['kernel']=round((time.process_time()-t)*1e3,3)
    forced=replace(policy,forced=ix)
    measure('replay',replay,policy)
    measure('same_rows',replay,forced)
    measure('passive',ops,replace(policy,active=False))
    measure('stop',ops,replace(policy,stop=True))
    measure('plain',plain,forced)
    measure('one_kind',ops,replace(forced,mixed=False))
    measure('chain',ops,replace(forced,shapes=('pair','left3','left4')))
    measure('cross',ops,forced,make(seed+500000, f,g,case)[1])
    restored,_=measure('restore',ops,forced)
    assert p.tree==restored.tree and out['curves']['new']==out['curves']['restore']
    return out


def run(i,seed,n):
    t=time.process_time()
    rng=np.random.default_rng(seed+400)
    f=law(rng,[0,2,3][i%3])
    g=switched(rng,(i//3)%2==0)
    old,a,_,info1=memory(seed,f)
    op,b,_,info2=memory(seed+100,g)
    other,_,_,info3=memory(seed+100,g,True)
    rows=[test(seed+200+j*30+k,case,f,g,(old,op),(a,b),(old,other),k==0)
          for j,case in enumerate(['old','switch','compose']) for k in range(n)]
    return dict(seed=seed,idx=i,training=[info1,info2,info3],rows=rows,seconds=time.process_time()-t)


def summarize(records):
    out={'cpu_seconds':sum(b['seconds'] for b in records)}
    for scenario in ('old','switch','compose'):
        rows=[[r for r in b['rows'] if r['case']==scenario] for b in records]
        def metric(fn):
            return np.array([np.mean([fn(r) for r in R],axis=0) for R in rows])
        curves={k:metric(lambda r:r['curves'][k]) for k in rows[0][0]['curves']}
        gold=curves['new']
        out[scenario]=dict(curves={k:v.mean(0).round(6).tolist() for k,v in curves.items()},
            diff32={k:paired(v[:,-1]-gold[:,-1]) for k,v in curves.items()},
            diff12={k:paired(v[:,1]-gold[:,1]) for k,v in curves.items()},
            labels=metric(lambda r:r['labels']).mean(),
            lock=paired(metric(lambda r:r['locked'])-gold[:,-1]),
            growth=paired((curves['same_rows']-gold)[:,-1]-(curves['same_rows']-gold)[:,0]),
            cost_ms={k:round(metric(lambda r:r['ms'][k]).mean(),2) for k in curves})
    return out


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('prefix')
    arg.add_argument('--blocks',type=int,default=12)
    arg.add_argument('--seed',type=int,default=815000)
    arg.add_argument('--n',type=int,default=4)
    args=arg.parse_args()
    data=[]
    for i in range(args.blocks):
        rec=run(i,args.seed+1000*i,args.n)
        data.append(rec)
        with open(f'{args.prefix}_{i}.json','x') as file:
            json.dump(rec,file,separators=(',',':'),allow_nan=False)
        print(i,rec['seconds'],rec['training'],flush=True)
    with open(args.prefix+'.json','x') as file:
        json.dump(summarize(data),file,indent=2,allow_nan=False)
