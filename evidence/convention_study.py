"""Test sign conventions under the same support and matched computational work."""
import argparse
import json
import time

import numpy as np
import torch

from compose_study import memory, make, switched, law, C,A,r,host,paired
from diagnose_assembly import actual
from swm2.v3gpu import conventions as CV


def simulate(ops,policy,x,y):
    h=host(x,y)
    p,tr,s=r.E.research_episode(ops,h,24,None,policy=policy)
    def score(q,n):
        z=A.Host(h.X[:n],h.y[:n],h.offers,None)
        pred=r.E.deploy(q,z,None,None,x[56:])
        return round(float((pred-y[56:]).square().mean()),7)
    curve=[score(tr[n-8]['before'] if n<32 else p,n) for n in (8,12,16,24,32)]
    return p,tuple(t['row'] for t in tr),curve,score


def probe(op,f):
    # Diagnostic only, never an input to the learner.
    x=np.random.default_rng(72).uniform(-1,1,(2,4096))
    est=C.calc(op,*torch.tensor(x,dtype=torch.float32)).numpy()
    return round(float(np.corrcoef(est,f(*x))[0,1]),5)


def block(i,base,n,full):
    seed=base+i*1000
    t=time.process_time()
    rng=np.random.default_rng(seed+400)
    f=law(rng,[0,2,3][i%3])
    g=switched(rng,(i//3)%2==0)
    old=memory(seed,f)[0]
    op=memory(seed+100,g)[0]
    ops=(old,op)
    if full:
        replay=(old,memory(seed+100,g,True)[0])
    train=time.process_time()-t
    cases=['compose'] if not full else ['old','switch','compose']
    rows=[]
    for label in cases:
        j=['old','switch','compose'].index(label)
        for k in range(n):
            ident=seed+200+j*30+k
            x,y,roles=make(ident,f,g,label)
            p,ix,basecurve,_=simulate(ops,C.Search(),x,y)
            shared=C.Search(forced=ix)
            q,_,fixed,score=simulate(ops,CV.conventions(ops,shared),x,y)
            # The same number of computations under four sign choices,
            # but the choice of convention cannot see the recipient.
            # Mean over four fixed signs is evaluated separately below.
            sets=[CV.signs(ops,z) for z in range(4)]
            selected=tuple(v.sign for v in q.ops)
            raw=dict(seed=ident,case=label,base=basecurve,fixed=fixed,
                     signs=selected,graph=q.tree,original=p.tree,
                     severed=score(C.Program(q.tree,ops,q.ridge),32))
            if full:
                _,_,active,_=simulate(ops,CV.conventions(ops),x,y)
                _,_,practice,_=simulate(replay,CV.conventions(replay,shared),x,y)
                # Freeze only the orientation chosen on 8, refit the graph on all 32.
                initial,_,_=r.E.research_episode(ops,host(x,y),0,None,policy=CV.conventions(ops))
                at8=sum((u.sign<0)<<j for j,u in enumerate(initial.ops))
                # Corrupt only selection labels on rows 9..32. Restore real responses for refit.
                foreign=make(ident+500000,f,g,label)[1]
                bad=host(x,y)
                bad.reveal=lambda i:foreign[8+i]
                art,_,_=r.E.research_episode(ops,bad,24,None,policy=CV.conventions(ops,shared))
                crossed=score(art,32)
                # Restore, compare at full evidence.
                restored,_,_=r.E.research_episode(ops,host(x,y),24,None,policy=CV.conventions(ops,shared))
                assert restored.tree==q.tree and score(restored,32)==fixed[-1]
                _,_,passive,_=simulate(ops,CV.conventions(ops,C.Search(active=False)),x,y)
                which=[simulate(v,shared,x,y)[2] for v in sets]
                assert which[0]==basecurve
                assert abs(which[at8][0]-fixed[0])<1e-6
                raw.update(active=active,passive=passive,fixed_by_sign=which,initial_sign=at8,
                           locked=which[at8][-1],tree_lock=score(initial,32),cross=crossed,
                           replay=practice,restore=score(restored,32))
            raw['truth']=actual(ident,roles,label)
            rows.append(raw)
    return dict(seed=seed,idx=i,probe=[probe(old,f),probe(op,g)],rows=rows,
                training_s=train,seconds=time.process_time()-t)


def summary(data,full,blind):
    out={'cpu_seconds':sum(u['seconds'] for u in data)}
    for label in (['old','switch','compose'] if full else ['compose']):
        cases=[[r for r in b['rows'] if r['case']==label] for b in data]
        def get(fn):
            return np.array([np.mean([fn(r) for r in g],axis=0) for g in cases])
        values={key:get(lambda r:r[key]) for key in (['base','fixed','active','passive'] if full else ['base','fixed'])}
        if full:
            values['replay']=get(lambda r:r['replay'])
            values['blind']=get(lambda r:r['fixed_by_sign'][blind])
            values['uniform']=get(lambda r:np.mean(r['fixed_by_sign'],0))
        ref=values['fixed']
        out[label]=dict(curves={k:v.mean(0).round(6).tolist() for k,v in values.items()},
                        penalty={k:paired((v-ref)[:,-1]) for k,v in values.items()},
                        removed=paired(get(lambda r:r['severed'])-ref[:,-1]),
                        exact=[get(lambda r:r[k]==r['truth']).mean() for k in ('original','graph')],
                        gains=int(((values['base']-ref)[:,-1]>0).sum()))
        if full:
            out[label]['effects']={k:paired(get(lambda r:r[k])-ref[:,-1])
                                   for k in ['locked','tree_lock','cross','restore']}
            out[label]['growth']=paired((values['replay']-ref)[:,-1]-(values['replay']-ref)[:,0])
            out[label]['fixed_sign_means']=get(lambda r:np.array(r['fixed_by_sign'])[:,-1]).mean(0).tolist()
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('prefix')
    p.add_argument('--fresh',action='store_true')
    p.add_argument('--seed',type=int,default=815000)
    p.add_argument('--blocks',type=int,default=12)
    p.add_argument('--n',type=int,default=4)
    p.add_argument('--blind',type=int,default=0)
    a=p.parse_args()
    data=[]
    with open(a.prefix+'.jsonl','x') as fp:
        for i in range(a.blocks):
            b=block(i,a.seed,a.n,a.fresh)
            print(json.dumps(b,separators=(',',':')),file=fp,flush=True)
            data.append(b)
            print(i,b['probe'],np.mean([r['fixed'][-1] for r in b['rows']]),flush=True)
    with open(a.prefix+'.json','x') as fp:
        json.dump(summary(data,a.fresh,a.blind),fp,indent=2)
