"""When a population agrees on its last operator, re-open the root and a
latent predecessor together. Do not rely on the first fitting site alone."""
from bounded import Bounded
from obligations import Site,Program,Limit,gates,reachable,Counter,compile_vm
from racing import race
import numpy as np

def roots():
    # Scratch hypotheses. Grow a new function and each possible readout
    # around it. No template contains the unknown first instruction.
    for op in range(5):
        for other in (0,1,2,3,4,13,25):
            for a,b in ((5,other),(other,5)) if op==3 else ((5,other),):
                yield (2,0,1)*7+(op,a,b)

def families(tape,signs,remaining,count):
    for sign in signs:
        for g in roots():
            site=Site(g,0,remaining-count['term_calls'])
            m=site.ids
            try:
                for w,y in tape:
                    m=site.refine(w,y if sign==1 else [8-v for v in y],m)
                    if not m:break
            finally:
                count.update(site.cost)
                count['scratch_sites']+=1
            for cand in site.programs(m):
                yield sign,cand

def alternatives(ordinary,tape,cap):
    sign=ordinary.sign
    c=Counter()
    pool=list(ordinary.complete())
    archive=dict.fromkeys(pool)
    for s,cand in families(tape,[sign],cap,c):
        archive[cand]=None
    fused=Bounded(ordinary.parent,tape,sign,cap)
    fused.candidates=list(archive)
    return fused,c

def control(x,y,read,prior,seed=4081,rounds=4,trials=384,cap=2000000):
    b,m,c=race(None,x,y,trials,seed,prior)
    tape=list(zip(x.tolist(),y.tolist()))
    log=dict(beam=b.tolist(),fit=m.tolist(),bill=c.tolist(),events=[],attempts=[])
    used=0
    for index,(g,z) in enumerate(zip(b,m)):
        local=Bounded(g,tape,int(z[-1]),cap-used)
        try:
            local.complete()
        except ValueError as exc:
            log['attempts'].append([index,str(exc),dict(local.cost)])
            used+=local.cost['term_calls']
            continue
        used+=local.cost['term_calls']
        fused,work=alternatives(local,tape,cap-used)
        used+=work['term_calls']
        log.update(parent=index,local_candidates=len(local.complete()),local_work=dict(local.cost),
                   reopened=len(fused.complete()),scratch_work=dict(work),term_calls=used)
        while True:
            q=fused.choose(x.shape[1])
            log.update(work=dict(fused.cost))
            if q is None:
                log.update(artifact=fused.export(),genome=fused.complete()[0],
                           survivors=len(fused.complete()),status='local_agreement')
                return log
            w,p=q
            if len(w)>x.shape[1] or len(log['events'])>=rounds:
                log.update(status='ambiguous',pending=w)
                return log
            e=dict(word=list(w),predicted=p,local_count=len(local.complete()))
            log['events'].append(e)
            obs=read(list(w))
            e['observed']=obs
            e['compatible_local']=sum(local.read(t,w)==obs for t in local.complete())
            fused.observe(w,obs)
            # If every candidate fails, do not silently return to the old site.
            if not fused.candidates:
                log.update(status='unsupported')
                return log
    log.update(status='no_repair',term_calls=used)
    return log
