"""Vary only late information, reopening and restart on disjoint installations."""
import sys
import numpy as np
from . import follow,host,grade,fit,buy
from .records import archive,read,measure,total,eligible,require,digest,canonical

FIRST=773600


def acquire(g,k,narrow=False):
    opening=[[i]*24 for i in range(16)]
    if narrow:
        opening[2:]=np.random.default_rng(g+680000).integers(2,size=(14,24)).tolist()
    uniform=np.random.default_rng(g+380000).integers(30,size=(14,24)).tolist()
    recent=buy.WITNESS+uniform
    neutral=[[(i+16)%30]*24 for i in range(16)]
    scripts=dict(actual=recent,repeat=opening,neutral=neutral,mutate=recent[:8]+neutral[8:])
    rows={}
    for key,extra in scripts.items():
        t=follow.purchase(opening+extra,*host.device(g,k),host.noise(g))
        require(t['x'][:16]==opening,'opening')
        rows[key]=t
    return rows


def unit(g,k,models,narrow=False):
    tapes,acq=measure(acquire,g,k,narrow)
    t=tapes['actual']
    params,load=models
    arms={}
    def expand(key,branch,n,previous=None):
        a=tapes[branch]
        x,y=a['x'][:n],a['y'][:n]
        prev=arms[previous] if previous else None
        def build():
            return follow.run(x,y,params,follow.retain(prev['work'],1) if prev else None)
        z,bill=measure(build)
        arms[key]=dict(z,branch=branch,n=n,build=bill,previous=previous,
                       cost=total(prev['cost'] if prev else load,bill))
    expand('frozen','actual',16)
    expand('held','actual',24,'frozen')
    expand('open','actual',32,'held')
    expand('fresh','actual',32)
    expand('mutate','mutate',32,'held')
    for key in ('repeat','neutral'):
        expand(key+'24',key,24,'frozen')
        expand(key,key,32,key+'24')
    # Pure replay uses the first 16 paid reports twice. It adds no information.
    x=t['x'][:16]*2
    y=t['y'][:16]*2
    tapes['replay']=dict(x=x,y=y,orders=16,moves=416,replies=384,sha=digest(canonical([x,y])))
    expand('replay24','replay',24,'frozen')
    expand('replay','replay',32,'replay24')
    z,bill=measure(fit.release,t['x'],t['y'],'rival')
    arms['rival']=dict(z,n=32,cost=bill,build=bill,branch='actual',previous=None)
    return dict(g=g,k=k,sha=t['sha'],tapes=tapes,arms=arms,load=load,acquire=acq,ok=eligible(acq))


def evaluate(t):
    g,k=t['g'],t['k']
    a=t['tapes']['actual']
    goal=host.goals(g)
    spec,h=host.device(g,k)
    actual=host.goal_bits(spec,h,goal)
    result,local={},{}
    for m,z in t['arms'].items():
        result[m]={}
        evidence=dict(a,ok=t['ok'])
        for n in ((16,32) if m=='frozen' else (32,)):
            result[m][n]=grade.grade_one(evidence,z,n,goal,actual)
        b=dict(t['tapes'][z['branch']],ok=t['ok'])
        local[m]=grade.grade_one(b,z,z['n'],goal,actual)
    ph=grade.predict(t['arms']['frozen']['raw'],a['x'])^result['frozen'][16]['head']
    clean=host.goal_bits(spec,h,a['x'])
    def first(q):
        rows=np.argwhere(q)
        return (1+rows[0]).tolist() if len(rows) else None
    return dict(g=g,k=k,sha=t['sha'],arms=result,local=local,
                firstConflict=first(clean^h),firstError=first(ph!=clean),
                firstLateError=first((ph!=clean)&(np.arange(32)[:,None]>=16)))


def check_repair(t):
    z=evaluate(t)
    pos=z['firstError']
    repaired={}
    if pos:
        i,j=pos[0]-1,pos[1]-1
        word=t['tapes']['actual']['x'][i]
        answer=host.labels(*host.device(t['g'],t['k']),word)[j]
        for key in ('open','held','fresh','rival','frozen','neutral','repeat','replay','mutate'):
            pred=grade.predict(t['arms'][key]['raw'],[word])[0,j]^z['arms'][key][32]['head']
            repaired[key]=bool(pred==answer)
    return dict(z,repair=repaired)


if __name__=='__main__':
    name=sys.argv[2] if len(sys.argv)>2 else 'late'
    require(name in ('late','narrow'),'cohort')
    narrow=name=='narrow'
    start=FIRST+100*narrow
    if sys.argv[1]=='fit':
        cache={}
        def do(g,k):
            if g not in cache:
                cache[g]=follow.priors(g-start)
            return unit(g,k,cache[g],narrow)
        archive(name,do,start=start)
    elif sys.argv[1]=='grade':
        data=read(name,start)
        run=check_repair if narrow else evaluate
        archive('grade-'+name,lambda g,k:run(data[g,k]),start=start)
    else:
        raise ValueError('action')
