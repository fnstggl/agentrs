"""Rank the candidate bank, compile a single release per decision and audit exact replay."""
from functools import lru_cache
import sys
import numpy as np
from lab.terms import build
from lab.condition import execute
from .rank import VARIANTS,load,start,predict
from .edits import TOKENS,explore
from .generate import EDITS,edit
from .records import archive,read,measure,digest,canonical,require,FIRST
from .release import expand,compact
from .solve import total


def untrained(g,fit):
    net=start(g)
    return net.eval(),fit[1],fit[2],'random-'+str(g)


@lru_cache(1)
def models(g):
    d={m:measure(load,g,m) for m in VARIANTS}
    z,c=measure(untrained,g,d['both'][0])
    d['untrained']=(z,total(c,d['both'][1]))
    return d


def emit(w,s=1):
    v=build(w,s)
    raw=v.dump()
    compressed=compact(raw)
    require(expand(compressed)==raw,'coefficient codec')
    return dict(weights=w,output=s,sha=digest(raw.encode()),raw=compressed,
                nodes=len(v.ops),cells=len(v.initial),units=len(v.ops)+sum(len(a[2])
                for a in v.ops if a[0]=='gather'))


def bank(old,x,y):
    w,mask,xs,head,ll,length,z=explore([old['weights']],[x],[y])
    candidates=w[0]
    ids=np.flatnonzero(mask[0])
    logs=dict(prior=old['sha'],allowed=ids.tolist(),projections=digest(candidates.tobytes()),
        states=digest(z.tobytes()),descriptors=digest(xs.tobytes()),ll=ll[0].tolist(),terms=length[0].tolist())
    return candidates,ids,xs,z[0],logs


def choose(inputs,model):
    candidates,ids,xs,z,notes=inputs
    scores=predict(xs,model)[0]
    j=int(ids[np.argmax(scores[ids])])
    return j,dict(sha=model[3],scores=scores.tolist())


def control(d,m,n):
    candidates,ids,xs,z,notes=d
    if m=='likelihood':
        return int(ids[np.argmax(np.array(notes['ll'])[ids])])
    if m=='shortest':
        return int(ids[np.argmin(np.array(notes['terms'])[ids])])
    if m=='draw':
        return int(np.random.default_rng(44127+n).choice(ids))
    require(m=='untouched','arm')
    return 0


def fit(old,x,y,estimators):
    inputs,common=measure(bank,old,x,y)
    w,ids,xs,z,logs=inputs
    chosen,rankings,charges={},{},{}
    for m,(prior,c) in estimators.items():
        (chosen[m],rankings[m]),fee=measure(choose,inputs,prior)
        charges[m]=total(c,fee)
    for m in ('likelihood','shortest','draw','untouched'):
        chosen[m],charges[m]=measure(control,inputs,m,len(x))
    arms={}
    for m,j in chosen.items():
        require(j in ids,'duplicate')
        v,c=measure(emit,w[j].astype(int).tolist())
        require(np.array_equal(execute(expand(v['raw']),x),z[j]),'selected state')
        arms[m]=dict(v,cost=total(old['cost'],common,charges[m],c),release=c,ranking=charges[m],
                     edit=list(TOKENS[j]),chosen=j)
    root=arms['both']
    for m in EDITS:
        (terms,sign),fee=measure(edit,m,root['weights'])
        v,c=measure(emit,terms,sign)
        arms[m]=dict(v,release=c,change=fee,cost=total(old['cost'],common,charges['both'],c,fee))
    require(len({(a['nodes'],a['cells'],a['units']) for a in arms.values()})==1 and
            arms['restore']['sha']==root['sha'],'size or repair')
    return arms,dict(logs,prefix=digest(canonical([x,y])),ranking=rankings,chosen=chosen,common=common)


def unit(t,o,g):
    x,y=t['x'],t['y']
    require(digest(canonical([x,y]))==o['sha']==t['sha'],'tape')
    priors=models(g)
    logs,arms={},{}
    for n,tag in ((16,''),(32,'-cold')):
        q=o['arms']['live'+tag]
        require(o['logs'][str(n)]['prefix']==digest(canonical([x[:n],y[:n]])),'early')
        (v,z),c=measure(fit,q,x[:n],y[:n],priors)
        logs[str(n)]=dict(z,all=c)
        arms.update({m+tag:r for m,r in v.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,logs=logs)


def stable(t):
    return digest(canonical([t['sha'],{m:z['sha'] for m,z in t['arms'].items()},
            {p:{k:v for k,v in z.items() if k not in ('common','all')} for p,z in t['logs'].items()}]))


def replay(t,old,g,ref):
    z,c=measure(unit,t,old,g)
    h=stable(z)
    require(h==stable(ref),'chronological replay')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],seal=h,cost=c,actions=0)


if __name__=='__main__':
    for name in sys.argv[1:]:
        b=name.removeprefix('again-')
        a,o=read('tapes-'+b),read('learn-'+b)
        if name!=b:
            old=read('preserve-'+b)
            archive('preserve-'+name,lambda g,k:replay(a[g,k],o[g,k],g-FIRST,old[g,k]))
        else:
            archive('preserve-'+name,lambda g,k:unit(a[g,k],o[g,k],g-FIRST))
