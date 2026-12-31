"""Interchange transfer and ordinary candidate sets without teaching any labels."""
import numpy as np
from . import fit,grade,host,port,search
from .records import archive,read,canonical,digest,total,measure,require,json
from .reuse import FIRST_NEW,environment,goals


def combine(w,v,x,y):
    a=np.vstack([np.frombuffer(bytes.fromhex(u['work']['proposals']),'u1').reshape(-1,26)
                 for u in (w,v)])
    t=(search.simulate(a,x)!=np.abs(y)).sum(1)
    require(t.tolist()==w['work']['errors']+v['work']['errors'],'candidate source')
    i,p=search.posterior(a,t)
    return search.project(a,i,p,dict(ticks=int(len(a)*np.size(x)),
                                    proposals=digest(a.tobytes()),errors=t.tolist()))


def case(g,k,misleading,c):
    t=c['purchase']
    binding,d=environment(g,k,misleading)
    a=c['arms']['empty']['program']
    b=c['arms']['intact']['program']
    (s,w),fee=measure(combine,a,b,t['x'],t['y'])
    body=fit.package(s,w,total(a['cost'],b['cost'],fee),a['prefix'])
    mark=grade.one(t,body,16,goals(g,d))
    actual=next((set(group)for group in d[0][2]if binding[0]in group),set())
    packet=set(b['work']['bound'])
    picked=next((set(group)for group in b['s'][2]if binding[0]in group),set())
    return dict(body=body,mark=mark,overlap=len(actual&packet),empty=not packet,
                missing=not picked,used=bool(picked and picked==packet),
                cold_error=min(a['work']['errors']),biased_error=min(b['work']['errors']))


def unit(v):
    g,k=v['g'],v['k']
    return dict(g=g,k=k,cases={a:case(g,k,a=='misleading',c) for a,c in v['cases'].items()})


if __name__=='__main__':
    records=read('reuse',FIRST_NEW)
    archive('isolate',lambda g,k:unit(records[g,k]),start=FIRST_NEW)
