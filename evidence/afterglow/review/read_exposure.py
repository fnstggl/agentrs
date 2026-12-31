"""Development-only ceilings with the target multiset known to a decoder."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import math
import numpy as np
if __package__:
    from .read_machine import Machine,lower
    from .read_world import D01,HERE,archive,eligible,goals,require,sha,signal,world
else:
    from read_machine import Machine,lower
    from read_world import D01,HERE,archive,eligible,goals,require,sha,signal,world


def ceiling(values,actual,gain):
    p=np.asarray(values).ravel()
    t=np.asarray(actual).ravel()
    require(p.dtype.kind in 'iu' and t.dtype.kind in 'iu' and len(p)==len(t)>0)
    require(min(p.min(),t.min())>=0 and max(p.max(),t.max())<=40)
    count=np.bincount(41*p.astype(int)+t,minlength=1681).reshape(41,41)
    # Score breakpoints at +/-8 are upward slope changes. An optimal
    # constant can always be found at one of the target values.
    gain_at=np.maximum(0.,1-np.abs(gain*np.subtract.outer(np.arange(41),np.arange(41)))/8)
    return float((count@gain_at).max(axis=1).sum()/len(p))


def inspect(root):
    details=[]
    values=defaultdict(list)
    bound=2*math.log(2*50000/.05)
    radius=math.sqrt(bound/8)
    no=[math.ceil(bound/(d*d))for d in (.03125,.02,.01)]
    for w in archive(root,'exposure'):
        eligible(w['cost'])
        g,k=w['g'],w['k']
        s,a,b=world(g,k)
        field=goals(g)
        actual=np.concatenate([signal(s,x)[0].ravel()for x in field])
        require(w['witness']==[[1023]+[31]*5,[31]*6])
        require(w['old']==signal(D01,w['witness'])[0].tolist())
        require(w['truth']==signal(s,w['witness'])[0].tolist())
        require(w['radius']==radius and w['minimum_n']==no)
        controls=dict(old=D01,oracle=s)
        if k=='Trail':
            controls['short']=[2,s[1],[]]
        require(sorted(controls)==sorted(w['graphs']))
        for tag,profile in controls.items():
            item=w['graphs'][tag]
            vm=Machine(lower(profile))
            vm.proof(profile)
            _,z=vm.release(w['witness'],field,profile)
            expected=ceiling(z,actual,a)
            require(abs(expected-item['ceiling'])<2e-12)
            require(dict(vm.metadata)=={u:item['artifact' if u=='sha' else u]for u in vm.metadata})
            if tag=='oracle':
                require(expected==1.)
            values[k+' '+tag].append(expected)
            details.append([g,k,tag,item['artifact'],round(expected,12)])
    return dict(digest=sha(details),graphs=len(details),radius=radius,needed=no,
                summaries={key:dict(lo=min(v),mean=math.fsum(v)/8,hi=max(v))for key,v in values.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(inspect(p.parse_args().root),sort_keys=True,indent=2))
