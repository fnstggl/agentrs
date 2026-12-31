"""Rebuild delivered programs and price every prefix before reading outcomes."""
import sys
import numpy as np
from lab.condition import execute
from .records import archive, read, require, digest, canonical, eligible, measure
from .service import REQUESTS, METHODS
from .solve import total
from .grade import score
from .freeze import rebuild


def check(t,job,locked,goal):
    require(job['sha']==t['sha']==locked['sha']==digest(canonical([t['x'],t['y']])),'tape')
    result={}
    for name,deadlines in REQUESTS.items():
        request=job['runs'][name]
        require(set(request['order'])==set(request['runs'])==set(METHODS),'roster')
        result[name]={}
        ref=job['runs']['several']['runs']['fresh']
        for m,v in request['runs'].items():
            require(v['priors']==ref['priors'] and set(v['rows'])==set(map(str,deadlines)),'priors')
            bill=v['load']
            ok=eligible(bill)
            result[name][m]={}
            for n in deadlines:
                z=v['rows'][str(n)]
                a=ref['rows'][str(n)]
                x,y=t['x'][:n],t['y'][:n]
                bill=total(bill,z['cost'])
                ok=ok and eligible(bill) and z['storage']<=2**20
                valid=ok and eligible(t['cost'],10)
                require(bill==z['cumulative'] and valid==z['ok'],'budget')
                require(z['prefix']==digest(canonical([x,y])) and z['features']==a['features'],'inputs')
                raw=rebuild(z['program'])['raw']
                q=score(execute(raw,x),execute(raw,goal['x']),y,goal,valid)
                buf=canonical([raw,q['head']])
                require(q['head']==z['head'] and z['bytes']==len(buf)
                        and digest(buf)==z['delivery']==a['delivery'],'delivery')
                if n in (16,32):
                    old=locked['arms']['both' if n==16 else 'both-cold']
                    require(old['sha']==z['program']['sha'] and z['edit']==old['chosen'],'committed')
                dev=np.abs(np.subtract(z['continuous'],a['continuous']))
                result[name][m][str(n)]=dict(q,sha=z['delivery'],cpu=bill['cpu'],
                        maximum=float(dev.max()),differing=int((dev!=0).sum()),
                        edit_match=a['edit']==z['edit'],score_match=a['scores']==z['scores'])
    return result


def unit(t,job,locked,goal):
    data,fee=measure(check,t,job,locked,goal)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],marks=data,cost=fee)


if __name__=='__main__':
    for b in sys.argv[1:]:
        items=[read(stage+b) for stage in ('tapes-','service-','preserve-')]+[read('goals')]
        archive('delivery-'+b,lambda g,k:unit(*[v[g,k] for v in items]))
