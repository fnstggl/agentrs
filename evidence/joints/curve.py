"""Descriptive prefix accounting on the Seeker purchases with no new intervention."""
import json
import numpy as np
from lab.joints import fit,execute
from .induce import once,init
from .interface import costs
from .records import (ROOT,canonical,commit_once,setup,receipt,path,measure,read,archive,
                      eligible,require,digest)

CAPS = (0,1,2,4,8,16,32)


def apply(raw,x,y,g):
    head = fit(execute(raw,x) if x else [],y)
    z = execute(raw,g['x'])
    return dict(z=z.tolist(),head=head.tolist(),
                q=1-float(np.square(head[z]-np.array(g['truth'])/20).mean()))


def row(s,p,t,lock,grade,goals):
    out = {}
    for m in ('uniform','early','live','shuffled'):
        cells = {}
        for n in CAPS:
            x,y = t['data']['x'][:n],t['data']['y'][:n]
            if n in (16,32):
                a,b = lock['arms'][m][str(n)],grade['arms'][m][str(n)]
                v = {j:b[j] for j in ('head','z','q')}
                c,e = a['cost'],b['cost']
                require(b['hash']==a['hash'] and b['prefix']==digest(canonical([x,y])),'lock')
            else:
                a,c = measure(once,s,x,y,p,m)
                v,e = measure(apply,a['raw'],x,y,goals)
            require(eligible(c) and eligible(e),'cap')
            bill = costs(x)
            cells[str(n)] = dict(v,program=a['raw'],hash=a['hash'],index=a['info']['index'],
                                 bill=bill,fit=c,execute=e,reused=n>=16)
        crossing = next((n for n in CAPS if cells[str(n)]['q']>=.97),None)
        out[m] = dict(curve=cells,first=crossing,
                      capped_actions=cells[str(32 if crossing is None else crossing)]['bill']['actions'])
    return dict(g=t['g'],k=t['k'],sha=t['sha'],methods=out)


def summarize(data):
    summary = {}
    for m in ('uniform','early','live','shuffled'):
        summary[m] = {}
        for k in ('Plain','Reverse','Rewire','Mesh','Stop'):
            rows = [r['methods'][m] for (_,law),r in data.items() if law==k]
            q = np.array([[r['curve'][str(n)]['q'] for n in CAPS] for r in rows])
            require(np.max(np.abs(q[:,0]-[r['methods']['uniform']['curve']['0']['q']
                for (_,law),r in data.items() if law==k]))<1e-12,'fair coding')
            counts = [r['first'] for r in rows]
            summary[m][k] = dict(q=q.mean(axis=0).tolist(),solved=(q>=.97).sum(axis=0).tolist(),
                first=counts,censored=counts.count(None),caps=list(CAPS),
                actions=sum(r['capped_actions'] for r in rows),gain=(q-q[:,0,None]).mean(0).tolist())
    return summary


if __name__=='__main__':
    if not path('curve').exists():
        t,f,g,z = [read(s) for s in ('tapes-seeker','learned-seeker','grade-learned-seeker','goals')]
        p = json.loads((ROOT/'learning.json').read_bytes())
        s = setup('curve',init)
        archive('curve',lambda i,k:row(s,p[i-340200]['priors'],t[i,k],f[i,k],g[i,k],z[i,k]))
        receipt('curve')
    summary = summarize(read('curve'))
    commit_once(ROOT/'curve.json',canonical(summary)+b'\n')
    for m,metrics in summary.items():
        for k in ('Mesh','Stop'):
            print(m,k,np.round(metrics[k]['q'],4),metrics[k]['censored'])
