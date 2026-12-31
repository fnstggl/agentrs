"""Read actual service packets. No new calls to the meter."""
import numpy as np
from lab.averaging import execute
from .records import read,archive,require,measure,canonical,digest,eligible
from .port import prices
from .grade import scores
from .service import CAPS,METHODS


def grade(t,goal,data):
    cache,reply = {},{}
    truth = np.asarray(goal['y'])
    def run(raw):
        return execute(raw,t['x']),execute(raw,goal['x'])
    for c in ('stream','once'):
        cadence = {}
        for m in METHODS:
            q = data[c,m]
            require(q['sha']==t['sha'] and (q['mode'],q['method'])==(c,m),'service')
            cadence[m] = {}
            total = 0.
            for n in (CAPS if c=='stream' else (32,)):
                x,y=t['x'][:n],t['y'][:n]
                w = q['records'][str(n)]
                total += w['cost']['cpu']
                require(w['total']==total and w['prefix']==digest(canonical([x,y]))
                        and w['prices']==prices(n) and w['orders']==n,'prefix')
                ok = eligible(t['cost'],10) and eligible(w['cost']) and total<=5*(4 if c=='stream' else 1)
                r = w['reply']
                graph = r['graph']
                h = digest(graph['raw'].encode())
                require(h==graph['sha'] and digest(canonical(r))==w['sha'] and ok==w['ok'],'answer')
                if h not in cache:
                    cache[h] = measure(run,graph['raw'])
                (train,z),_ = cache[h]
                a,fee = measure(scores,train[:n],z,y,truth,ok)
                require(a['head']==r['head'] and a['paid_wrong']==w['miss'],'deadline')
                cadence[m][n] = dict(a,cost=fee,artifact=h)
        for u,v in [('cache','replay'),('fresh','incremental')]:
            require(all(a['sha']==data[c,v]['records'][n]['sha']
                        for n,a in data[c,u]['records'].items()),'identity')
        reply[c] = cadence
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=reply,execution={h:f for h,(_,f) in cache.items()})


if __name__=='__main__':
    d,g=read('tapes-stars'),read('goals')
    tables={(c,m):read('service-'+m+'-'+c) for m in METHODS for c in ('stream','once')}
    archive('service-results',lambda i,k:grade(d[i,k],g[i,k],{a:v[i,k] for a,v in tables.items()}))
