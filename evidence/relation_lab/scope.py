"""Post-deployment diagnosis. Never feed diagnostics back into the search."""
from compare import Prior,Search,check,eval_many,catalog,pairs,family,test
from bundle import unpack
import numpy as np
import json,sys
from collections import Counter,defaultdict

def measure(prefix):
    p=Prior()
    gs,depth=catalog(p)
    index={g:i for i,g in enumerate(gs)}
    log=defaultdict(Counter)
    rows=[json.loads(x) for x in unpack(prefix).splitlines()]
    assert [(r['seed'],r['task']) for r in rows]==[(i,k) for i in range(68101,68109)
            for k in ['batch','both','nested','product','inverse']]
    for r in rows:
        kind,seed=r['task'],r['seed']
        fs=family(kind,seed)
        active=kind not in ('product','inverse')
        check(len(r['pair'])==1+active)
        for item in r['pair']:
            f=fs[item['side']]
            a=item['arms']['live']
            w=list(map(tuple,a['x']))
            y=a['y']
            q,z,_=test(f,seed+36000)
            extra,t,_=pairs(f,seed+41000) if active else ([],[],0)
            check(list(map(f,extra))==t)
            pred=eval_many(gs,w+q+extra)
            err=(pred!=np.array(y+z+t))
            ts=Search(p)
            ts.add(w[:8],y[:8])
            ts.grow(16)
            ts.grow(8)
            def match(h):
                check(json.loads(json.dumps(ts.snapshot()['g']))==h['g'] and len(ts.bank)==h['support'])
            match(a['initial'])
            for n in (8,16,32):
                if n==16:
                    for j in range(8,16):
                        ts.add([w[j]],[y[j]])
                        ts.grow(8)
                        match(a['log'][j-8])
                if n==32:
                    ts.add(w[16:],y[16:])
                    ts.grow(16)
                    match(a['late'])
                hits=err[:,:n].sum(1)
                perfect=(hits==0)|(hits==n)
                passes=(err[:,32:]==(hits==n)[:,None]).all(1)&perfect
                ids=np.array([index[g] for g in ts.bank])
                k=int(perfect.sum())
                u=int(passes.sum())
                v=int(perfect[ids].sum())
                b=int(passes[ids].sum())
                lock=index[ts.snapshot()['g']]
                good=int(passes[lock])
                c=log[kind,n]
                c.update(sides=1,fullFits=k,fullSupported=int(u>0),
                   fullResolved=int(u==k and k>0),localFits=v,localSupported=int(b>0),
                   localResolved=int(b==v and v>0),noSupport=int(b==0),
                   rankingMiss=int(b>0 and not good),chosenPass=good)
                if n==16:
                    predicted=np.minimum(hits,n-hits)
                    i=int(predicted.argmin())
                    check(json.loads(json.dumps(gs[i]))==a['controls']['16']['full']['g'])
                    c.update(exactlyOne=int(k==1),uniqueTape=int(v==1),
                         calls=sum(e['bill']['minority']>0 for e in a['events']),
                         liveGraphRows=a['log'][-1]['bill']['graphRows'],
                         additional=a['log'][-1]['bill']['buyExtraRows'],
                         coldGraphRows=a['controls']['16']['cold']['bill']['graphRows'],
                         pooledRows=a['controls']['16']['full']['bill']['graphRows'])
    for key,c in log.items():print(*key,dict(c))

if __name__=='__main__':measure(sys.argv[1])
