"""Descriptive paired counts. Device IDs, not contexts, are the replication units."""
from audit import verify,graph
from pack import unpack
import json
from statistics import mean
from core import check
from pathlib import Path

def report(rows):
    check(len(rows)==40 and {(r['seed'],r['name']) for r in rows}==
          {(s,k) for s in range(39001,39009) for k in ('mixed','cascade','misleading','keep','relabel')})
    n=0
    for r in rows:
        r['errors']=verify(r)
        n+=len(r['scores'])
    with open('contexts.txt','x') as f:
        for r in rows:
            print(json.dumps([r['seed'],r['name'],r['errors']],separators=(',',':')),file=f)
    print(n,'reconstructed scores')
    for k in ('cascade','mixed','misleading','keep','relabel'):
        group=[r for r in rows if r['name']==k]
        print(k,'arm whole/1024 bits/10240 exact/8 incorrect_contexts/262144')
        for key in group[0]['scores']:
            v=[r['scores'][key] for r in group]
            c=[r['errors'][key] for r in group]
            print(key,sum(a[0] for a in v),sum(a[1] for a in v),c.count(0),sum(c))
        for m in group[0]['arms']:
            a=[r['arms'][m] for r in group]
            b=[v['episode']['events'][-1] for v in a]
            print(m,'mean graph-words at 16',mean(v['work'] for v in b),
                  'contexts tried',sum(len(v.get('contexts',[])) for v in b),
                  'disagreements',sum(u['forecast'][0]!=u['forecast'][1] for v in a for u in v['buys']))
        for m in ('cold','directCold','pool','forwardCold','wider'):
            print(m,'mean graph-words at 16',mean(r['arms']['primary']['rivals']['16'][m]['work'] for r in group))
        for r in group:
            p=r['arms']['primary']
            e=p['episode']['events'][-1]
            j=e['best'][0]
            g=graph(j)
            donor=r['donors'][0][0]
            donor=(tuple(donor[0]),donor[1])
            print(r['seed'],'training errors',e['best'][1],'uses donor',g[0]==donor,
                  'repair exclusively',j>=792 and (j-792)//569 not in e['opened'],
                  'changed purchases vs blind, direct, forward',
                  *[sum(x!=y for x,y in zip(p['words'][8:16],r['arms'][q]['words'][8:16]))
                    for q in ('blind','direct','forward')])
if __name__=='__main__':
    report([json.loads(s) for s in unpack('trial').splitlines()])
