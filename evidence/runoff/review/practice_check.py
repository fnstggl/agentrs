"""Recover the partial-link lesson outcomes from the published synthetic design."""
from collections import Counter
from pathlib import Path
from random import Random
import json
import math
import sys

from runoff.review import check_flows as r

check=r.check


def plan():
    # Circle method, site zero fixed. The last two rounds are partly or wholly unused.
    pairs=[]
    for t in range(7):
        circle=[0]+[1+(i-t)%7 for i in range(7)]
        for i in range(4):
            pairs.append((circle[i],circle[7-i]))
    check(len({tuple(sorted(q)) for q in pairs})==28,'matchings')
    return [[4],[22]]+[r.solo(i) for i in range(8)]+[r.alternate(*q) for q in pairs[:22]]


def episode(j,words):
    key=9100000+j
    kind=('Direct','Transit')[j%2]
    original,gain=r.draw(key,kind)
    model=[kind,original[1],original[2][:1+j%3]]
    # Disconnected sites retain their own sampled capacities.
    exact=[r.trace(model,x)[-1] for x in words]
    closed=[0,0]+[r.formula(model,i) for i in range(8)]
    closed.extend(r.formula(model,q[0]//18,q[1]//18) for q in words[10:])
    check(exact==closed,'partial-link arithmetic')
    noise=Random(120000+key)
    rows=[gain*m+noise.gauss(0,1.25) for m in exact]
    return rows,kind,len(model[2])


def shard(index,j):
    check(index['part']==j and math.isfinite(index['cpu']) and math.isfinite(index['wall'])
          and min(index['cpu'],index['wall'])>=0 and index['peak']>0,'resource fields')
    words=plan()
    check(index['words']==r.sha(words),'shared schedule')
    rows=[]
    census=Counter()
    for k in range(j*100,(j+1)*100):
        values,law,links=episode(k,words)
        check(len(values)==32 and all(math.isfinite(v) for v in values),'reply vector')
        census[law+str(links)]+=1
        rows.append(values)
    check(r.sha(rows)==index['reply'],'signed observations')
    return rows,census


def verify(path):
    original=path.read_bytes()
    record=json.loads(original)
    check(original==r.canonical(record)+b'\n' and set(record)=={'each','shards','x'},'practice manifest')
    words=plan()
    check(record['x']==words and record['each']==r.bill(words) and len(record['shards'])==100,'schedule and price')
    visited=Counter()
    prices=Counter()
    digests=[]
    for j,item in enumerate(record['shards']):
        y,counts=shard(item,j)
        digests.append(r.sha(y))
        visited.update(counts)
        prices.update({k:v*len(y) for k,v in r.bill(words).items()})
    check(sum(visited.values())==10000 and len(set(digests))==100,'coverage')
    return dict(manifest=r.sha(original),shards=r.sha(digests),words=r.sha(words),types=visited,
                practice_bill=prices,start=9100000,end=9109999,
                observed=[sum(1 for j in range(10000) if j%3==i) for i in range(3)])


if __name__=='__main__':
    f=Path(sys.argv[1]) if len(sys.argv)>1 else Path('runoff/practice.json')
    print(r.canonical(verify(f)).decode())
