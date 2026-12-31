"""Pairwise lower bounds under shared randomness, common prefix and a one-bit refit."""
import json
from work.route import digest,canonical
from .host import answers,goals
from .archive import read,HOME,paths
from .screen import BUYERS,check


def bound(rows,b):
    records = []
    for g in range(16):
        twins = ('latch','recheck')
        keys = [f'{b}/{g}-{k}.json' for k in twins]
        a,z = [rows['buy/'+p][0]['tape'] for p in keys]
        first = next((i for i,(u,v) in enumerate(zip(a['y'],z['y'])) if u!=v),32)
        check(a['x'][:first+1]==z['x'][:first+1])
        shared = first>=16
        q = goals(g)
        y,t = [answers(g,k,q) for k in twins]
        m = sum(u!=v for u,v in zip(y,t,strict=True))
        late = [rows['32/'+p][0] for p in keys]
        for r,v in zip(late,(y,t)):
            check(r['truth']==digest(canonical(v)) and r['split']==m)
        cost = {name:sum(256-r['scores'][name]['hits'] for r in late)
                for name in ('extended-32','prior-32','extended-16','prior-16')}
        forced = min(m,256-m) if shared else 0
        if shared:
            for name in ('extended-16','prior-16'):
                u,v = [r['scores'][name] for r in late]
                check(u['sha']==v['sha'] and cost[name]>=forced)
        records.append(dict(group=g,first=None if first==32 else first+1,paired=shared,
                            disagreement=m,necessary_errors=forced,observed=cost))
    sums = {name:sum(x['observed'][name] for x in records) for name in cost}
    lower = sum(x['necessary_errors'] for x in records)
    return dict(rows=records,common=sum(x['paired'] for x in records),
                mistakes=sums,floor=lower,ceiling_hits=8192-lower,
                max_pooled_difference={n:(v-lower)/8192 for n,v in sums.items() if n.endswith('32')})


if __name__=='__main__':
    raw = read(HOME,paths)
    print(json.dumps({b:bound(raw,b) for b in BUYERS},indent=2,sort_keys=True))
