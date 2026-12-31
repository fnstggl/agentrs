"""Replay the finite evaluator-side witness diagnostics. No device calls."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np

if __package__:
    from . import visibility_check as v
else:
    import visibility_check as v


def verify(block,law,kind,masked):
    tree,sign = law
    x = np.array([[[0]*6]*8,[[0]*6]*7+[[3]*6],*block['probes']])
    v.check(x.shape==(4,8,6) and x.dtype.kind=='i' and abs(x).max()<=3,'input legality')
    v.check(np.array_equal(x[2,1:],x[3,1:]),'shared continuation')
    raw,state,wrote = v.observe(kind,tree,x)
    v.check(np.array_equal(raw,v.d01(json.loads(v.build(tree).dump()),x)),'compiled reply')
    y = sign*raw
    v.check(v.encode(block)==v.encode(dict(lots=4,probes=x[2:].tolist(),replies=y.tolist())),
            'supplementary measurements')
    if not masked:
        v.check(not x[2].any() and not x[3,1:].any() and y[2,7]!=y[3,7],'terminal')
        return
    v.check(not x[2:,2:].any() and y[2,0]==y[3,0] and y[2,1]!=y[3,1],'delayed')
    changed = state[2]!=state[3]
    hidden = wrote[2:] & (state[2:]<state[2:,::-1])
    v.check((hidden & changed).any(),'strictly hidden changed write')
    return bool(changed.sum()==1)


def finite(x,law,kind,item):
    """Check counts for the specified arithmetic enumeration and each saved stopping point."""
    tree,_ = law
    gate,value = [np.column_stack([v.arithmetic(a[i],x) for a in tree]) for i in (0,2)]
    state = (gate>0)*value
    # Zero continuation swaps both lanes in Copy. For Guard, any negative
    # lane forces its partner to zero. Otherwise the pair remains fixed.
    nonzero = state.max(1)!=0
    if kind=='guard':
        nonzero &= state.min(1)>=0
    v.check(item['long']['probes'][1][0]==x[np.flatnonzero(nonzero)[0]].tolist(),
            'first nonzero terminal')
    hidden = (gate>0) & (state<state[:,::-1])
    mask = hidden[:,0].astype(int)+2*hidden[:,1]
    order = np.lexsort((mask,state[:,1],state[:,0]))
    keys = np.column_stack([state,mask])[order]
    idx = order[np.r_[True,(keys[1:]!=keys[:-1]).any(1)]]
    reps = [(*state[i].tolist(),int(mask[i]),i) for i in idx]
    cache = {}
    def results(q):
        if q not in cache:
            keep = q if kind=='guard' else q[::-1]
            test = q[::-1] if kind=='guard' else (0,0)
            out = np.where(gate>test,value,keep)
            cache[q] = out.max(1)
        return cache[q]
    count = 0
    for a,b in combinations(reps,2):
        if max(a[:2])!=max(b[:2]):
            continue
        if not any(a[j]!=b[j] and ((a[2]|b[2])>>j)&1 for j in range(2)):
            continue
        count += 1
        rows = np.flatnonzero(results(a[:2])!=results(b[:2]))
        if len(rows):
            probes = item['masked']['probes']
            expected = [[x[rep[-1]].tolist(),x[rows[0]].tolist()] for rep in (a,b)]
            v.check(expected==[p[:2] for p in probes],'first revealing pair')
            break
    else:
        raise ValueError('missing witness')
    stats = dict(g=item['g'],law=kind,rows=len(x),representatives=len(reps),pairs=count,
                 draws=len(cache)*len(x),nonzero=int(nonzero.sum()))
    v.check(v.encode(stats)==v.encode({k:z for k,z in item.items() if k not in ('long','masked')}),
            'search accounting')
    return {key:stats[key] for key in ('rows','representatives','pairs','draws','nonzero')}


def review(path):
    data = json.loads(path.read_bytes())
    v.check(len(data)==32,'coverage')
    x = np.column_stack([(np.arange(7**6)//7**j)%7-3 for j in reversed(range(6))])
    counters = {k:Counter() for k in ('guard','copy')}
    isolated = {k:[] for k in counters}
    for i,item in enumerate(data):
        g = i//2
        k = ('guard','copy')[i%2]
        v.check(item['g']==g and item['law']==k,'order')
        law = v.laws(g)[k]
        verify(item['long'],law,k,False)
        if verify(item['masked'],law,k,True):
            isolated[k].append(g)
        counters[k].update(finite(x,law,k,item))
        counters[k].update(terminal=1,masked=1)
    lots = sum(item[task]['lots'] for task in ('long','masked') for item in data)
    return dict(record=v.digest(data),finite=counters,only_one_buffer_changed=isolated,
                work=dict(blocks=2*len(data),resets=lots,settings=48*lots,tokens=16*lots,
                          replies=8*lots,commissioning=4*len(data)))


if __name__=='__main__':
    path = Path(sys.argv[1]) if len(sys.argv)>1 else v.ROOT/'capture/limits.json'
    print(json.dumps(review(path),sort_keys=True,separators=(',',':')))
