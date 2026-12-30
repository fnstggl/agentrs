"""Post hoc identifiability audit. Examiner only, never import in any learner.

python -m lab.stream_bound /tmp/streams89/panel{0..7}.jsonl

Assume exactly the support of the held-out synthetic parser generator, but no
prior weights, seed lookup, target kind or access to its parameter choices.
The public source and commissioning input constraints restrict the possible
semantic roles. We condition on all observed replies, including intermediate
prefix outputs. We pool all four held-out conditions without revealing which
applies. A singleton certifies sufficient evidence *inside this grammar*.
Multiplicity certifies no guaranteed recovery, not a bound on expected reward.
"""
from collections import Counter
from itertools import combinations, permutations
import json
import sys


def canonical(g, y):
    """Minimize by output/successor refinement and number from reset."""
    groups = list(y)
    while True:
        ids = {}
        new = []
        for q, out in enumerate(y):
            k = (out, *(groups[t] for t in g[q]))
            new.append(ids.setdefault(k, len(ids)))
        if new == groups:
            break
        groups = new
    representatives = {b: q for q,b in enumerate(groups)}
    order = [groups[0]]
    out = []
    for b in order:
        q = representatives[b]
        r = [y[q]]
        for t in g[q]:
            dest = groups[t]
            if dest not in order:
                order.append(dest)
            r.append(order.index(dest))
        out.append(tuple(r))
    return tuple(out)


def layouts(base, words):
    """All source-consistent maps of semantic states and input roles.

    The source's three different displayed labels fix the display map once
    states are assigned. The unused fourth output has no behavioral effect.
    """
    if len(words)!=8 or len(set(map(tuple,words)))!=8 or any(len(w)!=6 for w in words):
        raise ValueError('invalid commissioning words')
    symbols = {a for w in words for a in w}
    if not symbols < set(range(4)):
        raise ValueError('invalid commissioning alphabet')
    starts = {w[0] for w in words}
    g = base['graph']
    if len(g)!=3 or len(set(base['labels']))!=3:
        raise ValueError('invalid source')
    for a,b,c,x in permutations(range(4)):
        # Initial coverage guarantees one open and one separator at reset.
        if x in symbols or a not in starts or c not in starts:
            continue
        for quoted,field in permutations((1,2)):
            if not all(row[x]==i for i,row in enumerate(g)):
                continue
            if (g[0][a]==quoted and g[0][b] in (0,field) and g[0][c]==field
                    and g[quoted][b]==0 and g[field][a]==quoted
                    and g[field][b] in (0,field) and g[field][c]==0):
                yield (0,quoted,field),(a,b,c,x)


def support(base, words):
    """Generate independently of the host and deduplicate by behavior."""
    g, y = base['graph'],base['labels']
    space = {}
    def add(graph, lamps):
        space.setdefault(canonical(graph,lamps),(graph,lamps))
    for modes, keys in layouts(base,words):
        add(g,y)
        for delta in (1,2):
            add(g,[y[modes[(modes.index(i)+delta)%3]] for i in range(3)])
        for k in (2,3):
            for parents in combinations(range(3),k):
                # Literal next symbol, every outgoing command returns to parent.
                h = [r[:] for r in g]
                for i,p in enumerate(parents,3):
                    h[p][keys[3]] = i
                    h.append([p]*4)
                add(h,y+[y[p] for p in parents])
                # Quoted field with hidden return address, one or two levels.
                for depth in (1,2):
                    for end in keys[:3]:
                        h = [r[:] for r in g]
                        for p in parents:
                            first = len(h)
                            h[p][keys[3]] = first
                            for i in range(first,first+depth):
                                nxt = {end: p if i==first else i-1,
                                       keys[3]: min(i+1,first+depth-1)}
                                h.append([nxt.get(a,i) for a in range(4)])
                        add(h,y+[y[modes[2]]]*(k*depth))
    if not space:
        raise ValueError('no compatible public source layout')
    return space


def answers(g,y,w):
    state=0
    yield y[state]
    for a in w:
        state=g[state][a]
        yield y[state]


def consistent(base,data):
    space=support(base,[w for w,_ in data[:8]])
    prior=0
    for n in (8,16,32):
        for w,obs in data[prior:n]:
            space={k:m for k,m in space.items() if list(answers(*m,w))==list(obs)}
        yield n,set(space)
        prior=n


def fitted(g,data):
    votes=[[0]*4 for row in g]
    for w,obs in data:
        for s,v in zip(answers(g,range(len(g)),w),obs,strict=True):
            votes[s][v]+=1
    return [row.index(max(row)) for row in votes]


def audit(row):
    # The seed and kind are used only for public source retrieval and scoring.
    from .worlds.stream_edit import device
    base=device(row['seed'],'keep')[0]
    if base['graph']!=row['graphs']['source'] or len(row['data'])!=32:
        raise ValueError('source or panel size mismatch')
    possibilities=list(consistent(base,row['data']))
    target=device(row['seed'],row['kind'])[1]
    truth=canonical(target['graph'],target['labels'])
    for n,space in possibilities:
        records=row['data'][:n]
        g=row['graphs']['live'] if n>8 else base['graph']
        y=fitted(g,records)
        fits=all(list(answers(g,y,w))==list(obs) for w,obs in records)
        yield n,len(space),truth in space,canonical(g,y)==truth,fits


def summary(paths):
    counts={}
    seen=set()
    for path in paths:
        with open(path) as f:
            for line in f:
                r=json.loads(line)
                if 'history' in r:
                    continue
                key=r['seed'],r['kind']
                if key in seen:
                    raise ValueError('duplicate recipient')
                seen.add(key)
                for n,size,inside,exact,fits in audit(r):
                    stats=counts.setdefault(r['kind'],{}).setdefault(n,
                            dict(classes=Counter(),included=0,total=0,
                                 singleton=Counter(),multiple=Counter(),empty=Counter()))
                    stats['classes'][size]+=1
                    stats['included']+=int(inside)
                    stats['total']+=1
                    code='exact' if exact else ('wrong_fit' if fits else 'wrong_contradiction')
                    stats['singleton' if size==1 else 'multiple' if size else 'empty'][code]+=1
    if not seen:
        raise ValueError('no panel data')
    return counts


if __name__=='__main__':
    print(json.dumps(summary(sys.argv[1:]),sort_keys=True,indent=2))
