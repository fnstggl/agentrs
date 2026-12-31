"""Judge-side clean identifiability on the actual paid orders."""
from functools import lru_cache
from math import comb
import sys
from .interface import PAIRS
from .host import events, world
from .records import archive, measure, read, require


def bits(mask):
    while mask:
        v = mask&-mask
        yield v
        mask -= v


def clean_constraints(x,z,posted,pairs):
    free = (1<<len(pairs))-1
    rows = set()
    for w,y in zip(x,z,strict=True):
        ref = 0
        for a,b in zip(w,y,strict=True):
            change = a^ref
            mask = sum(1<<i for i,e in enumerate(pairs) if e&change==e)
            if b:
                rows.add(mask)
            else:
                free &= ~mask
            if b or not posted:
                ref = a
    return free, tuple(sorted({m&free for m in rows},key=lambda a:(a.bit_count(),a)))


def bound(x,z,posted,size=16,pairs=PAIRS,limit=200000):
    free,rows = clean_constraints(x,z,posted,pairs)
    visits = 0

    @lru_cache(maxsize=8192)
    def count(allowed,missing,n):
        nonlocal visits
        capacity = allowed.bit_count()
        if capacity<n:
            return 0,0,()
        if not missing:
            total = comb(capacity,n)
            witness = sum(list(bits(allowed))[:n])
            # Retain up to two examples, to find one apart from the truth.
            other = witness^((witness&-witness)|next(bits(allowed^witness))) if total>1 else None
            return total,total,(witness,other) if other is not None else (witness,)
        if not n:
            return 0,0,()
        if visits>=limit:
            return 0,comb(capacity,n),()
        visits += 1
        clause = min((m&allowed for m in missing),key=int.bit_count)
        low = high = 0
        examples = []
        for v in bits(clause):
            allowed ^= v
            a,b,s = count(allowed,tuple(m for m in missing if not m&v),n-1)
            low += a
            high += b
            if len(examples)<2:
                examples.extend(t|v for t in s[:2-len(examples)])
        return low,high,tuple(examples)
    lo,hi,found = count(free,rows,size)
    graphs = [sorted(pairs[v.bit_length()-1] for v in bits(t)) for t in found]
    count.cache_clear()
    return dict(low=lo,high=hi,visits=visits,examples=graphs,
                allowed=free.bit_count(),clauses=len(rows))


def examine(x,g,k):
    post,edges = world(g,k)[:2]
    z = [events(post,edges,w) for w in x]
    results = {}
    for mode in (False,True):
        row = bound(x,z,mode)
        if post==mode:
            require(row['high']>0,'missed source')
            row['low'] = max(row['low'],1)
        for proposal in row['examples']:
            require(all(events(mode,proposal,w)==b for w,b in zip(x,z)),'bad witness')
        results['Posted' if mode else 'Adjacent'] = row
    return results


def run(tapes,g,k):
    row = dict(g=g,k=k,sha=tapes[g,k]['sha'])
    if k in ('Adjacent','Posted'):
        for n in (16,32):
            info,cost = measure(examine,tapes[g,k]['x'][:n],g,k)
            row[str(n)] = dict(count=info,cost=cost)
    return row


if __name__=='__main__':
    buyer = sys.argv[1]
    tapes = read('tapes-'+buyer)
    archive('ident-'+buyer,lambda g,k:run(tapes,g,k))
