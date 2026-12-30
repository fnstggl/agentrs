"""Exact observational support on all four-press trials. Development only."""
from collections import Counter
from functools import lru_cache
from itertools import permutations, product
import json

if __package__:
    from .routing_check import BITS, WORDS, fixtures, profiles, need
else:
    from routing_check import BITS, WORDS, fixtures, profiles, need


SHORT = [()]+[q for q in WORDS if len(q)<4]


def fill(edges):
    """Complete a partial permutation. Repeated equations are harmless."""
    known = {}
    for dest,src in edges:
        if known.setdefault(dest,src)!=src:
            return
    if len(set(known.values()))<len(known):
        return
    empty = [d for d in range(8) if d not in known]
    missing = [s for s in range(8) if s not in known.values()]
    for tail in permutations(missing):
        values = known.copy()
        values.update(zip(empty,tail,strict=True))
        yield tuple(values[d] for d in range(8))


def memory_support(table,flip,counts):
    if any(mask not in BITS for mask in table.values()):
        return
    src = {w:BITS.index(mask) for w,mask in table.items()}
    for special,trigger,other in permutations(range(3)):
        def fixed(x):
            return [(src[v],src[(x,)+v]) for v in SHORT]
        # The initial latch has no effect on suffixes with no special press.
        forced = [(src[v],src[(trigger,)+v]) for v in SHORT if special not in v]
        for t in fill(forced):
            counts["triggers"] += 1
            alt = {v:t.index(src[(trigger,)+v]) for v in SHORT}
            short = [v for v in SHORT if len(v)<3]
            if alt[()] or any(alt[(trigger,)+v]!=t[src[v]] for v in short):
                continue
            inv = [(alt[(special,)+v],alt[v]) for v in short]
            fwd = [(alt[v],alt[(other,)+v]) for v in short]
            for sp,op in product(fill(fixed(special)+inv),fill(fixed(other)+fwd)):
                menus = {special:sp,trigger:t,other:op}
                yield "memory",tuple(menus[x] for x in range(3)),special,trigger,flip


@lru_cache(maxsize=256)
def motion(p):
    return tuple(sum((u>>j&1)<<d for d,j in enumerate(p)) for u in range(256))


def inverse(p):
    return tuple(p.index(i) for i in range(8))


def choices(ref,need_after,c,counts):
    """Enumerate all destination-to-source bijections for one button."""
    def unit(i,neg):
        return (255 if neg else 0)^(1<<i)
    def allowed(d,j):
        # Mark j alone or unmark j alone. Choose the form that forces forward.
        if ref[unit(d,c==j)]!=need_after[unit(j,c==j)]:
            return False
        if c>=0 and ref[unit(j,c!=d)]!=need_after[unit(d,c!=d)]:
            return False
        return True
    domain = {d:[j for j in range(8) if allowed(d,j)] for d in range(8)}
    order = sorted(domain,key=lambda d:len(domain[d]))
    p = [-1]*8
    def extend(k):
        if k==8:
            counts["motions"] += 1
            fwd = motion(tuple(p))
            rev = motion(inverse(p)) if c>=0 else fwd
            for u,want in enumerate(need_after):
                counts["load_checks"] += 1
                after = rev[u] if c>=0 and (u>>c)&1 else fwd[u]
                if ref[after]!=want:
                    return
            yield tuple(p)
        else:
            d = order[k]
            for j in domain[d]:
                if j not in p:
                    p[d] = j
                    yield from extend(k+1)
                    p[d] = -1
    yield from extend(0)


def mark_support(table,flip,counts):
    def fingerprint(prefix):
        return tuple(sum((table[prefix+q]>>u&1)<<j for j,q in enumerate(SHORT))
                     for u in range(256))
    ref = fingerprint(())
    need_after = [fingerprint((x,)) for x in range(3)]
    basic = [list(choices(ref,col,-1,counts)) for col in need_after]
    for p in product(*basic):
        yield "plain",p,-1,-1,flip
    for k in range(3):
        if not all(basic[x] for x in range(3) if x!=k):
            continue
        for c in range(8):
            routes = basic.copy()
            routes[k] = list(choices(ref,need_after[k],c,counts))
            for p in product(*routes):
                yield "load",p,k,c,flip


def support(spec):
    data = profiles(spec)
    work = Counter()
    rows = list(memory_support(data,spec[-1],work))
    rows.extend(mark_support(data,spec[-1],work))
    need(spec in rows and len(rows)==len(set(rows)),"missing truth or duplicate")
    for row in rows:
        need(profiles(row)==data,"not observationally equivalent")
    return rows,work


def run():
    groups,controls = {},{}
    for name,spec in fixtures():
        rows,work = support(spec)
        counts = Counter(row[0] for row in rows)
        result = dict(named=len(rows),modes=dict(counts),work=work)
        if isinstance(name,tuple):
            group,mode = name
            groups.setdefault(group,{})[mode] = result
        else:
            controls[name] = result
    return dict(groups=groups,controls=controls)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
