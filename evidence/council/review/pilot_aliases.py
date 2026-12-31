"""Certified sets of distinct nonidentifiable tournaments from retained traces."""
from functools import lru_cache
from pathlib import Path
import sys

if __package__:
    from . import pilot_source as s, pilot_orders as orders
else:
    import pilot_source as s, pilot_orders as orders


def movable(ranks):
    # Select one realizing voter per effective one-edge reversal.
    choices = {}
    for voter,r in enumerate(ranks):
        q = sorted(s.ROLES[1:],key=r.__getitem__)
        for x,y in zip(q,q[1:]):
            if 2*sum(t[x]>t[y] for t in ranks)==len(ranks)-1:
                choices.setdefault(tuple(sorted((x,y))),voter)
    return choices


def matching(edges):
    # Maximum matching within this explicit degree-limited family.
    adjacent = {}
    for a,b in edges:
        adjacent.setdefault(a,set()).add(b)
        adjacent.setdefault(b,set()).add(a)

    @lru_cache(None)
    def best(remaining):
        if not remaining:
            return ()
        a = min(remaining,key=lambda i:(len(adjacent[i]&remaining),i))
        result = best(remaining-{a})
        for b in sorted(adjacent[a]&remaining):
            candidate = (tuple(sorted((a,b))),)+best(remaining-{a,b})
            if len(candidate)>len(result):
                result = candidate
        return result
    result = best(frozenset(adjacent))
    best.cache_clear()
    return result


def swap(ranks,locations,changes):
    out = [list(r) for r in ranks]
    for e in changes:
        a,b = e
        r = out[locations[e]]
        s.check(abs(r[a]-r[b])==1,'adjacency')
        r[a],r[b] = r[b],r[a]
    return s.ranks(out)


def visible(words,allow,v,edges):
    # In each goal retain the first pivotal comparison among the chosen swaps.
    found = set()
    for w in words:
        candidates = set(edges)-found
        if not candidates:
            break
        check = orders.Incidence(allow,v)
        for j in range(2,len(w)+1):
            # First affected decision cannot move or disappear due to a
            # different swap from this matching. Include already found swaps.
            old = check.pivots.copy()
            if j==2:
                leader = w[0]
            prior,proposal = w[j-2:j]
            success = bool(check.wins[proposal] & (1<<leader))
            appealed = bool(not success and allow and leader!=proposal and
                            check.wins[proposal] & (1<<prior))
            check(leader,prior,proposal,success,appealed)
            hit = (check.pivots-old).intersection(edges)
            if hit:
                s.check(len(hit)==1,'disjoint swaps')
                found.update(hit)
                break
            if success or appealed:
                leader = proposal
    return sorted(found)


def record(tape,n):
    g,k = tape['g'],tape['k']
    allow,v,levels = s.world(g,k)
    paid = tape['x'][:n]
    x = s.goals(g)
    incidence = orders.Incidence(allow,v)
    z = s.signals(paid,allow,v,incidence)
    candidates = movable(v)
    hidden = candidates.keys()-incidence.pivots
    first = {tuple(sorted(w[:2])) for w in x}
    all_sets,early_sets = matching(hidden), matching(hidden&first)
    for edges in (all_sets,early_sets):
        alt = swap(v,candidates,edges)
        s.check(s.differences((allow,v),(allow,alt))[0]==len(edges),'independent swaps')
        s.check(s.signals(paid,allow,alt)==z,'combined reversal changes evidence')
    # A direct first comparison for every edge witnesses every pair
    # of different subsets in the same family on the recorded goal streams.
    alt = swap(v,candidates,early_sets)
    observed = s.signals([w[:2] for w in x],allow,v)
    other = s.signals([w[:2] for w in x],allow,alt)
    s.check({tuple(sorted(w[:2])) for w,a,b in zip(x,observed,other) if a!=b}
            ==set(early_sets),'first goal comparisons')
    witnessed = visible(x,allow,v,all_sets)
    return dict(total=len(candidates),hidden=len(hidden),matching=len(all_sets),
                first=len(early_sets),visible=max(len(early_sets),len(witnessed)),
                witness=s.digest([all_sets,early_sets,witnessed]))


def audit(root,buyer):
    rows = s.read(root,'tapes-'+buyer)
    for t in rows.values():
        orders.verify(t)
    report = {}
    for k in s.CASES[2:]:
        report[k] = {}
        for n in (16,32):
            units = [record(rows[g,k],n) for g in s.GROUPS]
            report[k][n] = {key:[t[key] for t in units] for key in
                              ('total','hidden','matching','first','visible')}
            report[k][n]['sha'] = s.digest(units)
    return report


if __name__=='__main__':
    print(s.canonical({name:audit(Path('council'),name) for name in sys.argv[1:] or orders.BUYERS}).decode())
