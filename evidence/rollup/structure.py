"""Developer-side syntax diagnostics. No import by policies or score selection."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
from lab.rollup import validate,check
from lab.compose_log import schedule
from .source import systems,KINDS


def key(tree):
    if type(tree) is int:
        return (tree,)
    children = [key(x) for x in tree[1:]]
    if tree[0]!='sub':
        children.sort(key=repr)
    return (tree[0],*children)


def parts(tree):
    if type(tree) is int:
        return set()
    return {key(tree)}.union(*(parts(t) for t in tree[1:]))


@lru_cache(None)
def blend(a,b):
    # Preserve each subtree's local ordering while interleaving their events.
    if not a or not b:
        return {a+b}
    return ({a[0]+s for s in blend(a[1:],b)} |
            {b[0]+s for s in blend(a,b[1:])})


def orders(tree):
    if type(tree) is int:
        return {''}
    if len(tree)==2:
        return {s+'U' for s in orders(tree[1])}
    return {s+'B' for a in orders(tree[1]) for b in orders(tree[2]) for s in blend(a,b)}


def possible(tree):
    choices = set()
    for order in orders(tree):
        pair = tuple(order[:i].count('B') for i,v in enumerate(order) if v=='U')
        if len(pair)==2 and pair[0]!=pair[1]:
            choices.add(pair)
    return choices


def repeat(tree):
    def leaves(t):
        if type(t) is int:
            yield t
        else:
            for child in t[1:]:
                yield from leaves(child)
    copy = Counter(leaves(tree))-Counter(range(6))
    check(set(leaves(tree))==set(range(6)) and copy.total()==1)
    return next(iter(copy))


def support(tree):
    check(validate(tree)==(7,2))
    _,forest,stages = schedule()
    duplicate,allowed = repeat(tree),possible(tree)
    check(allowed<=set(combinations(range(7),2)))
    slots = [i for i,(f,s) in enumerate(zip(forest,stages,strict=True))
             if f[-1]==duplicate and tuple(sorted(map(int,s))) in allowed]
    return dict(duplicate=duplicate,allowed=sorted(allowed),slots=slots,subtrees=len(parts(tree)))


def report():
    return {k:[support(systems(g)[k][0]) for g in range(16)] for k in KINDS[3:]}


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
