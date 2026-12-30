"""Public protocol constraints on a surviving dialogue candidate bank."""
from collections import Counter
from functools import lru_cache
import numpy as np


def rings(graph):
    # A legal orientation has one Hamiltonian column and another column
    # containing its inverse. Both orientations are eligible.
    columns = tuple(zip(*graph))
    for j,forward in enumerate(columns):
        u = 0
        reached = set()
        for _ in graph:
            reached.add(u)
            u = forward[u]
        if u or len(reached)!=len(graph):
            continue
        if any(i!=j and all(reverse[v]==u for u,v in enumerate(forward))
               for i,reverse in enumerate(columns)):
            yield j


def shape(graph):
    order = [0]
    rank = {0:0}
    result = []
    for u in order:
        for v in graph[u]:
            if v not in rank:
                rank[v] = len(order)
                order.append(v)
            result.append(rank[v])
    return bytes(result)


def minimal(graph,lamps,bill):
    colors = tuple(lamps)
    while True:
        bill['refinement_edges'] += len(graph)*4
        keys = [(colors[i],*(colors[v] for v in row)) for i,row in enumerate(graph)]
        mapping = dict.fromkeys(keys)
        if len(mapping)==len(graph):
            return True
        if len(mapping)==len(set(colors)):
            return False
        ids = {value:i for i,value in enumerate(mapping)}
        colors = tuple(ids[k] for k in keys)


def mismatches(left,right,colors,bill):
    # Count all six-command terminal disagreements, without an input sample.
    counts = {(0,0):1}
    for _ in range(6):
        future = {}
        bill['pair_edges'] += 4*len(counts)
        for (i,j),n in counts.items():
            for child in zip(left[i],right[j]):
                future[child] = n+future.get(child,0)
        counts = future
    return sum(n for (i,j),n in counts.items() if colors[i]!=colors[j])


@lru_cache(32)
def one_edge(graph):
    candidates = set()
    for s,row in enumerate(graph):
        for a in range(4):
            for v in range(len(graph)):
                trial = row[:a]+(v,)+row[a+1:]
                candidates.add(shape(graph[:s]+(trial,)+graph[s+1:]))
    return candidates


def admissible(old,lamps,forward,candidate,bill):
    n = len(old)
    clone = candidate[-1]!=4
    g = tuple(tuple(candidate[4*i:4*i+4]) for i in range(n+int(clone)))
    labels = lamps+(candidate[-1],) if clone else lamps
    changed = [(i,j) for i,row in enumerate(old) for j,k in enumerate(row) if g[i][j]!=k]
    if len(changed)!=2 or changed[0][0]==changed[1][0]:
        return False
    possible = forward-{a for _,a in changed}
    if not possible:
        return False
    if clone:
        if not all(g[i][j]==n for i,j in changed):
            return False
        # An incoming redirect may play either role in the original draw.
        # At least one possible source row must give this lamp and keep
        # the forward column unchanged while changing just one exit lamp.
        for v,row in enumerate(old):
            if lamps[v]!=labels[n] or not any(i!=v and old[i][a]!=v for i,a in changed):
                continue
            exits = [a for a in range(4) if row[a]!=g[n][a]]
            if len(exits)!=1 or not possible-{exits[0]}:
                continue
            a = exits[0]
            if lamps[row[a]]!=lamps[g[n][a]]:
                break
        else:
            return False
    else:
        if not any(g[i][a]==j for (i,a),(j,b) in (changed,changed[::-1])):
            return False
        if shape(g) in one_edge(old):
            return False
    bill['legal_routes'] += 1
    if not minimal(g,labels,bill):
        return False
    if mismatches(old,g,labels,bill)<226:
        return False
    for i,a in changed:
        row = g[i][:a]+(old[i][a],)+g[i][a+1:]
        broken = g[:i]+(row,)+g[i+1:]
        if mismatches(g,broken,labels,bill)<62:
            return False
    return True


def restrict(base,bank):
    """Filter surviving raw scripts, preserving input order and multiplicity.

    Call after lab.patch_space.screen and before solve. The base candidate
    with freely refitted lamps remains separate, handled by solve itself.
    """
    graph = tuple(map(tuple,base['graph']))
    lamps = tuple(base['labels'])
    forward = set(rings(graph))
    if not forward or bank.shape[1]!=4*(len(graph)+1)+1:
        raise ValueError('public protocol mismatch')
    bill = Counter(scripts=len(bank),orientations=len(forward))
    seen = {}
    flags = []
    for row in bank:
        key = bytes(row)
        if key not in seen:
            seen[key] = admissible(graph,lamps,forward,key,bill)
        flags.append(seen[key])
    bill.update(unique=len(seen),retained=sum(flags),kept_unique=sum(seen.values()))
    return bank[np.asarray(flags,dtype=bool)],dict(bill)
