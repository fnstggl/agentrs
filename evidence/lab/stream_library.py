"""Frozen one-instruction library, no generator or target access.

Three source states, four commands. Add the same four-way subroutine
at one command in any nonempty subset of source contexts, giving each
context its own local state. Each instruction pointer may return to its
caller, stay local, or jump to any fixed source state. No recursion.
The fourth output category is available even if the source uses three.
"""
from itertools import product
from time import process_time_ns
import numpy as np

CANDIDATES = 1 + 3*4*2 + 4*7*5**4


def _bank(base):
    source = np.asarray(base['graph'])
    if source.shape != (3,4) or source.dtype.kind not in 'iu' or not ((0<=source)&(source<3)).all():
        raise ValueError('expected three states on four commands')
    table = np.zeros((CANDIDATES,6,4),np.int32)
    table[:,:3,:] = source
    size = np.full(CANDIDATES,3,np.int32)
    cost = np.zeros(CANDIDATES,np.int32)
    i = 1
    for s,a,t in product(range(3),range(4),range(3)):
        if source[s,a] != t:
            table[i,s,a] = t
            cost[i] = 1
            i += 1

    # Codes 0 / 1 are return / stay. Absolute pointers begin at 2.
    op = np.array(list(product(range(5),repeat=4)),np.int32)
    # Before seeing observations, prefer a short default + exceptions
    # description. Ties favor fewer contexts, then enumeration order.
    exceptions = 4 - np.maximum.reduce([(op==v).sum(1) for v in range(5)])
    absolute = (op>=2).sum(1)
    for a,mask in product(range(4),range(1,8)):
        batch = slice(i,i+len(op))
        callers = [s for s in range(3) if mask & (1<<s)]
        size[batch] += len(callers)
        cost[batch] = 2 + 4*(exceptions+absolute) + len(callers)
        for local,s in enumerate(callers,3):
            table[batch,s,a] = local
            table[batch,local] = np.where(op==0,s,np.where(op==1,local,op-2))
        i += len(op)
    assert i == CANDIDATES
    return table, size, cost


def solve(base,records):
    """Evaluate every recipe with fresh majority-label fits. Return graph and bill."""
    t0 = process_time_ns()
    hist = {}
    commands = n = 0
    for w,y in records:
        w = tuple(w)
        if len(y)!=len(w)+1 or any(a not in range(4) for a in w) or any(a not in range(4) for a in y):
            raise ValueError('invalid word or labels')
        for j,v in enumerate(y):
            if w[:j] not in hist:
                hist[w[:j]] = [0]*4
            hist[w[:j]][v] += 1
        commands += len(w)
        n += 1
    if not n:
        raise ValueError('no records')
    table,size,cost = _bank(base)
    # Shared prefixes only need one state computation. Keep the multiplicity
    # of every observation when fitting, including the reset readings.
    counts = np.zeros(CANDIDATES*6*4,np.int32)
    ix = np.arange(CANDIDATES,dtype=np.int32)
    address = {}
    for w,occ in hist.items():
        p = table[ix,address[w[:-1]],w[-1]] if w else np.zeros(CANDIDATES,np.int32)
        address[w] = p
        offset = ix*24 + 4*p
        for v,freq in enumerate(occ):
            if freq:
                counts[offset+v] += freq
    misses = commands+n-counts.reshape(CANDIDATES,6,4).max(2).sum(1)
    best = int(np.argmin(misses))
    good = np.flatnonzero(misses==misses[best])
    which = good[np.argmin(cost[good])]
    g = table[which,:size[which]].tolist()
    return g,dict(attempted=CANDIDATES,rejected=CANDIDATES-1,accepted=1,
                  fits=CANDIDATES,traversals=CANDIDATES*(len(hist)-1),
                  observed_positions=(commands+n)*CANDIDATES,
                  commands=commands,records=n,states=len(g),ties=len(good),
                  misses=int(misses[which]),recipe=int(which),
                  cpu_ns=process_time_ns()-t0)
