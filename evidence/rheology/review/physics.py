"""Independent finite-state response and exact behavioural rank for the rheology screen."""
import json
from itertools import product
from random import Random
import numpy as np


def check(condition,why):
    if not condition:
        raise ValueError(why)


COMMANDS = list(product(range(25),range(1,4)))
SNAP = list(product(range(6,19),range(1,7),range(1,7)))
SLIDE = [(0,a,b) for a,b in product(range(1,11),repeat=2)]
BASIS = SNAP+SLIDE+[(-1,0,0)]
SCALE = [1 if c>0 else 24-a for c,a,b in BASIS]
ALIASES = [
  [(8,9),(9,9),(8,10),(9,8)],
  [(9,8),(10,8),(9,9),(10,7)],
  [(9,9),(10,9),(9,10),(10,8)]]


def closure(parts):
    # Both pair sums coincide on the initial state. Enumerate every
    # successor of every reachable joint state, with no length cutoff.
    seen = {(0,)*4}
    todo = list(seen)
    while todo:
        state = todo.pop()
        check(sum(state[:2])==sum(state[2:]),'alias violation')
        for x,p in COMMANDS:
            q = tuple(max(x-p*a,min(x+p*b,v)) for (a,b),v in zip(parts,state))
            if q not in seen:
                seen.add(q)
                todo.append(q)
    return len(seen)


def values(words,ids=None):
    # Integer state. Switches retain only between their two thresholds.
    # Slides move by positive excess in each direction.
    c,a,b = np.array(BASIS,dtype=np.int16).T
    if ids is not None:
        c,a,b = c[ids],a[ids],b[ids]
    z = np.zeros((len(words),len(c)),dtype=np.int16)
    for x,p in np.asarray(words,dtype=np.int16).transpose(1,2,0):
        x,p = x[:,None],p[:,None]
        rising = x-p*a
        falling = x+p*b
        latch = (rising>=c)|((z>0)&(falling>c))
        z = np.where(c>0,latch,z+(rising-z).clip(min=0)-(z-falling).clip(min=0))
    return z


def design(words):
    return values(words)/np.asarray(SCALE)


def lower_bound(rows):
    # A nonzero minor modulo 257 is a nonzero integer minor. Exact,
    # bounded integer arithmetic with residues in 0..256.
    x = rows.astype(np.int32)
    n = 0
    for j in range(x.shape[1]):
        candidates = np.flatnonzero(x[n:,j])
        if not len(candidates):
            continue
        i = n+candidates[0]
        x[[i,n]] = x[[n,i]]
        x[n,j:] = x[n,j:]*pow(int(x[n,j]),-1,257)%257
        tail = x[n+1:,j:]
        tail -= tail[:,:1]*x[n,j:]
        tail %= 257
        n += 1
    return n


def evidence():
    counts = [closure(s) for s in ALIASES]
    # Each identity contributes an independent relation on columns.
    effects = np.zeros((3,len(BASIS)),dtype=np.int16)
    for row,parts in zip(effects,ALIASES):
        for (a,b),sign in zip(parts,[1,1,-1,-1]):
            row[BASIS.index((0,a,b))] = sign
    check(lower_bound(effects%257)==3,'alias rank')
    rng = Random(89821)
    words = [[rng.choice(COMMANDS) for _ in range(6)] for _ in range(3072)]
    matrix = values(words)
    rank = lower_bound(matrix)
    check(rank==len(BASIS)-3 and not np.any(matrix@effects.T),'complete rank')
    probe = [[0,1]]*3+[[24,1],[0,1],[1,1]]
    meter = (1000*design([probe])[0]).round().astype(int)
    check(not meter[:468].any() and meter[468:-1].min()==43 and
          meter[468:-1].max()==714 and meter[-1]==42,'mode probe')
    return dict(states=counts,rank=rank,columns=len(BASIS),words=len(words),
                separator=dict(snap=0,slide=[43,714],keep=42,reverse=958))


if __name__=='__main__':
    print(json.dumps(evidence(),sort_keys=True))
