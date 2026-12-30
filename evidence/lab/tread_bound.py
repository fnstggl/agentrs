"""Offline Bayes diagnostics with privileged source-family knowledge.

Condition on one arm's acquired rows alone, never on another job or future
label. Treat the generator as independent uniform draws before rejection,
not a known RNG seed. No learner code is used. The posterior expectation
is not an upper bound on realized accuracy of every finite test sample.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path
import sys
import numpy as np

from .worlds.tread import device

ACTIONS = np.array(list(product(range(4), repeat=4)), dtype=np.int32)
ORIGIN = (1, 3, 4, 12)


def endpoint(moves):
    v = np.asarray(moves, dtype=np.int32)
    return ((ACTIONS @ (v % 4)) % 4 + 4 * ((ACTIONS @ (v // 4)) % 4)).astype(np.uint8)


def kernel(dest):
    return np.packbits(dest == 0).tobytes()


@lru_cache(None)
def classes(kind, order):
    """The generator samples every legal wiring equally before quotienting.

    No opposite pair rules out distance 0/1. With exactly two changes the
    original wiring witnesses distance <=2. With three, the two primitive
    moves must be on one original axis or an independent basis could retain
    both. Reachability requires independent primitive parities.
    """
    d = {'two': 2, 'three': 3}[kind]
    reps = {}
    mult = Counter()
    for edits in combinations(range(4), d):
        for replacement in product(range(1, 16), repeat=d):
            vec = list(ORIGIN)
            for i, a in zip(edits, replacement):
                vec[i] = a
            if len(set(vec)) != 4 or sum(a != b for a, b in zip(vec, ORIGIN)) != d:
                continue
            if any((x+y)%4 == (x//4+y//4)%4 == 0 for x,y in combinations(vec,2)):
                continue
            parity = [v & 5 for v in vec]
            if len(set(parity) - {0}) < 2:
                continue
            prim = [i for i,p in enumerate(parity) if p]
            if d == 2 and len(prim) < 3:
                continue
            if d == 3 and (len(prim) != 2 or prim[0]//2 != prim[1]//2):
                continue
            dst = endpoint([vec[i] for i in order])
            key = kernel(dst)
            reps.setdefault(key, dst)
            mult[key] += 1
    return [(k,reps[k],mult[k]) for k in reps]


@lru_cache(None)
def terrains():
    # Every nonzero subgroup of Z4 x Z4 contains an element of order two.
    X = np.zeros((12870,16),dtype=np.uint8)
    for i, ones in enumerate(combinations(range(16),8)):
        X[i,list(ones)] = 1
    keep = np.ones(len(X), bool)
    for shift in (2,8,10):
        keep &= np.any(X != X[:,np.arange(16)^shift], axis=1)
    X = X[keep]
    all_bits = (1<<len(X))-1
    masks = tuple(int.from_bytes(np.packbits(col, bitorder='little').tobytes(),'little')
                  for col in X.T)
    return all_bits, masks


def residue(w):
    return sum((w.count(a)%4) << (6-2*a) for a in range(4))


def analyze(h,j,kind,rows):
    # The original command order and the changed family are oracle side
    # information. The realized edited wiring enters only after inference.
    order = tuple(ORIGIN.index(x) for x in device(h,j,'keep')['graph'][0])
    table = classes(kind,order)
    all_bits,mask = terrains()
    records = [(residue(w),y) for w,y in rows]
    weights = {}
    yes = np.zeros(256, dtype=np.int64)
    for key,dst,n in table:
        candidates = all_bits
        for x,y in records:
            m = mask[dst[x]]
            candidates &= m if y else ~m
            if not candidates:
                break
        if candidates:
            weights[key] = n*candidates.bit_count()
            marginal = np.array([(m&candidates).bit_count() for m in mask])
            yes += n*marginal[dst]
    total = sum(weights.values())
    target = device(h,j,kind)
    true = endpoint(target['graph'][0])
    gold = np.array(target['labels'])[true]
    if any(gold[x]!=y for x,y in records) or kernel(true) not in weights:
        raise ValueError('inconsistent host or observation')
    return dict(possible=len(weights), prior_classes=len(table),
                completions=total, p_map=max(weights.values())/total,
                p_true=weights[kernel(true)]/total,
                ceiling=float(np.maximum(yes,total-yes).sum()/(256*total)),
                determined=int(((yes==0)|(yes==total)).sum()),
                realized=float(((yes*2>total)==gold).mean()))


def report(folder):
    for path in sorted(Path(folder).glob('h*.jsonl')):
        rows = path.read_text().splitlines()
        if len(rows)!=33:
            raise ValueError('incomplete run')
        for idx,line in enumerate(rows[1:]):
            p = json.loads(line)['payload']
            h,j,kind = p['history'],p['job'],p['kind']
            if (h,j,kind)!=(int(path.stem[1:]),idx//8,('keep','relabel','two','three')[(idx//2)%4]):
                raise ValueError('row ordering')
            if kind in ('two','three'):
                if len(p['rows'])!=32:
                    raise ValueError('incomplete observations')
                for cap in (16,32):
                    yield dict(h=h,j=j,kind=kind,arm=idx%2,cap=cap,
                               **analyze(h,j,kind,p['rows'][:cap]))


if __name__=='__main__':
    print(json.dumps([r for f in sys.argv[1:] for r in report(f)],sort_keys=True,indent=1))
