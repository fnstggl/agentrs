"""Conventional exact joins on the isolating schedule, with explicit overflow flags."""
import ctypes as ct
import itertools
import os

import numpy as np


I = list(range(4)) * 6
HALF = 6**9
SAVE = 2048
POOL = 48  # only when the 2,048-record long bank overflowed
DECISIONS = 8192
CHECKS = 256
FIELDS = ('comparisons', 'bridges', 'verification_rows', 'observed_long',
          'saved_long', 'exhausted', 'max_prefix_bucket')


def _inputs(x, y):
    if len(x) not in (16,32) or len(y) != len(x):
        raise ValueError('wrong trial count')
    if any(len(row)!=2 or any(len(page)!=25 for page in row) for row in x):
        raise ValueError('page shape')
    if any(len(row)!=2 for row in y):
        raise ValueError('response shape')
    if any(type(i) is not int or i not in range(4)
           for row in x for page in row for i in page):
        raise ValueError('field or root')
    if any(type(i) is not int or i not in range(4) for row in y for i in row):
        raise ValueError('response')
    if x[:3] != [[[j]+I,[j]+I] for j in (0,1)]+[[[0]+[2]*24,[0]+I]]:
        raise ValueError('commissioning inputs')
    for a,b in x[3:]:
        if a!=[0]+I or b[0]!=0 or any(sorted(b[j:j+4])!=[0,1,2,3] for j in range(1,25,4)):
            raise ValueError('requires identity then permutation pages')
    d = y[0][0]
    values = [[(u-d)%4,(v-d)%4] for u,v in y]
    if (values[:2]!=[[0,1],[1,2]] or values[2] not in ([0,1],[2,2])
        or any(u==v for u,v in values[3:])):
        raise ValueError('contradictory responses')
    return d, int(values[2]==[2,2]), values[3:]


def _walk(z):
    word = [0]*18
    for j in reversed(range(18)):
        z, word[j] = divmod(z,6)
    return word


def _join(x, v):
    lib = ct.CDLL(os.environ.get('ITINERARY_JOIN_LIB','work/.cache/itinerary/join.so'))
    a, b = ct.c_uint8, ct.c_uint64
    lib.find_walks.argtypes = [ct.c_int, ct.POINTER(a), ct.POINTER(a),
                                ct.POINTER(b), ct.c_uint32, ct.POINTER(b)]
    lib.find_walks.restype = ct.c_int
    pages = (a*(24*len(v)))(*(c for _,p in x[3:] for c in p[1:]))
    target = (a*(2*len(v)))(*(c for z in v for c in z))
    raw = (b*SAVE)()
    info = (b*len(FIELDS))()
    if lib.find_walks(len(v),pages,target,raw,SAVE,info):
        raise RuntimeError('native join failed')
    result = dict(zip(FIELDS,info))
    result.update(prefixes=HALF,suffixes=HALF,generation_passes=2,
                  affine_steps=4*sum(6**i for i in range(1,10)),
                  lanes_per_step=26,bridge_limit=1000000,comparison_limit=50000000,
                  table_bytes=16*HALF,paid_lookups=result['verification_rows']*36,
                  storage_limit=SAVE)
    keys = sorted(raw[:result['saved_long']])
    return [_walk(z) for z in keys], result


def _pages(rng, shape):
    # Exactly balanced strata. Generate independent permutations by integer rank.
    table = np.array(list(itertools.permutations(range(4))), dtype=np.uint8)
    a = rng.integers(4, size=(*shape,6,4), dtype=np.uint8)
    half = len(a)//2
    a[:half] = table[rng.integers(24, size=(half,*shape[1:],6))]
    return a


def _separate(words):
    if len(words)<=1:
        return dict(distinct_at_least=len(words), checked_pages=0, witness=None)
    pages = _pages(np.random.default_rng(361472011), (CHECKS,))
    m = np.arange(CHECKS)[:,None]
    base = np.tile(np.arange(4,dtype=np.uint8),(CHECKS,1))
    seen = set()
    witness = None
    for index,word in enumerate(words):
        out = base
        for c in word:
            out = pages[m,c,out]
        if not index:
            first = out
        elif witness is None and np.any(out!=first):
            row, root = map(int,np.argwhere(out!=first)[0])
            witness = dict(a=words[0], b=word, page=[root]+pages[row].ravel().tolist(),
                           destinations=[int(first[row,root]),int(out[row,root])])
        seen.add(out.tobytes())
    return dict(distinct_at_least=len(seen), checked_pages=CHECKS,
                witness=witness,lookups=CHECKS*4*sum(map(len,words)))


def _choice(words, mass, threaded):
    # If one candidate has >=1/2 posterior probability it attains a pointwise
    # mode at every future input. With two equal alternatives either suffices.
    j = mass.index(max(mass))
    if 2*mass[j]>=sum(mass):
        return j,dict(scenarios=0,reason='majority or tie',lookups=0)
    rng = np.random.default_rng(593017971)
    depth = 4 if threaded else 1
    draws = min(DECISIONS, 2*(196608//len(words)))
    pages = _pages(rng, (draws,depth))
    root = rng.integers(4, size=draws, dtype=np.uint8)
    rows = np.arange(draws)
    votes = np.zeros((draws,4),np.int64)
    output = []
    for weight,word in zip(mass,words,strict=True):
        state = root
        for page in range(depth):
            for c in word:
                state = pages[rows,page,c,state]
        output.append(state)
        votes[rows,state] += weight
    score = [int(votes[rows,q].sum()) for q in output]
    return score.index(max(score)), dict(scenarios=draws,reason='conditional agreement',
        lookups=draws*depth*sum(map(len,words)),votes=score)


def solve(x,y):
    """Use only full paid rows from the registered isolating schedule."""
    offset, threaded, v = _inputs(x,y)
    short=[]
    if not threaded:
        if offset<2 and all(z==[0,1] for z in v):
            short.append([])
        for c in range(6):
            if all(p[4*c+1:4*c+3]==z for (_,p),z in zip(x[3:],v,strict=True)):
                short.append([c])
    bank,work = _join(x,v)
    complete = bool(work['exhausted'])
    size = len(short)+work['observed_long']
    # Include every short choice. If a degenerate transcript overfills the
    # decision budget, thin only the saved long strings at fixed quantiles.
    limit = len(bank) if complete and size==len(short)+len(bank) else min(POOL-len(short),len(bank))
    offered = short + [bank[(2*j+1)*len(bank)//(2*limit)] for j in range(limit)]
    mass = [4*6**18 if not w else 6**17 if len(w)==1 else 1 for w in offered]
    work.update(offset=offset,thread=threaded,short=short,complete=complete,
                short_trials=7*(1-threaded),short_row_bound=7*len(v)*(1-threaded),
                count=size if complete else None, long_count=work['observed_long'] if complete else None,
                full_bank=bool(complete and size==len(offered)), candidates=offered,mass=mass)
    if not offered:
        if complete:
            raise ValueError('no supported compatible policy')
        work.update(fallback=True)
        return [threaded,[0]*18],work
    index, choice = _choice(offered,mass,threaded)
    work.update(selected=index,decision=choice,fallback=False,**_separate(offered))
    return [threaded,offered[index]],work
