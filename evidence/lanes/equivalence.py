"""Exact two-wave semantics and endpoint disagreement for eight priority lanes."""
from functools import lru_cache
from itertools import combinations, islice, permutations
from math import factorial

LANES = tuple(range(8))
FULL = 255
ORDERS = factorial(8)
ALL_ORDERS = (1<<ORDERS)-1
INPUTS = tuple(sum(1<<m for m in range(256) if (m>>i)&1) for i in LANES)


def _require(ok,msg):
    if not ok:
        raise ValueError(msg)


def _indices(bits):
    while bits:
        low = bits & -bits
        yield low.bit_length()-1
        bits ^= low


def _validate(wave):
    _require(len(wave)==8 and all(type(q) is int and 0<=q<=7 for q in wave),"invalid wave")


def signature(rule,reverse=0):
    """Hashable full-behavior key. No truth table over all integer waves."""
    _require(type(reverse) in (int,bool) and reverse in (0,1),"polarity")
    _require(1<=len(rule)<=4,"stage count")
    current = INPUTS
    for t,edges in enumerate(rule,1):
        _require(len(edges)==4,"matching size")
        dest = [None]*8
        for i,j,d in edges:
            _require(type(i) is type(j) is int and i in LANES and j in LANES and i!=j and
                     dest[i] is None and dest[j] is None,"matching")
            _require(type(d) in (int,bool) and d in (0,1) and (not d or t==len(rule)),"delay")
            u,v = current[i],current[j]
            if t<len(rule):
                dest[i],dest[j] = u&v,u|v
            else:
                a,b = (u,v) if d else (u&v,u|v)
                event = u&~v if d else 0
                dest[i] = a,b if event else a,event
                dest[j] = b,a if event else b,event
        current = tuple(dest)
    return int(reverse),current


def equivalent(a,b,flip_a=0,flip_b=0):
    return signature(a,flip_a)==signature(b,flip_b)


def _binary(mask):
    return [mask>>k&1 for k in LANES]


def refine(mask):
    """A permutation with exactly the marked lanes above the separating cut."""
    order = sorted(LANES,key=lambda i:mask>>i&1)
    return [order.index(k) for k in LANES]


def separate(left,right,rich=False):
    """Canonical keys to a legal distinguishing request, or None."""
    if left[0]!=right[0]:
        return [[0]*8,[0]*8]
    for (a,b,q),(c,d,r) in zip(left[1],right[1]):
        if a!=c:
            p,m = 0,next(_indices(a^c))
        elif q!=r:
            p = next(_indices(q^r))
            m = p
        elif b!=d:
            p,m = next(_indices(q)),next(_indices(b^d))
        else:
            continue
        return [_binary(p),refine(m) if rich else _binary(m)]
    return None


def difference(a,b,flip_a=0,flip_b=0,rich=False):
    return separate(signature(a,flip_a),signature(b,flip_b),rich)


def thresholds(wave):
    _validate(wave)
    return [sum(1<<i for i in LANES if wave[i]>=t) for t in range(1,8)]


def switched(key,prior):
    """Current-wave truth tables before output reversal for a fixed prior."""
    cuts = sum(1<<m for m in set(thresholds(prior)))
    return tuple(b if q&cuts else a for a,b,q in key[1])


def response(key,prior,current):
    masks = thresholds(current)
    values = [sum(table>>m&1 for m in masks) for table in switched(key,prior)]
    return [7-v for v in values] if key[0] else values


def predict(rule,reverse,waves):
    _require(2<=len(waves)<=4,"duration")
    for x in waves[:-2]:
        _validate(x)
    return response(signature(rule,reverse),*waves[-2:])


@lru_cache(maxsize=1)
def _rich_chains():
    # A permutation contributes to the seven proper subsets in its chain.
    rows = [bytearray(ORDERS//8) for _ in range(256)]
    for index,perm in enumerate(permutations(LANES)):
        m = 0
        for i in perm[:-1]:
            m |= 1<<i
            rows[m][index>>3] |= 1<<(index&7)
    return tuple(int.from_bytes(row,"little") for row in rows)


@lru_cache(maxsize=1024)
def _orders_hitting(event):
    result = 0
    chains = _rich_chains()
    for m in _indices(event):
        result |= chains[m]
        if result==ALL_ORDERS:
            break
    return result


def permutation_key(key):
    """Quotient for independent permutation waves only, for a calibrated head."""
    rows = []
    for a,b,q in key[1]:
        event = _orders_hitting(q) if q else 0
        if not event:
            rows.append((a,a,0))
        elif event==ALL_ORDERS:
            rows.append((b,b,0))
        elif b<a:
            rows.append((b,a,ALL_ORDERS^event))
        else:
            rows.append((a,b,event))
    return key[0],tuple(rows)


def permutation_difference(a,b,flip_a=0,flip_b=0):
    """Find a distinguishing pair of permutations, or None."""
    left = signature(a,flip_a)
    right = signature(b,flip_b)
    if left[0]!=right[0]:
        # Exact mixed-polarity detection needs both ends of a threshold chain.
        for prior in _representatives(left,right):
            f,g = switched(left,prior),switched(right,prior)
            if _anti_agreement(f,g,False)<ORDERS:
                for now in permutations(LANES):
                    if response(left,prior,now)!=response(right,prior,now):
                        return [prior,list(now)]
        return None
    for (u,v,p),(x,y,q) in zip(permutation_key(left)[1],permutation_key(right)[1]):
        for s,sp in ((u,ALL_ORDERS^p),(v,p)):
            for t,tp in ((x,ALL_ORDERS^q),(y,q)):
                if s!=t and sp&tp:
                    rank = next(_indices(sp&tp))
                    order = next(islice(permutations(LANES),rank,None))
                    return [[7-order.index(i) for i in LANES],refine(next(_indices(s^t)))]
    return None


def _representatives(left,right):
    parts = [ALL_ORDERS]
    for mask in {q for key in (left,right) for a,b,q in key[1] if q}:
        split = _orders_hitting(mask)
        parts = [v for s in parts for v in (s&split,s&~split) if v]
    for s in parts:
        rank = next(_indices(s))
        order = next(islice(permutations(LANES),rank,None))
        yield [7-order.index(i) for i in LANES]


@lru_cache(maxsize=4096)
def _avoiding(event,ties):
    if not ties:
        return ORDERS-_orders_hitting(event).bit_count()
    # Seven weakly nested threshold masks. Equal masks are allowed.
    bad = tuple(_indices(event))
    ways = [1]+[0]*255
    for _ in range(7):
        # Sum over all possible previous subsets by the subset zeta transform.
        for k in LANES:
            delta = 1<<k
            for end in range(delta,256,2*delta):
                for j in range(end,end+delta):
                    ways[j] += ways[j-delta]
        for j in bad:
            ways[j] = 0
    return sum(ways)


@lru_cache(maxsize=256)
def _outputs(tables):
    return tuple(sum(((value>>m)&1)<<i for i,value in enumerate(tables)) for m in range(256))


@lru_cache(maxsize=1024)
def _extremes(free,width):
    pairs = []
    for upper in combinations(_indices(free),width):
        a = sum(1<<entry for entry in upper)
        for lower in combinations(_indices(free^a),width):
            pairs.append((a,sum(1<<entry for entry in lower)))
    return pairs


@lru_cache(maxsize=1024)
def _anti_agreement(left,right,ties):
    # Opposite polarities. Peel equal numbers of the highest and lowest
    # remaining assignments. Their *output* lane masks must coincide.
    x,y = _outputs(left),_outputs(right)
    @lru_cache(None)
    def ways(depth,high,low):
        free = FULL^high^low
        half = free.bit_count()//2
        sizes = ((half,) if depth==4 else range(half+1)) if ties else (1,)
        count = 0
        for width in sizes:
            for a,b in _extremes(free,width):
                hi,lo = high|a,low|b
                if x[hi]!=(FULL^y[FULL^lo]) or y[hi]!=(FULL^x[FULL^lo]):
                    continue
                count += 1 if depth==4 else ways(depth+1,hi,lo)
        return count
    return ways(1,0,0)


def _prior_counts(events,ties):
    # F[S] counts priors whose active switches are all in S.
    ways = []
    for subset in range(1<<len(events)):
        avoid = 0
        for i,q in enumerate(events):
            if not (subset>>i)&1:
                avoid |= q
        ways.append(_avoiding(avoid,ties))
    for i in range(len(events)):
        for k in range(len(ways)):
            if k>>i&1:
                ways[k] -= ways[k^(1<<i)]
    return ways


def risk(left,right,ties=False):
    """Exact counts of unequal complete vectors under independent endpoint waves."""
    size = 8**8 if ties else ORDERS
    if left==right:
        return 0,size**2
    events = sorted({q for key in (left,right) for a,b,q in key[1] if q})
    code = {q:1<<i for i,q in enumerate(events)}
    total = 0
    for pattern,number in enumerate(_prior_counts(events,ties)):
        if not number:
            continue
        f,g = (tuple(b if pattern&code.get(q,0) else a for a,b,q in key[1]) for key in (left,right))
        if left[0]==right[0]:
            bad = 0
            for u,v in zip(f,g):
                bad |= u^v
            equal = _avoiding(bad,ties)
        else:
            equal = _anti_agreement(f,g,ties)
        total += number*(size-equal)
    return total,size**2


def disagreement(a,b,flip_a=0,flip_b=0,ties=False):
    return risk(signature(a,flip_a),signature(b,flip_b),ties)
