"""Optional precomputed separating schedule for an explicit surviving support.

No extra observations here. A finite bank only gives a conditional guarantee
unless it covers every compatible function.
"""
from collections import deque
if __package__:
    from .reach import separate, ZERO
else:
    from reach import separate, ZERO


def at(tree, z, x):
    law, pairs, leaves = tree
    if law == 'simple':
        return x[leaves[0]]
    ref = z if law == 'history' else x
    k = 0
    for _ in range(3):
        a,b = pairs[k]
        k = 2*k+1+int(x[a] >= ref[b])
    return x[leaves[k-7]]


def final(tree, probe):
    return at(tree, ZERO if len(probe) == 1 else probe[0], probe[-1])


def distinguish(a, b, memory):
    probe = separate(a,b)
    if probe is None:
        return None
    if memory:
        z = tuple(v or 1 for v in probe[0]) if len(probe) == 2 else (1,)*8
        positive = (z, probe[-1])
        if final(a,positive) != final(b,positive):
            return positive
    if final(a,probe) == final(b,probe):
        raise AssertionError('bad witness')
    return probe


def response(tree, books):
    for book in books:
        z = ZERO
        for x in book:
            yield at(tree, z, x)
            z = tuple(new or old for new,old in zip(x,z,strict=True))


def finish(bank):
    """Return (books, class_ids, stats). Charge books if actually purchased."""
    history = any(t[0] == 'history' for t in bank)
    reps, probes, labels = [], [], []
    signatures = {}
    calls = 0
    for i,t in enumerate(bank):
        key = tuple(final(t,p) for p in probes)
        if key in signatures:
            j = signatures[key]
            calls += 1
            probe = distinguish(t,bank[reps[j]],history)
            if probe is None:
                labels.append(j)
                continue
            probes.append(probe)
            signatures = {k+(final(bank[reps[v]],probe),):v for k,v in signatures.items()}
            key += (final(t,probe),)
        signatures[key] = len(reps)
        labels.append(len(reps))
        reps.append(i)
    if history:
        reset = deque(p for p in probes if len(p) == 1 or not all(p[0]))
        ordinary = deque(p for p in probes if len(p) == 2 and all(p[0]))
    else:
        reset, ordinary = deque(), deque(probes)
    books = []
    first = len(reset)
    while reset or ordinary:
        rows = list(reset.popleft()) if reset else []
        while ordinary and len(rows)+len(ordinary[0]) <= 8:
            rows.extend(ordinary.popleft())
        books.append(tuple(rows+[ZERO]*(8-len(rows))))
    codes = [tuple(response(t,books)) for t in bank]
    if (len(set(codes)) != len(reps) or
            any(codes[i] != codes[reps[c]] for i,c in enumerate(labels))):
        raise AssertionError('unresolved pair')
    stats = dict(syntax=len(bank), classes=len(reps), oracle_calls=calls,
                 probes=len(probes), reset_first=first, sheets=len(books))
    return tuple(books), labels, stats
