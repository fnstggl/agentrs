"""Classify retry behavior by changed-context transitions."""
from collections import Counter
from itertools import combinations,product

FREE = (0,1,2,4,6)
FIXED = (3,5,7)
ALL = (1<<32)-1
# Each row fixes the three proposal flags. Columns vary the other five features.
BITS = tuple(tuple(sum(1<<p for p in range(32) if
                      ((p>>FREE.index(i)) if i in FREE else (q>>FIXED.index(i))) & 1)
                   for i in range(8)) for q in range(8))


def contexts(guard):
    result = []
    for row in BITS:
        mask = 0
        for i,b,j,c in guard:
            mask |= (row[i] if b else ALL^row[i]) & (row[j] if c else ALL^row[j])
        result.append(mask)
    return tuple(result)


def forms(approval,eligible,latch):
    small,full = [],[]
    for a,d in zip(approval,eligible):
        entrants = d & ~a
        accepts = a if latch else a & d
        if entrants and accepts:
            small.append((entrants,accepts))
            full.append((entrants,accepts,ALL^a if latch else entrants))
        else:
            small.append(None)
            full.append(None)
    return tuple(small),tuple(full)


def matchings(items):
    if not items:
        yield ()
        return
    for j in range(1,len(items)):
        for tail in matchings(items[1:j]+items[j+1:]):
            yield ((items[0],items[j]),)+tail


def census():
    classes = {}
    for subset in combinations(range(8),6):
        for pairs in matchings(subset):
            orbit = tuple(sorted(int(i in FIXED)+int(j in FIXED) for i,j in pairs))
            for b in product((0,1),repeat=6):
                guard = [(i,b[2*t],j,b[2*t+1]) for t,(i,j) in enumerate(pairs)]
                classes[contexts(guard)] = orbit
    if len(classes)!=26880:
        raise ValueError('duplicate function')
    by_orbit = Counter(classes.values())
    result = Counter()
    for orbit,size in by_orbit.items():
        a = next(row for row,v in classes.items() if v==orbit)
        left,right = [set(),set()],[set(),set()]
        for d in classes:
            u,v = forms(a,d,True),forms(a,d,False)
            for i,scope in enumerate(('paid','full')):
                left[i].add(u[i])
                right[i].add(v[i])
                if u[i]==v[i]:
                    result[scope+'_twins_same'] += size
        for i,scope in enumerate(('paid','full')):
            result[scope+'_latch'] += size*len(left[i])
            result[scope+'_recheck'] += size*len(right[i])
            result[scope+'_common'] += size*len(left[i]&right[i])
            result[scope+'_union'] += size*len(left[i]|right[i])
    return dict(guards=len(classes),orbits={str(k):v for k,v in by_orbit.items()},classes=result)


if __name__=='__main__':
    print(census())
