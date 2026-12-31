"""Post hoc guard sensitivity on six paid purchases only, with the top blocks known."""
from collections import Counter
from itertools import combinations
import sys
import numpy as np

if __package__:
    from . import read_transfer as rd
else:
    import read_transfer as rd
from pyramid.review.tree_bounds import compare


def partitions(block):
    # Canonical choice of the least remaining item breaks block permutations.
    if not block:
        yield ()
        return
    i, *rest = sorted(block)
    for a, b in combinations(rest, 2):
        for tail in partitions([j for j in rest if j != a and j != b]):
            yield (i, a, b)+tail


def support(x, y, s):
    """Exact loss histogram over all possible bottom partitions with fixed nine-blocks."""
    carry = s['kind'] == 'carry'
    v = np.asarray(x, int)
    if carry:
        v = v.cumsum(axis=1)
    counts = Counter({(0,)*y.size: 1})
    for i in (0, 9, 18):
        options = list(partitions(s['order'][i:i+9]))
        rd.check(len(options) == len(set(options)) == 280, 'fine alternatives')
        lowest = v.reshape(-1, 27)[:, options].reshape(y.size, 280, 3, 3).sum(axis=3)//3
        middle = lowest.sum(axis=2)//3
        hist = Counter(map(tuple, middle.T.tolist()))
        updated = Counter()
        for a, p in counts.items():
            for b, q in hist.items():
                updated[tuple(m+n for m,n in zip(a,b))] += p*q
        counts = updated
    loss = Counter()
    for values, mass in counts.items():
        answers = np.asarray(values).reshape(y.shape)//3
        actual = np.diff(answers, axis=1, prepend=0) if carry else answers
        loss[int((actual != y).sum())] += mass
    rd.check(sum(loss.values()) == 280**3, 'exact support')
    return loss


def swapped(x, y, s):
    seen = set()
    errors = Counter()
    first = None
    for i, j in combinations(rd.W, 2):
        if i//9 != j//9 or i//3 == j//3:
            continue
        a = list(s['order'])
        u = a[i]
        w = a[3*(i//3)+(i+1)%3]
        a[i], a[j] = a[j], a[i]
        other = dict(s, order=a)
        seen.add(rd.shape(other))
        rd.check(rd.overlap(s, other) == [7, 3], 'edit')
        # Analytic equivalence witness only. No extra purchase or target labels.
        probe = [[compare(u, w, 1)]]
        rd.check(rd.predicted(s, probe).item() == 3 and rd.predicted(other, probe).item() == 2,
                 'short distinguishing frame')
        loss = int((rd.predicted(other, x) != y).sum())
        errors[loss] += 1
        if loss == 0 and first is None:
            first = dict(swap=[u, a[i]], split=[u, w])
    rd.check(len(seen) == sum(errors.values()) == 81, 'named edits')
    return errors, first


def audit(root):
    locks = {}
    details = []
    totals = {}
    stages = [rd.inputs(root, s, locks) for s in ('receiver-orders', 'receiver-fit')]
    for t, f in zip(*stages):
        if t['k'] not in ('Drop', 'Carry'):
            continue
        p = rd.public_map(t['g'])
        rd.check(t['binding'] == p and t['sha'] == f['sha'] == rd.sig([t['x'], t['y']]), 'lock')
        x = np.asarray(t['x'])[:, :, p].tolist()
        y = np.asarray(t['y'])
        if y[0,0]:
            y = 7-y
        rule, _ = rd.stars(x, y)
        s = f['arms']['32-intact']['spec']
        donor, _ = rd.truth(t['g']-1000, t['k'])
        rd.check(rule['kind'] == s['kind'] and rd.tree(s['order']) == rd.tree(donor['order']), 'bound tree')
        rd.check(np.array_equal(rd.predicted(s, x), y), 'recorded answers')
        cold = f['arms']['none']
        rd.check(cold['wrong'] == 0 and np.array_equal(rd.predicted(cold['spec'], x), y), 'guard cutoff')
        population = support(x, y, s)
        local, first = swapped(x, y, s)
        rd.check(population[0] >= local[0]+1, 'includes exact and near')
        details.append(dict(g=t['g'], donor=t['k'], recipient=s['kind'], support=population,
                            swaps=local, example=first))
        v = totals.setdefault(s['kind'], Counter())
        v['invisible'] += local[0]
        v['swaps'] += sum(local.values())
        v['conditional_support_min'] = min(v.get('conditional_support_min', 280**3), population[0])
        v['conditional_support_max'] = max(v['conditional_support_max'], population[0])
    return dict(inputs=locks, by_recipient=totals, units=details)


if __name__ == '__main__':
    print(rd.raw(audit(sys.argv[1] if len(sys.argv)>1 else 'pyramid')).decode())
