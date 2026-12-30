"""Learn which joint interventions to admit from measured accuracy curves."""
from functools import lru_cache
import numpy as np
from .exchange import features, MOVES, SCALE, CUT, joint_table
from .linkage import LEVELS, check, signals


def offers(pivot, x, paid):
    _, r = features(pivot, x, paid)
    order = [int(i) for i in np.argsort(-r, kind='stable') if r[i] >= -5]
    moves = []
    for i in order[:6]:
        a, b, flags = MOVES[i]
        peers = [r[j] for j in range(len(r)) if j != i and
                 (a in MOVES[j][:2] or b in MOVES[j][:2])]
        conflict = float(np.logaddexp.reduce([0., *peers]))
        moves.append(dict(id=i, odds=float(r[i]), conflict=conflict, law=pivot[0], flags=flags))
    return moves, len(order)


@lru_cache(3)
def table(law):
    return np.asarray([joint_table(law, i) for i in range(1, 33)], dtype=np.int64)


def trials(spec, ix, rows):
    """Evaluate all integer shares, including the unedited reference at zero."""
    a, b, flags = MOVES[ix]
    law, p, q = spec
    rows = np.asarray(rows)
    observed = rows[:, 3]
    anchor = signals(spec, rows)
    left, right = list(p), list(q)
    if flags & 1:
        left[a], left[b] = left[b], left[a]
    if flags & 2:
        right[a], right[b] = right[b], right[a]
    alternate = signals((law, left, right), rows)
    values = np.rint(SCALE*np.log1p(24/np.array(LEVELS[law]))).astype(np.int64)
    hit = anchor == observed
    code = observed+4*hit+8*(alternate == observed)
    weight = values[observed]*hit
    orig = weight.sum(axis=1)
    other = orig-weight[:, a]-weight[:, b]
    paired = other+table(law)[:, 16*code[:, a]+code[:, b]]
    return np.vstack((orig, paired)) >= CUT


def example_features(moves):
    return np.asarray([[np.clip(m['odds'], -5, 5), m['conflict'], tuple(LEVELS).index(m['law']),
                        m['flags']] for m in moves], dtype=float).reshape(-1, 4)


def forecast(examples, moves, kind='full'):
    if not moves or not examples:
        return np.zeros((len(moves), 33))
    points, target, shifted = examples
    check(kind in ('full', 'single', 'shifted'))
    x = example_features(moves)
    diff = x[:, None, :]-points[None, :, :]
    logweight = -.5*diff[:, :, 0]**2
    if kind != 'single':
        logweight -= .5*(diff[:, :, 1]/1.5)**2
        logweight -= (diff[:, :, 2] != 0)*np.log(4.)+(diff[:, :, 3] != 0)*np.log(2.)
    kernel = np.exp(logweight)
    y = shifted if kind == 'shifted' else target
    return (kernel@y)/(20+kernel.sum(axis=1, keepdims=True))/480


def choose(moves, utility, greedy=False):
    options = []
    for offer, values in zip(moves, utility, strict=True):
        check(values[0] == 0 and np.isfinite(values).all())
        ix = offer['id']
        a, b, _ = MOVES[ix]
        best = int(values.argmax())
        if best:
            options.append((ix, best, float(values[best]), (1<<a)|(1<<b)))
    options.sort(key=lambda item: -item[2])
    if greedy:
        total = mask = 0
        selection = []
        for ix, mass, value, sites in options:
            if not mask & sites:
                total += value
                mask |= sites
                selection.append((ix, mass))
        return selection, total
    @lru_cache(None)
    def best_suffix(at, mask):
        if at == len(options):
            return 0., []
        ix, mass, v, sites = options[at]
        alt, edits = best_suffix(at+1, mask)
        if not (mask & sites):
            value, rest = best_suffix(at+1, mask | sites)
            if v+value > alt:
                return v+value, [(ix, mass)]+rest
        return alt, edits
    total, items = best_suffix(0, 0)
    return items, total
