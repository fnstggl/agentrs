"""Plan paired program edits before later observations arrive."""
from itertools import combinations
import numpy as np
from .indicator import check, normalize
from .mixture import Forecast, NOISE, SPEC, design, moments, proxy, words

PAIRS = tuple((i, i+8) for i in range(8)) + tuple((2*i, 2*i+1) for i in range(8))
MENU = np.asarray(list(combinations(range(18), 2)))


def imaginary():
    return tuple(w if i < 8 else w[:2]+(4095, w[3])
                 for i, w in enumerate(words(873012, 16, 4)))


def directions(rows, questions):
    """Conditional (reply, proxy) factors for the same unit-variance shocks."""
    prior = Forecast(rows)
    late = moments(questions)
    future = proxy()[0]
    y = prior.mean(late)
    u = prior.mean(future)
    ll = NOISE*np.eye(len(y))
    fl = np.zeros((len(u), len(y)))
    for reply, target in zip(prior.conditional(late), prior.conditional(future), strict=True):
        p, m, z, k, inv = reply
        _, v, w, h, _ = target
        ll += p*(z@z.T - k@inv@k.T + np.outer(m-y, m-y))
        fl += p*(w@z.T - h@inv@k.T + np.outer(v-u, m-y))
    l = np.linalg.cholesky((ll+ll.T)*.5)
    return l, np.linalg.solve(l, fl.T).T


def phases(rows, target, later=None):
    x = design([w for w, _ in rows])
    y = normalize(rows)[0]
    present = (x, y[:, None], target[:, None])
    if later is None:
        return [present]
    check(len(rows) == len(later) == 16)
    questions = imaginary()
    l, b = directions(rows, questions)
    labels = np.zeros((32, 17))
    labels[:, 0] = np.r_[y, later]
    labels[16:, 1:] = l
    return [present, (np.vstack((x, design(questions))), labels, np.column_stack((target, b)))]


def objective(stages, mode):
    if mode == 'current':
        return stages[:1]
    check(len(stages) == 2 and mode in ('mean', 'full'))
    if mode == 'mean':
        x, y, t = stages[1]
        return [stages[0], (x, y[:, :1], t[:, :1])]
    return stages


def sums(y):
    result = np.zeros((1, y.shape[1]))
    result[0, 0] = 8
    return result


def marginal(stage, f, fixed):
    """Change in summed loss from adding one column to a common base."""
    x, y, target = stage
    a = x[:, fixed]
    g = f[:, fixed]
    size = len(fixed)
    kkt = np.block([[a.T@a+np.eye(size), np.ones((size, 1))],
                    [np.ones((1, size)), np.zeros((1, 1))]])
    inv = np.linalg.inv(kkt)
    v = np.vstack((a.T@x, np.ones(x.shape[1])))
    w = inv@np.vstack((a.T@y, sums(y)))
    correction = inv@v
    denom = 1+x.sum(axis=0)-(v*correction).sum(axis=0)
    check(np.min(denom) > 0)
    alpha = (x.T@y-v.T@w)/denom[:, None]
    error = target - g@w[:-1]
    innovation = f - g@correction[:-1]
    size2 = np.einsum('ij,ij->j', innovation, innovation)
    return np.sum((2*(innovation.T@error)-size2[:, None]*alpha)*alpha, axis=1)


def loss(stage, f, pool, candidates):
    """Direct cold solves. Compute the proxy errors in the pooled Gram basis."""
    x, y, t = stage
    a = x[:, pool]
    b = f[:, pool]
    blocks = (candidates[:, :, None], candidates[:, None, :])
    h = (a.T@a)[blocks] + np.eye(candidates.shape[1])
    rhs = np.column_stack((a.T@y, np.ones(len(pool))))[candidates]
    sol = np.linalg.solve(h, rhs)
    u, d = sol[:, :, :-1], sol[:, :, -1:]
    w = u + d*((sums(y)-u.sum(axis=1, keepdims=True))/d.sum(axis=1, keepdims=True))
    quadratic = (b.T@b)[blocks]@w - 2*(b.T@t)[candidates]
    return np.sum(t*t)+np.sum(w*quadratic, axis=(1, 2))


def edit(initial, stages):
    f = proxy()[1]
    state = list(initial)
    check(len(set(state)) == len(state) == 16)
    audit = []
    options = np.column_stack((np.broadcast_to(np.arange(14), (len(MENU), 14)), MENU+14))
    for i, j in PAIRS:
        keep = [v for n, v in enumerate(state) if n not in (i, j)]
        gain = sum(marginal(s, f, keep) for s in stages)
        check(np.isfinite(gain).all())
        gain[state] = -np.inf
        best = np.argsort(-gain, kind='stable')[:16].tolist()
        menu = sorted(best+[state[i], state[j]])
        pair = sorted([menu.index(state[i]), menu.index(state[j])])
        same = int(np.flatnonzero(np.all(MENU == pair, axis=1))[0])
        values = sum(loss(s, f, keep+menu, options) for s in stages)/len(stages)
        check(np.isfinite(values).all())
        take = int(np.argmin(values))
        if values[same]-values[take] <= 1.e-9:
            take = same
        else:
            state[i], state[j] = (menu[q] for q in MENU[take])
        audit.append(dict(short=best, chosen=[state[i], state[j]],
                          before=float(values[same]), after=float(values[take])))
    return tuple(SPEC[q] for q in state), audit
