"""Prior moment mode selection and regularized spatial reconstruction of integrated counts."""
import base64
import numpy as np

SITES = 192
HEIGHT = 12
WIDTH = 16
BLANK = SITES
SCALE = 240
STATES = np.arange(HEIGHT)
MISS = (np.abs(STATES[:, None]-STATES) > 1).astype(np.float64)
TRANS = np.zeros((HEIGHT, HEIGHT))
for _dx in (-1, 0, 1):
    TRANS[STATES, np.clip(STATES+_dx, 0, HEIGHT-1)] += 1/3


def require(ok):
    if not ok:
        raise ValueError('invalid soft-field observations or parameters')


def atoms(rows):
    """Represent each count as a constant and signed monomials of one or two misses."""
    require(type(rows) in (list, tuple) and 1 <= len(rows) <= 32)
    links = {(s, s): s for s in range(SITES)}
    intercept = np.zeros((2, len(rows)))
    terms = []
    bounds = [True, True]
    for j, row in enumerate(rows):
        require(type(row) in (list, tuple) and len(row) == 2)
        word, y = row
        require(type(word) in (list, tuple) and len(word) == 32 and
                all(type(v) is int and 0 <= v <= BLANK for v in word))
        require(type(y) is int and 0 <= y <= 32)
        entries = []
        last = BLANK
        length = runs = 0
        for s in word:
            if s != BLANK:
                intercept[0, j] += 1
                entries.append((0, s, -1))
                runs += (length % 2 == 0)
                length += 1
                if last == BLANK:
                    intercept[1, j] += 1
                    entries.append((1, s, -1))
                elif s != last:
                    idx = links.setdefault((min(s, last), max(s, last)), len(links))
                    entries.extend(((1, last, 1), (1, idx, -1)))
            else:
                length = 0
            last = s
        bounds[0] &= y <= intercept[0, j]
        bounds[1] &= y <= runs
        terms.append(entries)
    mat = np.zeros((2, len(rows), len(links)))
    for r, entries in enumerate(terms):
        for mode, slot, sign in entries:
            mat[mode, r, slot] += sign
    return np.array(list(links)), intercept, mat, np.array([y for _, y in rows]), bounds


def bridge(links):
    """Survival messages for one walk under each observation atom."""
    n = len(links)
    allow = np.ones((WIDTH, n, HEIGHT))
    for end in links.T:
        allow[end//HEIGHT, np.arange(n)] *= MISS[end%HEIGHT]
    left = np.full_like(allow, 1/HEIGHT)
    right = np.ones_like(allow)
    for i in range(1, WIDTH):
        left[i] = (left[i-1]*allow[i-1])@TRANS
        right[-i-1] = (right[-i]*allow[-i])@TRANS.T
    return allow, left*allow, right


def moments(links, messages, work):
    """Exact one- and two-atom moments, integrating the full public prior."""
    allow, forward, suffix = messages
    k = len(links)
    single = forward[-1].sum(axis=1)**2
    both = np.empty((k, k))
    low, high = links.T
    cells = 0
    for left in range(WIDTH):
        # Extra cut from first observation site, then propagate under every base atom.
        partial = forward[left, :, None, :]*MISS[None, :, :]
        targets = low//HEIGHT == left
        end = int(high[targets].max()//HEIGHT)
        for right in range(left, end+1):
            if right > left:
                partial = (partial.reshape(-1, HEIGHT)@TRANS).reshape(k, HEIGHT, HEIGHT)
                partial *= allow[right, :, None, :]
                cells += k*HEIGHT**3
            idx = np.flatnonzero(targets & (high//HEIGHT == right))
            if len(idx):
                chosen = partial[:, low[idx]%HEIGHT, :]
                survival = suffix[right, :, None, :]*MISS[high[idx]%HEIGHT][None, :, :]
                both[:, idx] = np.einsum('abc,abc->ab', chosen, survival)**2
    work.update(terms=k, transition_products=cells, joint_entries=k*k)
    require(np.max(abs(both-both.T)) < 1e-11 and np.max(abs(both.diagonal()-single)) < 1e-11)
    return single, (both+both.T)*.5 - np.outer(single, single)



def select(rows, links, target, intercept, weights, bounds, work):
    """Compare two Gaussian count approximations using exact first and second moments."""
    p, cov = moments(links, bridge(links), work)
    scores = []
    progress = []
    for offset, w in zip(intercept, weights):
        error = target-offset-w@p
        gram = w@cov@w.T
        regular = gram+np.eye(len(rows))*.10
        scores.append(-.5*float(np.linalg.slogdet(regular)[1]+error@np.linalg.solve(regular, error)))
        progress.append(float(error@error))
    # Prefer the narrower recovery-count distribution if the openings are identical.
    mode = int(bool(bounds[1]) and scores[1] >= scores[0]-1.e-11)
    work.update(scores=scores, prior_sse=progress, mode=mode, possible=[bool(b) for b in bounds],
                message_products=2*(WIDTH-1)*len(links)*HEIGHT**2,
                measurement_products=2*len(rows)*len(links)*(len(links)+len(rows)+1),
                transition_queries=2*len(links)**2*HEIGHT)
    return mode


# Collapse the independent pair of centers to its unordered state in each column.
LEFT, RIGHT = np.triu_indices(HEIGHT)
INITIAL = (1+(LEFT != RIGHT))/HEIGHT**2
EMIT = MISS[LEFT]*MISS[RIGHT]
KERNEL = (TRANS[LEFT][:, LEFT]*TRANS[RIGHT][:, RIGHT]
          + TRANS[LEFT][:, RIGHT]*TRANS[RIGHT][:, LEFT]*(LEFT != RIGHT))
K = len(INITIAL)


def integrate(h):
    """Moments under an exponential tilt by the 192 local miss indicators."""
    score = h.reshape(WIDTH, HEIGHT)@EMIT.T
    top = score.max(axis=1)
    potentials = np.exp(score-top[:, None])
    logz = float(top.sum())
    right = np.ones_like(potentials)
    for t in range(WIDTH-1, 0, -1):
        right[t-1] = KERNEL@(right[t]*potentials[t])
        z = right[t-1].sum()
        right[t-1] /= z
        logz += float(np.log(z))
    future = np.maximum(1.e-220, right*potentials)
    conditional = KERNEL[None, :, :]*future[1:, None, :]
    conditional /= conditional.sum(axis=2, keepdims=True)
    prob = INITIAL*future[0]
    logz += float(np.log(prob.sum()))
    prob /= prob.sum()
    # Each active row holds E[miss(site) * 1{state at current column = k}].
    past = np.empty((SITES, K))
    mean = np.empty(SITES)
    second = np.empty((SITES, SITES))
    for x in range(WIDTH):
        a, b = x*HEIGHT, (x+1)*HEIGHT
        if x:
            prob = prob@conditional[x-1]
            past[:a] = past[:a]@conditional[x-1]
        past[a:b] = EMIT.T*prob
        mean[a:b] = prob@EMIT
        second[:b, a:b] = past[:b]@EMIT
        second[a:b, :a] = second[:a, a:b].T
    return mean, second, max(0., float(h@mean-logz))


def derivative(weights, pairs, mean, second, cov):
    """Project a product onto its two centered binary factors in the current law."""
    g = weights[:, :SITES].copy()
    if len(pairs):
        i, j = pairs.T
        var = cov.diagonal()
        det = np.maximum(var[i]*var[j]-cov[i, j]**2, 1.e-15)
        x = second[i, j]*(1-mean[i])
        y = second[i, j]*(1-mean[j])
        u = weights[:, SITES:]*((x*var[j]-y*cov[i, j])/det)
        v = weights[:, SITES:]*((y*var[i]-x*cov[i, j])/det)
        for r in range(len(g)):
            g[r] += np.bincount(i, weights=u[r], minlength=SITES)
            g[r] += np.bincount(j, weights=v[r], minlength=SITES)
    return g


def reconstruct(links, target, offset, weights, mode, work):
    """Trust-limited field updates using all cuts of the paid transcript."""
    limit, ridge, shrink, jump = (40, .05, .70, 1.25) if mode else (28, .004, .50, 2.)
    h = np.zeros(SITES)
    eye = np.eye(len(target))
    edges = links[SITES:] if mode else []
    i, j = links.T
    best = None
    solves = 0
    for it in range(limit+1):
        m, joint, kl = integrate(h)
        error = target-offset-weights@joint[i, j]
        loss = float(error@error)
        merit = loss/2+ridge*shrink*kl
        if best is None or merit < best[0]:
            best = merit, it, loss, kl, m, joint
        if it == limit or loss < 1.e-12:
            break
        cov = joint-np.outer(m, m)
        g = derivative(weights, edges, m, joint, cov)
        partial = g@cov
        solves += 1
        dual = np.linalg.solve(partial@g.T+ridge*eye, error+shrink*(partial@h))
        step = g.T@dual-shrink*h
        scale = min(.80, jump/max(1.e-8, abs(step).max()))
        if abs(step).max() < 1.e-7:
            break
        # The clamp is well beyond one update and keeps bridge weights representable.
        h = np.clip(h+scale*step, -22., 22.)
    work.update(limit=limit, iterations=it, integrations=it+1, selected=best[1],
                continuous_sse=best[2], kl=best[3], states=K,
                pair_linearizations=len(edges)*solves,
                count_evaluations=(it+1)*weights.size,
                spatial_products=(it+1)*(2*WIDTH*HEIGHT*K+2*(WIDTH-1)*K*K+
                    sum(HEIGHT*x*K*K+HEIGHT**2*(x+1)*K for x in range(WIDTH))),
                update_products=solves*len(target)*SITES*(SITES+len(target)+2),
                linear_systems=solves+2)
    return best[-2:]


def pack(field):
    require(field.shape in ((193,), (193, 193)) and np.all(np.isfinite(field)))
    raw = np.rint(np.clip(field, 0., 1.)*SCALE).astype(np.uint8)
    return dict(scale=SCALE, field=base64.b64encode(raw.tobytes()).decode('ascii'))


def unpack(spec):
    require(type(spec) is dict and set(spec) == {'scale', 'field'} and
            type(spec['field']) is str and type(spec['scale']) is int and spec['scale'] == SCALE)
    data = np.frombuffer(base64.b64decode(spec['field'], validate=True), np.uint8)
    require(len(data) in (193, 193*193) and data.max() <= SCALE and not data[192::193].any())
    return data if len(data) == 193 else data.reshape(193, 193)


def solve(rows):
    links, offset, w, y, valid = atoms(rows)
    work = dict(rows=len(rows), tokens=len(rows)*32)
    mode = select(rows, links, y, offset, w, valid, work)
    mean, joint = reconstruct(links, y, offset[mode], w[mode], mode, work)
    field = np.zeros((193, 193) if mode else 193)
    if mode:
        field[:-1, :-1] = mean[:, None]-joint
        field[-1, :-1] = 1-mean
        np.fill_diagonal(field, 0.)
    else:
        field[:-1] = 1-mean
    spec = pack(field)
    error = np.abs(batch(spec, [word for word, _ in rows])-y)
    work.update(quantized_entries=field.size, paid_misses=int(np.count_nonzero(error)),
                paid_absolute=int(error.sum()))
    return spec, work


def batch(spec, words):
    """Integer terminal predictions for a batch of equal-length words, without polarity."""
    table = unpack(spec)
    q = np.asarray(words)
    require(q.ndim == 2 and 1 <= q.shape[1] <= 64 and q.shape[0] and
            q.dtype.kind in 'iu' and q.min() >= 0 and q.max() <= BLANK)
    if table.ndim == 1:
        delta = table[q]
    else:
        previous = np.empty_like(q)
        previous[:, 0] = BLANK
        previous[:, 1:] = q[:, :-1]
        delta = table[previous, q]
    return (delta.sum(1, dtype=np.int64)+SCALE//2)//SCALE


def predict(spec, word):
    return int(batch(spec, [word])[0])


def build(spec):
    from bookflow.compile import Emitter
    table = unpack(spec)
    e = Emitter()
    token = e.node('input')
    if table.ndim == 1:
        delta = e.gather(token, table.tolist())
    else:
        old = e.cell(BLANK)
        prior = e.read(old)
        e.write(old, token)
        bank = e.gather(prior, [p//65 for p in range(193)])
        pos = e.add(e.gather(prior, [(p%65)*193 for p in range(193)]), token)
        blocks = np.pad(table, ((0, 2), (0, 0))).reshape(3, -1)
        delta = e.gather(pos, blocks[0].tolist())
        for k in (1, 2):
            delta = e.choose(e.eq(bank, e.literal(k)), e.gather(pos, blocks[k].tolist()), delta)
    slot = e.cell()
    total = e.add(e.read(slot), delta)
    e.write(slot, total)
    tick = [(s+SCALE//2)//SCALE for s in range(64*SCALE+1)]
    return e.finish(e.gather(total, tick))
