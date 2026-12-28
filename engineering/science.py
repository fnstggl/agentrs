"""Learn how a surprise at one input changes predictions at another.

Development worlds only. This module has no runtime, task adapter, kernel code,
or access to target labels other than those explicitly passed to update().
"""
import numpy as np


def world(seed, family):
    """Intervene at any of 64 input settings. The host keeps the responses."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(80, int(rng.integers(4, 12))))
    a, b, c = (x @ rng.normal(size=(x.shape[1], 3)) / np.sqrt(x.shape[1])).T
    if family == "saturate":
        y = np.tanh(2*a) + 0.3*b
    elif family == "joint":
        y = a*b + 0.5*c
    elif family == "bend":
        y = a**2 + b + 0.2*c
    elif family == "switch":
        y = np.where(a > 0, b, c)
    elif family == "wave":
        y = np.sin(a*2) + np.cos(b+c)
    elif family == "null":
        y = rng.normal(size=len(a))
    else:
        raise ValueError(family)
    return x, y + 0.05*rng.normal(size=len(y))


PRACTICE = ("saturate", "joint", "bend")
TRANSFER = ("switch", "wave", "null")


def standardize(x):
    return (x - x.mean(0)) / np.maximum(x.std(0), 1e-6)


def init(seed):
    rng = np.random.default_rng(seed)
    # One shared MLP on relationships between a candidate and an observation.
    # Zero output starts at the unchanged ridge predictor.
    return [rng.normal(0, 0.4, (6, 24)), np.zeros(24)]


def design(x, prior, ids, observed):
    """Return base prediction, a design-only uncertainty and relation features."""
    z = x[ids]
    inv = np.linalg.inv(z.T @ z + 2*np.eye(z.shape[1]))
    h = x @ (inv @ z.T)
    std = np.sqrt(np.maximum(0, ((x @ inv) * x).sum(1)))
    delta = observed - prior[ids]
    scale = max(float(delta.std()), 1e-4)
    residual = (delta - delta.mean()) / scale
    base = prior + delta.mean() + scale*(h @ residual)
    dot = x @ z.T / x.shape[1]
    xx = (x*x).mean(1)[:, None]
    zz = (z*z).mean(1)[None, :]
    features = np.stack(np.broadcast_arrays(dot, xx, zz, h, residual[None, :], 1.), axis=2)
    return base, std, scale, features


def update(params, x, prior, ids, observed):
    """No task identity, coordinate names, graph IDs or labels outside ids."""
    if not len(ids):
        return prior.copy(), np.zeros(len(prior))
    base, std, scale, f = design(x, prior, ids, observed)
    if params is None:
        return base, std
    w, v = params
    # Chunking bounds memory for large candidate sets.
    for start in range(0, len(x), 128):
        s = slice(start, start+128)
        base[s] += scale * (np.tanh(f[s] @ w).mean(axis=1) @ v)
    return base, std


def objective(params, x, y, ids, query):
    """Supervised only on other settings of a practice problem."""
    w, v = params
    base, _, scale, f = design(x, np.zeros(len(x)), ids, y[ids])
    f = f[query]
    activation = np.tanh(f @ w)
    pooled = activation.mean(axis=1)
    err = (base[query] + scale*(pooled @ v) - y[query]) / max(scale, 0.25)
    deriv = err * (scale / max(scale, 0.25)) / len(query)
    grad = (deriv[:, None, None] * v) * (1 - activation**2) / len(ids)
    return float(err @ err / (2*len(err))), [np.einsum("qni,qnj->ij", f, grad), pooled.T @ deriv]


def train(seed, count):
    """One pass. No target-domain fitting or early stopping. Keep fixed-size weights."""
    params = init(seed)
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    rng = np.random.default_rng(seed)
    labels = 0
    for i in range(count):
        x, y = world(seed*100000 + i, PRACTICE[i % len(PRACTICE)])
        n = int(rng.integers(8, 32))
        perm = rng.permutation(len(x))
        _, grads = objective(params, standardize(x), y, perm[:n], perm[n:n+24])
        labels += n + 24
        for j, g in enumerate(grads):
            m[j] = 0.9*m[j] + 0.1*g
            v[j] = 0.999*v[j] + 0.001*g*g
            params[j] -= 0.01 * (m[j]/(1-0.9**(i+1))) / (np.sqrt(v[j]/(1-0.999**(i+1))) + 1e-8)
    return params, labels


def choose(params, x, prior, ids, observed, arm):
    """Feedback is already masked by the host. Fixed exploration rule in log units."""
    mu, std = update(None if arm == "ridge" else params, x, prior, ids, observed)
    if arm == "geometry":
        mu = prior.copy()
    criterion = mu - 0.28*std
    criterion[ids] = np.inf
    i = int(criterion.argmin())
    if not np.isfinite(criterion[i]):
        raise ValueError("no valid action")
    return i, mu, criterion


def panel(params, tasks=12):
    """Held families share settings across checkpoint comparisons.
    Regret uses host-only responses. Smaller is better.
    """
    out = {}
    for k, family in enumerate(TRANSFER + PRACTICE):
        rows = []
        for j in range(tasks):
            x, y = world(900000000+k*10000+j, family)
            x = standardize(x)
            prior = np.zeros(64)
            ids = list(range(8))
            row = {}
            for step in range(8, 33):
                i, _, _ = choose(params, x[:64], prior, ids, y[ids], "new")
                if step in (8, 16, 32):
                    mu, _ = update(params, x, np.zeros(len(x)), ids, y[ids])
                    row[str(step)] = dict(regret=float((y[ids].min()-y[:64].min())/y[:64].std()),
                                          mse=float(((mu[64:]-y[64:])**2).mean()))
                ids.append(i)
            row["bought"] = ids[:32]
            rows.append(row)
        out[family] = rows
    return out
