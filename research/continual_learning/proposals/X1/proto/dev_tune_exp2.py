"""Exp2 development runs on the DEV seed (100) only: AEN-0 lambda / number of random views, AEN-1 discovery
sanity check (log mode), RF lengthscale. Final seeds are never used here. Usage: dev_tune_exp2.py aen|rf"""
import sys, time, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from aen import AEN, TilingFamily
from aen_growth import AEN1
from baselines import RFExact
from streams import stream_hidden_subspace
from common import run_stream, metrics, save_json
which = sys.argv[1] if len(sys.argv) > 1 else 'aen'
S = stream_hidden_subspace(100); tasks = S['tasks']; d = S['d']; k = S['k']
yvar = float(np.var(np.concatenate([t['ytr'] for t in tasks])))
print('yvar', yvar, flush=True)
X0 = tasks[0]['Xtr']
def rand_fams(seed, n, widths=(1.0, 0.5, 0.25)):
    rng = np.random.default_rng(seed); out = []
    for j in range(n):
        P, _ = np.linalg.qr(rng.normal(size=(d, 2)))
        out.append(TilingFamily(f'rand{j}', P, np.zeros(d), (X0 @ P).std(0), widths, 4, seed=seed * 31 + j))
    return out
res = {}
def rec(name, learner, extra=None):
    R, dt = run_stream(learner, tasks, eval_every=10)
    m = metrics(R, yvar); m['sec'] = dt
    if hasattr(learner, 'memory'): m['memory'] = learner.memory()
    if extra: m.update(extra(learner))
    res[name] = m
    print(name, {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in m.items() if v is not None}, flush=True)
sched = [3] + list(range(10, 100, 10))
if which == 'aen':
    U = S['U']
    rec('AEN1_log_1rand_lam1', AEN1(rand_fams(1, 1), d, k, 'log', seed=1, lam=1.0, schedule=sched),
        extra=lambda L: {'events': L.events, 'subspace_cos': (float(np.linalg.svd(U.T @ L.last_V, compute_uv=False).min()) if hasattr(L, 'last_V') else None)})
    for lam in [1.0, 10.0]:
        rec(f'AEN0_1rand_lam{lam}', AEN(rand_fams(1, 1), lam=lam))
else:
    for ls in [2.0, 4.0, 8.0]:
        for lam in [1e-3, 1e-2, 1e-1]:
            rec(f'RFExact_D1478_ls{ls}_lam{lam}', RFExact(d, 1478, ls, lam, seed=1))
save_json(res, __file__.rsplit('/', 1)[0] + f'/results/dev_tune_exp2_{which}.json')
