"""Hyper-parameter selection for Exp1 on the DEV seed (100) only; final seeds are never used here.
Usage: dev_tune_exp1.py aen|base.  (A first, interrupted pass over RF lengthscales {0.05,0.1,0.2} x lam {1e-3,1e-2}
and TileSGD eta {0.1,0.3,1.0} is recorded in results/dev_tune_exp1_pass1.log; the tile AEN-0 dev numbers are in
results/dev_tune_exp1_tile_aen.log.)"""
import sys, time, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from aen import AEN, TilingFamily
from baselines import MLPLearner, RFExact, RFSGD, TileSGD, train_joint_mlp
from streams import stream_lowdim
from common import run_stream, metrics, save_json, eval_all
which = sys.argv[1]
S = stream_lowdim(100); tasks = S['tasks']; d = S['d']
yvar = float(np.var(np.concatenate([t['ytr'] for t in tasks])))
res = {}


def rec(name, learner):
    R, dt = run_stream(learner, tasks, eval_every=10)
    m = metrics(R, yvar); m['sec'] = dt
    if hasattr(learner, 'memory'):
        m['memory'] = learner.memory()
    res[name] = m
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if v is not None}, flush=True)


if which == 'aen':
    for widths in ([0.5, 0.25, 0.125], [0.5, 0.25, 0.125, 0.0625]):
        for lam in (0.1, 1.0):
            fam = TilingFamily('base', np.eye(d), np.zeros(d), np.ones(d), widths, 1, seed=1, kind='hat')
            rec(f'AENhat_w{len(widths)}_L1_lam{lam}', AEN([fam], lam=lam))
else:
    for ls in (0.3, 0.4):
        rec(f'RFExact_D1478_ls{ls}_lam0.001', RFExact(d, 1478, ls, 1e-3, seed=1))
    rec('RFExact_D675_ls0.2_lam0.001', RFExact(d, 675, 0.2, 1e-3, seed=1))
    fam = TilingFamily('base', np.eye(d), np.zeros(d), np.ones(d), [0.5, 0.25, 0.125, 0.0625], 4, seed=1)
    rec('TileSGD_eta3.0', TileSGD([fam], seed=1, eta=3.0))
    rec('MLPseq_lr0.001', MLPLearner(d, seed=1, lr=1e-3))
    for lr in (1e-2, 3e-3):
        rec(f'RFSGD_ls0.2_lr{lr}', RFSGD(d, 1478, 0.2, seed=1, lr=lr))
    rec('MLPreplayAll_lr0.001', MLPLearner(d, seed=1, lr=1e-3, replay_size=20000))
    X = np.concatenate([t['Xtr'] for t in tasks]); y = np.concatenate([t['ytr'] for t in tasks])
    t0 = time.time(); pr = train_joint_mlp(d, X, y, seed=1, steps=20000)
    e = eval_all(pr, tasks)
    res['MLPjoint_20000'] = {'final_mse_mean': float(np.mean(e)), 'final_nmse_mean': float(np.mean(e) / yvar),
                             'sec': time.time() - t0}
    print('MLPjoint_20000', res['MLPjoint_20000'], flush=True)
save_json(res, __file__.rsplit('/', 1)[0] + f'/results/dev_tune_exp1_{which}.json')
