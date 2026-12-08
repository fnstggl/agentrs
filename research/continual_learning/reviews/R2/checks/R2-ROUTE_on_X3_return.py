"""R2-ROUTE check on X3 (VFML): change-and-return (A->B->C->A'->B->A), with the return perturbed or noisier,
and online (end-to-end) routing latency after every switch. Uses X3's own MechLibrary, rule v2, read-only import.

World = X3's own well-specified T4 world (check_T4.py): variable j's version is a random linear function of the
learner's OWN feature map on a random parent set, weights ~ N(0, 0.2^2), noise sd 0.05, NIG prior matched
(alpha = sd^2/sw^2, a0 = 20, b0 = 19 sd^2), i.i.d. inputs. J = 3; only variable 0 switches.
Segments (600 steps each): A, B, C, A*, B, A   where A* is the return of A under one of:
  exact      : A* = A
  delta=x    : A* = A + perturbation with ||dW|| = x ||W_A - W_B|| (a "noisy return" of the mechanism)
  noise=k    : A* = A with observation noise k * 0.05 (the mechanism returns, the sensor is noisier)
Measured (truth labels used only for bookkeeping via `counts`, never for decisions):
  - decisions at the A* boundary (switch to old A / spawn / stay), modules of var 0, purity
  - online routing accuracy of the ACTIVE version of var 0 per segment (majority label of the active version == truth)
  - recovery latency: steps after each switch until the active version is correct for 20 consecutive steps
  - contamination: NMSE of the library's best version for the ORIGINAL A (exact-A identification window, n=60) vs the
    true A mean, evaluated after segment 3 (before A*) and at the end (after A* was observed)
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "proposals", "X3", "proto"))
from fml import MechLibrary  # noqa: E402

J, SIG, SW, SEGLEN = 3, 0.05, 0.2, 600


def run(seed, cond):
    rng = np.random.default_rng(seed)
    lib = MechLibrary(J=J, alpha=SIG ** 2 / SW ** 2, a0=20.0, b0=19 * SIG ** 2, tau_new=10.0, cp_decide=True)
    nP, F = len(lib.sets), lib.F
    pidx = rng.integers(nP, size=(J, 3))
    W = rng.normal(0, SW, size=(J, 3, F))
    WA_star = W[0, 0].copy(); sig_star = SIG
    if cond.startswith('delta='):
        x = float(cond.split('=')[1]); d = rng.normal(size=F); d /= np.linalg.norm(d)
        WA_star = W[0, 0] + x * np.linalg.norm(W[0, 0] - W[0, 1]) * d
    if cond.startswith('noise='):
        sig_star = SIG * float(cond.split('=')[1])
    # label 3 marks A* so that we can see where its data go
    plan = [(0, W[0, 0], SIG, 0), (1, W[0, 1], SIG, 1), (2, W[0, 2], SIG, 2), (0, WA_star, sig_star, 3),
            (1, W[0, 1], SIG, 1), (0, W[0, 0], SIG, 0)]

    def mean(s, a, wrow, pi):
        phi = lib.fb(s[None], a[None])[:, 0, :]
        return phi[pi] @ wrow

    active_trace, truth_trace = [], []
    snap = None
    for seg, (vid, wrow, sd, lab) in enumerate(plan):
        for t in range(SEGLEN):
            s = rng.uniform(-1, 1, J); a = rng.uniform(-1, 1, 2)
            phi = lib.fb(s[None], a[None])[:, 0, :]
            y = np.array([phi[pidx[0, vid]] @ wrow] + [phi[pidx[j, 0]] @ W[j, 0] for j in range(1, J)])
            y = y + np.array([sd] + [SIG] * (J - 1)) * rng.standard_normal(J)
            lib.observe(s, a, y, truth=np.array([lab, 0, 0]))
            active_trace.append(lib.active[0]); truth_trace.append(lab)
        if seg == 2:
            snap = contamination(lib, W, pidx, rng)
    end = contamination(lib, W, pidx, rng)
    # majority label of every version (end of run); merged-away versions inherit their absorber's label
    lab_of = {}
    for k, v in lib.versions[0].items():
        cnt = {}
        for key, c in v['counts'].items():
            cnt[key[0]] = cnt.get(key[0], 0) + c
        lab_of[k] = max(cnt, key=cnt.get) if cnt else None
    for a in lib.archive:
        if a['group'] == 0:
            lab_of.setdefault(a['id'], lab_of.get(a['into']))
    comp = {k: {str(l): c for l, c in sorted(((key[0], c) for key, c in v['counts'].items()))}
            for k, v in lib.versions[0].items()}
    ok = np.array([lab_of.get(k) == (0 if l == 3 and cond == 'exact' else l) for k, l in zip(active_trace, truth_trace)])
    seg_acc = [float(ok[i * SEGLEN:(i + 1) * SEGLEN].mean()) for i in range(len(plan))]
    lat = []
    for i in range(1, len(plan)):
        o = ok[i * SEGLEN:(i + 1) * SEGLEN]
        L = next((t for t in range(len(o) - 20) if o[t:t + 20].all()), None)
        lat.append(L)
    ev = [e for e in lib.events if e[1] == 0]
    return dict(seed=seed, cond=cond, modules_var0=len(lib.versions[0]), purity=lib.purity(),
                version_composition=comp, seg_online_route_acc=seg_acc, recovery_latency=lat,
                events_var0=[(int(e[0]), e[2], str(e[3])) for e in ev],
                nmse_A_before_return=snap, nmse_A_end=end)


def contamination(lib, W, pidx, rng):
    """identify with a clean 60-transition window of the ORIGINAL A, return NMSE of that version vs the true A mean."""
    r = np.random.default_rng(999)
    S = r.uniform(-1, 1, (60, J)); A = r.uniform(-1, 1, (60, 2))
    Phi = lib.fb(S, A)
    mu = np.stack([Phi[pidx[0, 0]] @ W[0, 0]] + [Phi[pidx[j, 0]] @ W[j, 0] for j in range(1, J)], 1)
    Y = mu + SIG * r.standard_normal(mu.shape)
    asg = lib.identify(S, A, Y)
    PS = r.uniform(-1, 1, (300, J)); PA = r.uniform(-1, 1, (300, 2)); PPhi = lib.fb(PS, PA)
    pm = PPhi[pidx[0, 0]] @ W[0, 0]
    pred = lib.predict(PS, PA, asg)[:, 0]
    return float(((pred - pm) ** 2).sum() / ((pm - pm.mean()) ** 2).sum())


if __name__ == '__main__':
    t0 = time.time()
    out = []
    for cond in ('exact', 'delta=0.05', 'delta=0.15', 'delta=0.4', 'noise=2', 'noise=4'):
        for seed in (0, 1):
            r = run(seed, cond)
            out.append(r)
            print(json.dumps({k: r[k] for k in ('seed', 'cond', 'modules_var0', 'seg_online_route_acc',
                                                'recovery_latency', 'nmse_A_before_return', 'nmse_A_end')}),
                  flush=True)
            print('   composition (version: {label: n}; label 3 = A*):', json.dumps(r['version_composition']),
                  flush=True)
            print('   var0 events:', r['events_var0'][:14], flush=True)
    print('wall_s', round(time.time() - t0, 1))
    json.dump(out, open(os.path.join(HERE, 'R2-ROUTE_on_X3_return.json'), 'w'), indent=1)
