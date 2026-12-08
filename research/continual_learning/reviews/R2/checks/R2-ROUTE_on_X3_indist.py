"""R2-ROUTE check on X3 (VFML): regimes that are observationally identical on the identification window.

Claim examined: PROPOSAL.md §0/§3 T3 "identification error falls exponentially in the evidence an identification
window carries" and the end-to-end retention bound T2 (error <= error_t1 + P(id wrong) * L_max).

Construction (uses X3's own MechLibrary, default hyper-parameters, read-only import):
  J=2 state variables, 2 actions, i.i.d. inputs (as in X3's check_T4.py).
  var 0, version A:  s0' = 0.8 tanh(1.2 s0) + 0.4 a0 + eps
  var 0, version B:  s0' = A + 0.9 * max(0, s0 - 0.1)^2 / 0.81 + eps     (identical to A for s0 <= 0.1)
  var 1 (one version): s1' = 0.7 tanh(s1 + 0.5 s0) + 0.3 a1 + eps;  eps ~ N(0, 0.03^2)
Training stream: A,B,A,B,... 8 segments x 250 steps, inputs uniform on [-1,1]^4 (both versions fully observed).
Evaluation (no context id is given to the learner; the window is context-pure, as in X3's protocol):
  W-full     : identification window of n=30 transitions with s0 ~ U[-1,1]   (X3 protocol: same law as the probes)
  W-agree    : window of n=30 transitions with s0 ~ U[-1,0]                  (versions coincide on its support)
  W-agree-200: same, n=200 (more data on the agreement region)
Probes: 150 transitions with s0 ~ U[-1,1]; NMSE against the true conditional mean of var 0; also on s0>0.3 only.
Also reported: MMSE alternative = version-posterior-weighted mixture (uniform prior) instead of MAP.
Impossibility: on W-agree the window law is identical under A and B (TV = 0), so ANY learner's identification
accuracy, averaged over a uniform prior on {A,B}, is exactly 1/2 (Le Cam). T3's bound is vacuous (evidence eta ~ 0).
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

SIG = 0.03


def mean_next(S, Aa, v):
    S = np.atleast_2d(S); Aa = np.atleast_2d(Aa)
    m0 = 0.8 * np.tanh(1.2 * S[:, 0]) + 0.4 * Aa[:, 0]
    if v == 1:
        m0 = m0 + 0.9 * np.maximum(0.0, S[:, 0] - 0.1) ** 2 / 0.81
    m1 = 0.7 * np.tanh(S[:, 1] + 0.5 * S[:, 0]) + 0.3 * Aa[:, 1]
    return np.stack([m0, m1], 1)


def draw(rng, n, v, s0_range=(-1, 1)):
    S = rng.uniform(-1, 1, (n, 2)); S[:, 0] = rng.uniform(*s0_range, n)
    Aa = rng.uniform(-1, 1, (n, 2))
    mu = mean_next(S, Aa, v)
    return S, Aa, mu + SIG * rng.standard_normal(mu.shape), mu


def version_map(lib):
    """library version id -> majority TRUE version (evaluation-only bookkeeping from `counts`)."""
    out = {}
    for k, v in lib.versions[0].items():
        cnt = {}
        for key, c in v['counts'].items():
            cnt[key[0]] = cnt.get(key[0], 0) + c
        out[k] = max(cnt, key=cnt.get) if cnt else None
    return out


def evidences(lib, S, Aa, S2):
    Phi = lib.fb(S, Aa)
    items = [(None, Phi[:, i, :], S2[i, [0]], None) for i in range(len(S))]
    Gw, Hw, yyw, nw = lib._items_stats(items, 1)
    ks = list(lib.versions[0].keys())
    return lib._window_evidence(0, ks, Gw, Hw, yyw, nw)


def run(seed, trials=150):
    rng = np.random.default_rng(seed)
    lib = MechLibrary(J=2, A=2, name='FML')
    truth_seq = []
    for seg in range(8):
        v = seg % 2
        S, Aa, S2, _ = draw(rng, 250, v)
        for t in range(250):
            lib.observe(S[t], Aa[t], S2[t], truth=np.array([v, 0]))
        truth_seq.append(v)
    vm = version_map(lib)
    res = dict(seed=seed, modules_per_var=lib.modules_per_group(), version_map={str(k): v for k, v in vm.items()},
               purity=lib.purity(), conditions={})
    inv = {}
    for k, tv in vm.items():
        inv.setdefault(tv, []).append(k)
    for cond, rng0, n in (('W-full', (-1, 1), 30), ('W-agree', (-1, 0), 30), ('W-agree-200', (-1, 0), 200)):
        rows = []
        for v in (0, 1):
            for tr in range(trials):
                r = np.random.default_rng(10_000 * seed + 1000 * v + tr + (0 if cond == 'W-full' else 500_000 + n))
                IS, IA, IS2, Imu = draw(r, n, v, rng0)
                PS, PA, _, Pmu = draw(r, 150, v)
                E = evidences(lib, IS, IA, IS2)
                kmap = max(E, key=E.get)
                # accumulated Bhattacharyya evidence of the window between the TRUE A and B (Gaussian, equal sigma)
                dmu = mean_next(IS, IA, 0)[:, 0] - mean_next(IS, IA, 1)[:, 0]
                eta = float((dmu ** 2).sum() / (8 * SIG ** 2))
                pred_map = lib.predict(PS, PA, [kmap, lib.active[1]])[:, 0]
                # MMSE alternative: posterior over versions (uniform prior over library versions)
                ks = list(E.keys()); e = np.array([E[k] for k in ks]); w = np.exp(e - e.max()); w /= w.sum()
                pred_mix = sum(wi * lib.predict(PS, PA, [k, lib.active[1]])[:, 0] for wi, k in zip(w, ks))
                den = ((Pmu[:, 0] - Pmu[:, 0].mean()) ** 2).sum()
                far = PS[:, 0] > 0.3
                rows.append(dict(v=v, ok=int(vm.get(kmap) == v), eta=eta, post_true=float(sum(
                    wi for wi, k in zip(w, ks) if vm.get(k) == v)),
                    nmse_map=float(((pred_map - Pmu[:, 0]) ** 2).sum() / den),
                    nmse_mix=float(((pred_mix - Pmu[:, 0]) ** 2).sum() / den),
                    mse_far_map=float(((pred_map - Pmu[:, 0])[far] ** 2).mean()),
                    mse_far_mix=float(((pred_mix - Pmu[:, 0])[far] ** 2).mean())))
        agg = {}
        for v in (0, 1):
            rr = [x for x in rows if x['v'] == v]
            agg[f'v{v}'] = {k: float(np.mean([x[k] for x in rr])) for k in
                            ('ok', 'eta', 'post_true', 'nmse_map', 'nmse_mix', 'mse_far_map', 'mse_far_mix')}
        agg['id_acc_mean'] = float(np.mean([x['ok'] for x in rows]))
        agg['nmse_map_median'] = float(np.median([x['nmse_map'] for x in rows]))
        agg['nmse_map_p90'] = float(np.quantile([x['nmse_map'] for x in rows], 0.9))
        agg['nmse_mix_median'] = float(np.median([x['nmse_mix'] for x in rows]))
        agg['T3_bound_exp_minus_eta_mean'] = float(np.mean([np.exp(-x['eta']) for x in rows]))
        res['conditions'][cond] = agg
    return res


if __name__ == '__main__':
    t0 = time.time()
    out = [run(s) for s in (0, 1, 2)]
    for r in out:
        print(json.dumps({'seed': r['seed'], 'modules': r['modules_per_var'], 'map': r['version_map'],
                          'purity': round(r['purity'], 4)}))
        for c, a in r['conditions'].items():
            print(f"  {c:12s} id_acc={a['id_acc_mean']:.3f} (A {a['v0']['ok']:.2f} / B {a['v1']['ok']:.2f})  "
                  f"eta_mean={a['v0']['eta']:.1f}/{a['v1']['eta']:.1f}  NMSE_MAP med={a['nmse_map_median']:.4f} "
                  f"p90={a['nmse_map_p90']:.4f}  NMSE_mix med={a['nmse_mix_median']:.4f}  "
                  f"MSE(s0>0.3) MAP A/B={a['v0']['mse_far_map']:.4f}/{a['v1']['mse_far_map']:.4f} "
                  f"mix A/B={a['v0']['mse_far_mix']:.4f}/{a['v1']['mse_far_mix']:.4f}  "
                  f"post(true) A/B={a['v0']['post_true']:.2f}/{a['v1']['post_true']:.2f}")
    print('wall_s', round(time.time() - t0, 1))
    json.dump(out, open(os.path.join(HERE, 'R2-ROUTE_on_X3_indist.json'), 'w'), indent=1)
