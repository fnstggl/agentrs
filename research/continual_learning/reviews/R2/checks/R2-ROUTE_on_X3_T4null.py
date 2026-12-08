"""R2-ROUTE check on X3 (VFML): T4 (time-uniform false-spawn control, E[#false spawns per variable] <= N e^{-tau_new})
under its null hypothesis "NO mechanism change ever happens", when its assumption A5 (Bayesian well-specification
of the active version's predictive) is violated in common, mild ways. X3's MechLibrary, rule v2, defaults
(tau_new = 10), read-only import. Every spawn after the first version of a variable is a false spawn here.

  M-tanh   : X3's own MechWorld (tanh mechanisms outside the feature class), ONE fixed context, OU exploration,
             resets every 40 steps, X3's tuned prior (a0 = 20, b0 = 0.05), world noise sd 0.03 (as in E1)
  M-tanh-noise=0.01 / 0.1 : same world with a different noise sd, same tuned prior (prior tuned on dev seed 100
             of the sd = 0.03 world)
  W-gauss  : X3's well-specified T4 world (J = 3), matched prior -- control, T4 should hold
  W-t3     : same mean functions, Student-t (nu = 3) noise rescaled to sd 0.05
  W-hetero : same mean functions, Gaussian noise with sd 0.05 * (0.3 + 1.4 |s_0|)  (mean sd ~ 0.05)
  W-priorscale : Gaussian noise, matched noise prior, but true weights ~ N(0, 0.6^2) while the prior assumes 0.2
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
from mechworld import MechWorld, OUExplorer, make_stream  # noqa: E402


def mech_world(seed, N, noise):
    world = MechWorld(seed, noise=noise)
    ctx = make_stream(seed, 1)[0]
    lib = MechLibrary(name='FML')
    rng = np.random.default_rng(30_000 + seed); pol = OUExplorer(np.random.default_rng(40_000 + seed))
    s = rng.uniform(-1, 1, 6)
    for t in range(N):
        if t % 40 == 0:
            s = rng.uniform(-1, 1, 6)
        a = pol(); s2 = world.step(s[None], a[None], ctx, rng)[0]
        lib.observe(s, a, s2); s = s2
    return lib


def t4_world(seed, N, kind, J=3, sig=0.05, sw=0.2):
    rng = np.random.default_rng(seed)
    lib = MechLibrary(J=J, alpha=sig ** 2 / sw ** 2, a0=20.0, b0=19 * sig ** 2, tau_new=10.0)
    nP = len(lib.sets)
    pidx = rng.integers(nP, size=J)
    W = rng.normal(0, 0.6 if kind == 'W-priorscale' else sw, size=(J, lib.F))
    for t in range(N):
        s = rng.uniform(-1, 1, J); a = rng.uniform(-1, 1, 2)
        phi = lib.fb(s[None], a[None])[:, 0, :]
        mu = np.array([phi[pidx[j]] @ W[j] for j in range(J)])
        if kind == 't3':
            e = rng.standard_t(3, J) * sig / np.sqrt(3.0)
        elif kind == 'hetero':
            e = sig * (0.3 + 1.4 * abs(s[0])) * rng.standard_normal(J)
        else:
            e = sig * rng.standard_normal(J)
        lib.observe(s, a, mu + e)
    return lib


def summary(name, lib, N, seed, t0):
    mods = lib.modules_per_group()
    spawns = sum(1 for e in lib.events if e[2] == 'spawn') - len(mods)
    merges = sum(1 for e in lib.events if e[2] == 'merge')
    r = dict(cond=name, seed=seed, N=N, modules_per_var=mods, false_spawns_total=spawns, merges=merges,
             switches=sum(1 for e in lib.events if e[2] == 'switch'),
             T4_bound_total=len(mods) * N * float(np.exp(-10.0)), wall_s=round(time.time() - t0, 1))
    print(json.dumps(r), flush=True)
    return r


if __name__ == '__main__':
    out = []
    T0 = time.time()
    for seed in (0, 1, 2, 3, 4, 5):
        t0 = time.time(); out.append(summary('M-tanh(noise=0.03)', mech_world(seed, 3000, 0.03), 3000, seed, t0))
    t0 = time.time(); out.append(summary('M-tanh(noise=0.03) long', mech_world(0, 10000, 0.03), 10000, 0, t0))
    for nz in (0.01, 0.1):
        t0 = time.time(); out.append(summary(f'M-tanh(noise={nz})', mech_world(0, 3000, nz), 3000, 0, t0))
    for kind in ('W-gauss', 't3', 'hetero', 'W-priorscale'):
        for seed in ((0, 1, 2, 3, 4, 5, 6, 7) if kind in ('W-gauss', 't3') else (0, 1)):
            t0 = time.time(); out.append(summary(kind, t4_world(seed, 5000, kind), 5000, seed, t0))
    agg = {}
    for r in out:
        a = agg.setdefault(r['cond'], dict(runs=0, false_spawns=0, switches=0, bound=0.0))
        a['runs'] += 1; a['false_spawns'] += r['false_spawns_total']; a['switches'] += r['switches']
        a['bound'] += r['T4_bound_total']
    for k, a in agg.items():
        print(f"AGG {k:26s} runs={a['runs']} false_spawns={a['false_spawns']} (T4 bound on the expectation, summed: "
              f"{a['bound']:.2f}) switches={a['switches']}")
    out.append(dict(aggregate=agg))
    print('wall_s', round(time.time() - T0, 1))
    json.dump(out, open(os.path.join(HERE, 'R2-ROUTE_on_X3_T4null.json'), 'w'), indent=1)
