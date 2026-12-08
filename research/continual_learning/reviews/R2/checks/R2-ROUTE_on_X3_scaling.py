"""R2-ROUTE check on X3 (VFML): does the per-variable latent-cause inference scale with the number of variables J
and the number of versions M per variable? X3's MechLibrary, rule v2, defaults, read-only import.

Part 1 (J): MechLibrary(J) with all |P| <= 2 parent sets (nP = J + J(J-1)/2, as in the prototype), F = 37.
  Data: X3's well-specified T4 world (random linear function of the learner's own features, sd 0.05, matched prior);
  regime 'H0' = no change; regime 'switch' = every variable alternates between 2 versions every 60 steps.
  Measured: wall time per observe() step (CPU 48, 1 thread), stored floats per version, process peak RSS
  (each J in a fresh subprocess). Extrapolated with the code's own formula to J = 50, 100.
Part 2 (M): J = 2, only variable 0 switches among M in {3, 6, 12, 24} versions, segments of 100 steps, 6M segments,
  each segment's version drawn uniformly among the others. Two version families:
    far  : independent random weights (as in X3's check_T4)
    near : W_v = W_base + 0.35 * N(0, sw^2)   (versions closer to each other; still >> noise)
  Measured: modules of var 0, versions sharing a majority mechanism (duplicates), true mechanisms with no own
  version (absorbed / mis-reused), purity, online routing accuracy of the active version (end-to-end).
"""
import json
import os
import resource
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.join(HERE, "..", "..", "..", "proposals", "X3", "proto")


def part1_child(J, regime, steps):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, PROTO)
    from fml import MechLibrary
    sig, sw = 0.05, 0.2
    rng = np.random.default_rng(J)
    lib = MechLibrary(J=J, alpha=sig ** 2 / sw ** 2, a0=20.0, b0=19 * sig ** 2)
    nP, F = len(lib.sets), lib.F
    pidx = rng.integers(nP, size=(J, 2)); W = rng.normal(0, sw, size=(J, 2, F))
    t_obs = []
    for t in range(steps):
        v = (t // 60) % 2 if regime == 'switch' else 0
        s = rng.uniform(-1, 1, J); a = rng.uniform(-1, 1, 2)
        phi = lib.fb(s[None], a[None])[:, 0, :]
        y = np.array([phi[pidx[j, v]] @ W[j, v] for j in range(J)]) + sig * rng.standard_normal(J)
        t0 = time.perf_counter(); lib.observe(s, a, y); t_obs.append(time.perf_counter() - t0)
    per_version = nP * (F * F + F + 2)
    out = dict(J=J, regime=regime, nP=nP, F=F, steps=steps, ms_per_step_after_warmup=1e3 * float(np.mean(t_obs[40:])),
               ms_per_step_max=1e3 * float(np.max(t_obs)), floats_per_version=per_version,
               modules=lib.n_modules(), stored_floats=lib.storage_floats(),
               peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    print(json.dumps(out), flush=True)


def part2(M, family, seed=0):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, PROTO)
    from fml import MechLibrary
    sig, sw, J = 0.05, 0.2, 2
    rng = np.random.default_rng(100 + seed)
    lib = MechLibrary(J=J, alpha=sig ** 2 / sw ** 2, a0=20.0, b0=19 * sig ** 2)
    nP, F = len(lib.sets), lib.F
    if family == 'far':
        pidx = rng.integers(nP, size=M); W = rng.normal(0, sw, size=(M, F))
    else:
        p = rng.integers(nP); pidx = np.full(M, p); base = rng.normal(0, sw, F)
        W = base + 0.35 * rng.normal(0, sw, size=(M, F))
    p1 = rng.integers(nP); W1 = rng.normal(0, sw, F)
    v = 0; act, tru = [], []
    nseg = 6 * M
    t0 = time.time()
    for seg in range(nseg):
        if seg > 0:
            v = int((v + rng.integers(1, M)) % M)
        for t in range(100):
            s = rng.uniform(-1, 1, J); a = rng.uniform(-1, 1, 2)
            phi = lib.fb(s[None], a[None])[:, 0, :]
            y = np.array([phi[pidx[v]] @ W[v], phi[p1] @ W1]) + sig * rng.standard_normal(2)
            lib.observe(s, a, y, truth=np.array([v, 0]))
            act.append(lib.active[0]); tru.append(v)
    lab = {}
    for k, ver in lib.versions[0].items():
        cnt = {}
        for key, c in ver['counts'].items():
            cnt[key[0]] = cnt.get(key[0], 0) + c
        lab[k] = max(cnt, key=cnt.get) if cnt else None
    for a_ in lib.archive:
        if a_['group'] == 0:
            lab.setdefault(a_['id'], lab.get(a_['into']))
    labs = [l for l in lab.values() if l is not None and l in [lab[k] for k in lib.versions[0]]]
    final_labs = [lab[k] for k in lib.versions[0]]
    dup = len(final_labs) - len(set(final_labs))
    missing = M - len(set(final_labs))
    ok = np.array([lab.get(k) == tv for k, tv in zip(act, tru)])
    d = np.array([[np.sqrt(np.mean((W[i] - W[j]) ** 2)) for j in range(M)] for i in range(M)])
    out = dict(M=M, family=family, seed=seed, modules_var0=len(lib.versions[0]), duplicates=dup,
               true_mechs_without_own_version=missing, purity=lib.purity(), online_route_acc=float(ok[100:].mean()),
               switches=sum(1 for e in lib.events if e[1] == 0 and e[2] == 'switch'),
               spawns=sum(1 for e in lib.events if e[1] == 0 and e[2] == 'spawn'),
               merges=sum(1 for e in lib.events if e[1] == 0 and e[2] == 'merge'),
               min_rms_weight_gap=float(d[~np.eye(M, dtype=bool)].min()), wall_s=round(time.time() - t0, 1))
    print(json.dumps(out), flush=True)
    return out


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'child':
        part1_child(int(sys.argv[2]), sys.argv[3], int(sys.argv[4])); sys.exit(0)
    T0 = time.time()
    res = dict(part1=[], part2=[])
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    # Part 1, first pass (J = 6..24 H0 and J = 6..18 switch, 200 steps each) was run as a first invocation and its
    # child lines are saved in R2-ROUTE_on_X3_scaling_part1a.out; the J = 24 'switch' child (~4 s/step) was cut and is
    # re-run here with 100 steps (one switch at step 60) under a child timeout.
    pa = os.path.join(HERE, 'R2-ROUTE_on_X3_scaling_part1a.out')
    if os.path.exists(pa):
        for l in open(pa):
            if l.startswith('{'):
                res['part1'].append(json.loads(l)); print('[part1a]', l.strip(), flush=True)
    done = {(r['J'], r['regime']) for r in res['part1']}
    for J, regime, steps in ((6, 'H0', 200), (6, 'switch', 200), (12, 'H0', 200), (12, 'switch', 200),
                             (18, 'H0', 200), (18, 'switch', 200), (24, 'H0', 200), (24, 'switch', 100)):
        if (J, regime) in done:
            continue
        try:
            p = subprocess.run([sys.executable, __file__, 'child', str(J), regime, str(steps)], capture_output=True,
                               text=True, env=env, timeout=420)
            line = [l for l in p.stdout.splitlines() if l.startswith('{')]
            if line:
                r = json.loads(line[-1]); res['part1'].append(r); print(line[-1], flush=True)
            else:
                print('child failed', J, regime, p.stderr[-500:], flush=True)
        except subprocess.TimeoutExpired:
            res['part1'].append(dict(J=J, regime=regime, steps=steps, timeout_s=420))
            print(json.dumps(dict(J=J, regime=regime, steps=steps, timeout_s=420)), flush=True)
    F = 37
    for J in (50, 100, 200):
        nP = J + J * (J - 1) // 2
        print(f'extrapolated (code formula) J={J}: nP={nP} floats/version={nP * (F * F + F + 2):,} '
              f'({nP * (F * F + F + 2) * 8 / 2**20:.0f} MiB float64); x 3 versions x J vars = '
              f'{3 * J * nP * (F * F + F + 2) * 8 / 2**30:.1f} GiB', flush=True)
    for family in ('far', 'near'):
        for M in (3, 6, 12, 24):
            res['part2'].append(part2(M, family))
    res['wall_s'] = time.time() - T0
    print('wall_s', round(res['wall_s'], 1))
    json.dump(res, open(os.path.join(HERE, 'R2-ROUTE_on_X3_scaling.json'), 'w'), indent=1)
