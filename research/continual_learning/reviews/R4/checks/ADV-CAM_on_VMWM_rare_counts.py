"""ADV-CAM Round 4 check: VMWM's change core on CAM-typical outcome streams (zero-inflated count increments).

Question. CAM's verified outcomes and typed quantities are COUNT / BINARY kinds (cam_live contracts.py OutcomeKind;
discord.* quantities are counts) and, in the live lineage, almost always zero (AUDIT-1: 0 verified positives in 717
batches). VMWM models every variable with a (weighted) NIG-linear template plus a reliability grid, a contaminated
likelihood and a widened null (DESIGN.md §1.3-§1.5). Does that machinery (a) stay quiet on a STATIONARY rare-event
stream (every spawn / switch is false), (b) learn the action effect without biasing it through reliability
down-weighting, and (c) pick up an action that STARTS working after a long silent stretch?

Implementation under test: SYN-MECH's own prototype of the change core, `VMWMCore` in
reviews/R3/SYN-MECH/checks/cd_suite.py, imported READ-ONLY (no bytecode written; its module constants untouched:
SIG 0.05, eps 0.01, tau_new 10 + log 3, W 20, rho grid {1..8}). One variable, one parent set, features
phi = [1, 1{a = A}] (F = 2). Actions are exogenous (uniform A/B), so S4 holds and nothing is confounded.

Streams (y = C * increment, C = 0.229 so that the per-step sd under action A at p = 0.05 equals SIG):
  rare_stationary     y = C * Bernoulli(0.05) under A, 0 under B, for 3,000 steps (never changes)
  gauss_stationary    control with the same per-action mean and variance, Gaussian noise under A, 0 under B
  silent_then_works   y = 0 for 2,000 steps (live-like silence), then y = C * Bernoulli(0.10) under A
  gauss_silent_then   control: same means; Gaussian noise under A after the change
Comparators: cumulative least squares on the same features (forgetting 1.0, what REHAB-B's persisted analytic head
does) and RLS with forgetting 0.98.
Metrics: versions, spawns, switches, drift episodes; commit weights of success steps vs other A steps (the
reliability grid commits with weight 1/rho^2); the MAP version's posterior mean of the A effect vs the truth; for the
change streams, steps after the change until the model's predicted A-minus-B effect first stays >= half the true
effect for 50 consecutive steps (decision usefulness for a planner choosing argmax).

Output: ADV-CAM_on_VMWM_rare_counts.json (+ .out). CPU 97, 1 thread. Seeds 0-4 (no tuning; nothing was run before).
"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "reviews", "R3", "SYN-MECH", "checks"))
import numpy as np  # noqa: E402
import cd_suite as cs  # noqa: E402  (SYN-MECH prototype, read-only)

OUT = os.path.join(HERE, "ADV-CAM_on_VMWM_rare_counts.json")
C = 0.229
N = 3000
T0 = 2000
LOG = []          # (id(nig), y, w, phiA) for every NIG.update call

_orig_update = cs.NIG.update


def _logged_update(self, phi_all, y, w=1.0):
    LOG.append((id(self), float(y), float(w), float(phi_all[0, 1])))
    return _orig_update(self, phi_all, y, w)


cs.NIG.update = _logged_update


def stream(kind, seed):
    rng = np.random.default_rng(10_000 + seed)
    a = rng.integers(0, 2, N)                      # 1 = action A, 0 = action B
    u = rng.random(N)
    g = rng.standard_normal(N)
    y = np.zeros(N)
    mean = np.zeros(N)
    for t in range(N):
        if kind in ("rare_stationary", "gauss_stationary"):
            p = 0.05
        else:
            p = 0.0 if t < T0 else 0.10
        if a[t] == 1:
            mean[t] = C * p
            if kind.startswith("gauss"):
                y[t] = C * p + C * np.sqrt(p * (1 - p)) * g[t]
            else:
                y[t] = C * float(u[t] < p)
    return a, y, mean


def ls_path(a, y, lam):
    """effect estimate (A minus B) of (forgetting) least squares on [1, 1{A}] with a tiny ridge, per step (prequential)."""
    A = np.eye(2) * 1e-6
    b = np.zeros(2)
    eff = np.zeros(N)
    for t in range(N):
        w = np.linalg.solve(A, b)
        eff[t] = w[1]
        x = np.array([1.0, float(a[t])])
        A = lam * A + np.outer(x, x)
        b = lam * b + x * y[t]
    return eff


def first_sustained(eff, target, start, hold=50):
    ok = eff >= target
    for t in range(start, N - hold):
        if ok[t:t + hold].all():
            return t - start
    return None


def run(kind, seed):
    LOG.clear()
    a, y, mean = stream(kind, seed)
    core = cs.VMWMCore([0], np.array([0.0]), 2)
    eff = np.zeros(N)
    t0 = time.time()
    for t in range(N):
        phiA = np.array([[1.0, 1.0]])
        phiB = np.array([[1.0, 0.0]])
        eff[t] = core.predict(phiA) - core.predict(phiB)
        phi = phiA if a[t] == 1 else phiB
        core.step(phi, float(y[t]))
    vid = {id(v): i for i, v in enumerate(core.versions)}
    committed = [(vid[o], yy, w, pa) for (o, yy, w, pa) in LOG if o in vid]
    succ = [w for (_, yy, w, pa) in committed if pa == 1.0 and yy > 0]
    afail = [w for (_, yy, w, pa) in committed if pa == 1.0 and yy == 0]
    n_succ_obs = int(((a == 1) & (y > 0)).sum()) if not kind.startswith("gauss") else None
    mapv = int(np.argmax(core.p.sum(1)))
    true_eff_end = C * (0.05 if "stationary" in kind else 0.10)
    ev = core.events
    res = dict(kind=kind, seed=seed, versions=len(core.versions),
               spawns=sum(1 for e in ev if "spawn" in e[1]), switches=sum(1 for e in ev if e[1] == "switch"),
               drift_episodes=sum(1 for e in ev if e[1] == "drift_start"), events=[(int(e[0]), e[1]) for e in ev][:40],
               map_version=mapv, map_version_effect=float(core.versions[mapv].m[0, 1]),
               true_effect_end=true_eff_end,
               vmwm_pred_effect_end=float(eff[-1]),
               cumls_effect_end=float(ls_path(a, y, 1.0)[-1]), rls098_effect_end=float(ls_path(a, y, 0.98)[-1]),
               n_success_observed=n_succ_obs, n_success_committed=len(succ),
               success_commit_weight_mean=float(np.mean(succ)) if succ else None,
               a_failure_commit_weight_mean=float(np.mean(afail)) if afail else None,
               frac_success_weight_lt1=float(np.mean(np.array(succ) < 1.0)) if succ else None,
               frac_afail_weight_lt1=float(np.mean(np.array(afail) < 1.0)) if afail else None,
               time_s=time.time() - t0)
    if "silent" in kind:
        half = 0.5 * true_eff_end
        res["steps_to_half_effect"] = dict(
            vmwm=first_sustained(eff, half, T0),
            cum_ls=first_sustained(ls_path(a, y, 1.0), half, T0),
            rls098=first_sustained(ls_path(a, y, 0.98), half, T0))
        res["events_after_change"] = [(int(e[0]) - T0, e[1]) for e in ev if e[0] >= T0][:20]
    else:
        res["frac_steps_pred_A_gt_B_after_500"] = float(np.mean(eff[500:] > 0))
        res["frac_steps_pred_A_gt_B_cumls_after_500"] = float(np.mean(ls_path(a, y, 1.0)[500:] > 0))
    return res


def main():
    rows = []
    for kind in ("rare_stationary", "gauss_stationary", "silent_then_works", "gauss_silent_then"):
        for seed in range(5):
            r = run(kind, seed)
            rows.append(r)
            print(json.dumps({k: v for k, v in r.items() if k not in ("events",)}), flush=True)
    summ = {}
    for kind in ("rare_stationary", "gauss_stationary", "silent_then_works", "gauss_silent_then"):
        rs = [r for r in rows if r["kind"] == kind]
        s = dict(versions=[r["versions"] for r in rs], spawns=[r["spawns"] for r in rs],
                 switches=[r["switches"] for r in rs], drift=[r["drift_episodes"] for r in rs],
                 map_effect=[round(r["map_version_effect"], 5) for r in rs],
                 vmwm_pred_effect_end=[round(r["vmwm_pred_effect_end"], 5) for r in rs],
                 cumls_effect_end=[round(r["cumls_effect_end"], 5) for r in rs],
                 true_effect=rs[0]["true_effect_end"],
                 success_w=[r["success_commit_weight_mean"] for r in rs],
                 afail_w=[r["a_failure_commit_weight_mean"] for r in rs],
                 succ_committed_over_observed=[(r["n_success_committed"], r["n_success_observed"]) for r in rs])
        if "silent" in kind:
            s["steps_to_half_effect"] = [r["steps_to_half_effect"] for r in rs]
        summ[kind] = s
    out = dict(meta=dict(script=os.path.basename(__file__), cpu=97, threads=1, prototype="SYN-MECH cd_suite.VMWMCore",
                         C=C, N=N, T0=T0), summary=summ, runs=rows)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, default=str)
    os.replace(tmp, OUT)
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
