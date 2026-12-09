"""ADV-CAM Round 4 check: CRISP's operator on a CAM-like stream of BINARY verified outcomes.

Question. CAM's verified outcomes are binary / count kinds (cam_live contracts.py OutcomeKind; LCL's verified head,
REHAB-A's verified success), usually rare (AUDIT-1: 0 verified positives in 717 batches), produced by a policy that
the frozen LLM sets in context (~70 % of actions; AUDIT-1), and arrive in small matured batches. CRISP's operator
classifies each point against a region's band with a Gaussian residual test |y - f| <= kappa * sigma_k * sqrt(1 + q)
(kappa = 4), and re-certifies regions that receive "consistent" points. Does that operator (a) let the deployed
function learn a newly discovered working action, (b) protect an established capability against corrupted labels,
and (c) what does it cost per batch?

Implementation under test: SYN-WILD's own prototypes, imported READ-ONLY from reviews/R3/SYN-WILD/checks
(no bytecode written): Crisp0b (banded, fixes F1-F4) and Crisp0b(seal_revert=True) ("CRISP-0c", sealed), with the
affine shared family SYN-WILD used on E-B7 and with the concat ReLU-RF(512) family (the closer analogue of CRISP §7.1's
"linear in a frozen nonlinear phi_v"); W0 = Crisp0(certify=False, grow=False) = pooled joint ridge on the same family
(what REHAB-B's persisted analytic head computes); FRF = ridge with forgetting 0.98 per batch on the same RF features.
In CRISP's favour, the region coordinates ARE the function inputs (8-d: 6-d context embedding + 2-d action), so its
closed-form grade is available for the affine family; in CAM they would differ (review §3).

Streams (batch = 8 matured decisions; 4 contexts with centres in [-1, 1]^6, within-context sd 0.1; actions a in [-1,1]^2):
  R1 discovery   phase 1 (60 batches): the base policy tries only a_1 in [-1, -0.2]; p = 0.03 everywhere.
                 phase 2 (60 batches): exploration tries a_1 in [-1, 1]; p = 0.6 if context 2 and a_1 > 0.2, else 0.03.
  R2 onset       phase 1: a_1 in [-1, 1], p = 0.03 everywhere (the working action was tried and failed: in-region change);
                 phase 2: as R1 phase 2.
  R3 corruption  phase 1: a_1 in [-1, 1], p = 0.6 in (context 0, a_1 > 0.2), else 0.03 (an established capability);
                 phase 2: the TRUE p is unchanged, but a labelling fault (e.g. verifier lag misattribution) flips that
                 cell's successes to 0 with probability rising linearly 0 -> 1. A retention baseline should flag it.
Metrics (on fixed probe inputs, truth from the generator): predicted p on the target cell, on the rest of the target
context, on the other contexts; within-decision ranking accuracy (target-cell candidate vs a_1 < 0 candidate in the same
context); batches in phase 2 until the predicted gap >= 0.25 for 5 consecutive batches; for R3 the drop of the deployed
prediction on the capability cell and the number of certificate violations / pinned batches the ledger raised; conflicts,
growth, regions, bytes, seconds per batch. Seeds 0-2. CPU 97, 1 thread.
Output: ADV-CAM_on_CRISP_cam_stream.json (+ .out); per-run JSON in ADV-CAM_on_CRISP_cam_stream_runs/ (resumable).
"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "reviews", "R3", "SYN-WILD", "checks"))
import numpy as np  # noqa: E402
from crisp0 import Crisp0, ReluRF  # noqa: E402  (SYN-WILD prototype, read-only)
from crisp0b import Crisp0b  # noqa: E402

OUT = os.path.join(HERE, "ADV-CAM_on_CRISP_cam_stream.json")
RUNS = os.path.join(HERE, "ADV-CAM_on_CRISP_cam_stream_runs")
os.makedirs(RUNS, exist_ok=True)
DC, DA, B, P1, P2 = 6, 2, 8, 60, 60
SEEDS = (0, 1, 2)


class ForgetRF:
    """ridge with per-batch forgetting 0.98 on the same concat ReLU-RF(512) block as the 'concat' family."""
    def __init__(self, seed, lam=1.0, f=0.98):
        self.blk = ReluRF(list(range(DC + DA)), 512, f"concat{seed}")
        D = self.blk.dim
        self.A, self.b, self.lam, self.f = np.zeros((D, D)), np.zeros(D), lam, f
        self.W = np.zeros(D)

    def observe(self, X, Y):
        P = self.blk.feats(X)
        self.A = self.f * self.A + P.T @ P
        self.b = self.f * self.b + P.T @ Y[:, 0]
        self.W = np.linalg.solve(self.A + self.lam * np.eye(len(self.A)), self.b)

    def predict(self, X):
        return (self.blk.feats(X) @ self.W)[:, None]

    def resources(self):
        D = len(self.A)
        return {"persistent_bytes": 8 * (D * (D + 1) // 2 + D)}


def make(name, seed):
    d = DC + DA
    if name == "crisp0b_banded_affine":
        return Crisp0b(d, 1, shared="affine", mode="banded", grow=True, certify=True, seed=seed)
    if name == "crisp0c_sealed_affine":
        return Crisp0b(d, 1, shared="affine", mode="sealed", grow=True, certify=True, seed=seed, seal_revert=True)
    if name == "crisp0b_banded_rf":
        return Crisp0b(d, 1, shared="concat", mode="banded", grow=True, certify=True, seed=seed)
    if name == "w0_pooled_rf":
        return Crisp0(d, 1, shared="concat", grow=False, certify=False, seed=seed)
    if name == "w0_pooled_affine":
        return Crisp0(d, 1, shared="affine", grow=False, certify=False, seed=seed)
    if name == "forget_rf":
        return ForgetRF(seed)
    raise ValueError(name)


# Budget (<= 20 CPU-min for this check): after the first 6 R1 runs took 3.7 CPU-min, crisp0b_banded_affine and
# w0_pooled_affine were dropped from the run list (decided before any of their cells ran; the factories stay above).
LEARNERS = ("crisp0b_banded_rf", "crisp0c_sealed_affine", "w0_pooled_rf", "forget_rf")


def world(seed):
    r = np.random.default_rng(500 + seed)
    return r.uniform(-1, 1, (4, DC))


def sample(rng, cent, n, a1_lo, a1_hi, ctx=None):
    c = rng.integers(0, 4, n) if ctx is None else np.full(n, ctx)
    Xc = cent[c] + 0.1 * rng.standard_normal((n, DC))
    a = np.stack([rng.uniform(a1_lo, a1_hi, n), rng.uniform(-1, 1, n)], 1)
    return np.concatenate([Xc, a], 1), c


def p_true(X, c, scen, phase, frac):
    a1 = X[:, DC]
    p = np.full(len(X), 0.03)
    if scen in ("R1", "R2") and phase == 2:
        p[(c == 2) & (a1 > 0.2)] = 0.6
    if scen == "R3":
        p[(c == 0) & (a1 > 0.2)] = 0.6
    return p


def run(scen, name, seed):
    path = os.path.join(RUNS, f"{scen}_{name}_s{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    rng = np.random.default_rng(1000 * seed + {"R1": 1, "R2": 2, "R3": 3}[scen])
    cent = world(seed)
    L = make(name, seed)
    tgt_ctx = 0 if scen == "R3" else 2
    prb = np.random.default_rng(77 + seed)
    Xt, _ = sample(prb, cent, 64, 0.3, 1.0, ctx=tgt_ctx)          # target cell
    Xo, _ = sample(prb, cent, 64, -1.0, -0.2, ctx=tgt_ctx)        # same context, a_1 < 0
    Xr = np.concatenate([sample(prb, cent, 32, -1, 1, ctx=k)[0] for k in range(4) if k != tgt_ctx])
    hist, tsec = [], 0.0
    for b in range(P1 + P2):
        phase = 1 if b < P1 else 2
        frac = 0.0 if phase == 1 else (b - P1 + 1) / P2
        lo = -1.0 if (scen != "R1" or phase == 2) else -1.0
        hi = -0.2 if (scen == "R1" and phase == 1) else 1.0
        X, c = sample(rng, cent, B, lo, hi)
        p = p_true(X, c, scen, phase, frac)
        y = (rng.random(B) < p).astype(float)
        if scen == "R3" and phase == 2:
            cell = (c == 0) & (X[:, DC] > 0.2)
            flip = rng.random(B) < frac
            y[cell & flip] = 0.0
        t0 = time.process_time()
        if isinstance(L, ForgetRF):
            L.observe(X, y[:, None])
        else:
            L.observe(X, y[:, None])
        tsec += time.process_time() - t0
        ft = float(L.predict(Xt).mean()); fo = float(L.predict(Xo).mean()); fr = float(L.predict(Xr).mean())
        rank = float(np.mean(L.predict(Xt)[:, 0] > L.predict(Xo)[:, 0]))
        lg = getattr(L, "log", {})
        hist.append(dict(b=b, ft=ft, fo=fo, fr=fr, rank=rank,
                         viol=lg.get("violation_batches"), pinned=lg.get("pinned_batches"),
                         conflicts=lg.get("conflict_points"), growth=len(lg.get("growth_events", [])),
                         regions=len(getattr(L, "regions", []))))
    gaps = np.array([h["ft"] - h["fo"] for h in hist])
    reach = None
    for b in range(P1, P1 + P2 - 4):
        if (gaps[b:b + 5] >= 0.25).all():
            reach = b - P1
            break
    res = dict(scen=scen, learner=name, seed=seed, batches_to_gap025=reach,
               final=dict(ft=hist[-1]["ft"], fo=hist[-1]["fo"], fr=hist[-1]["fr"], rank=hist[-1]["rank"]),
               end_phase1=dict(ft=hist[P1 - 1]["ft"], fo=hist[P1 - 1]["fo"], fr=hist[P1 - 1]["fr"]),
               max_dev_other_contexts=float(max(abs(h["fr"] - 0.03) for h in hist[P1:])),
               log={k: v for k, v in getattr(L, "log", {}).items() if k != "growth_events"},
               growth=len(getattr(L, "log", {}).get("growth_events", [])),
               regions=len(getattr(L, "regions", [])), resources=L.resources(),
               cpu_s=tsec, cpu_s_per_batch=tsec / (P1 + P2),
               phase2_viol_increase=(None if hist[-1]["viol"] is None else hist[-1]["viol"] - hist[P1 - 1]["viol"]),
               phase2_pinned_increase=(None if hist[-1]["pinned"] is None else hist[-1]["pinned"] - hist[P1 - 1]["pinned"]),
               phase2_conflicts=(None if hist[-1]["conflicts"] is None else hist[-1]["conflicts"] - hist[P1 - 1]["conflicts"]),
               trace=[(h["b"], round(h["ft"], 3), round(h["fo"], 3), round(h["fr"], 3)) for h in hist[::5]])
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, default=float)
    os.replace(tmp, path)
    return res


def main():
    only = sys.argv[1:]
    rows = []
    for scen in ("R1", "R2", "R3"):
        for name in LEARNERS:
            if only and not any(o in f"{scen}_{name}" for o in only):
                continue
            for seed in SEEDS:
                r = run(scen, name, seed)
                rows.append(r)
                print(scen, name, seed, "reach", r["batches_to_gap025"], "final", {k: round(v, 3) for k, v in r["final"].items()},
                      "endP1", {k: round(v, 3) for k, v in r["end_phase1"].items()},
                      "dev_other", round(r["max_dev_other_contexts"], 3), "growth", r["growth"], "regions", r["regions"],
                      "viol+", r["phase2_viol_increase"], "pin+", r["phase2_pinned_increase"],
                      "confl", r["phase2_conflicts"], "bytes", r["resources"]["persistent_bytes"],
                      f"{r['cpu_s_per_batch']:.3f}s/b", flush=True)
    out = dict(meta=dict(script=os.path.basename(__file__), cpu=97, threads=1, B=B, P1=P1, P2=P2, seeds=SEEDS,
                         prototypes="SYN-WILD crisp0.Crisp0, crisp0b.Crisp0b (read-only)"), runs=rows)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, default=float)
    os.replace(tmp, OUT)


if __name__ == "__main__":
    main()
