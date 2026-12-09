"""ADV-FAIR (Round 4): how much of VCEN's declared-arm predictions is the DECLARED STRUCTURE, with no versioning, no
routing, no NIG evidence and no type-II-ML priors?

VCEN's declared arm (DESIGN §1.1, §1.4 V0+) gives the learner (a) the tensor family phi_rf'(x) (x) [e, 1] on E-B3 / E-B8
and (b) per-slot input blocks with per-slot cues on E-B4. The x_layout strings only name column roles
("[x(4), e(6)]", "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"). The multiplicative form is the generator's exact
function class: E-B3/E-B8 targets are f(x, e) = sum_m c_m g_m(x) with e = P c, P orthogonal, i.e. f = e^T P g(x),
bilinear in (e, g(x)); E-B4 slot j reads only x_j and is routed only by cue_j (generator docstrings).

Static exact ridges with exactly that structure, one lambda for all blocks tuned on seed 100 among {1e-3, 0.1, 10}
(calibrate's ridge grid), are run through BENCH's in-process harness (clr.bench.calibrate), dev seeds 0-2:
  E-B3 calib:  rf_schema_free = RF ridge over all columns, D 512 (= B-RF / calibration ridge)
               tensor_declared = [x, 1] + RF(x; 128) + RF'(x; 64) (x) [e, 1]
  E-B4 calib:  rf_schema_free (D 512)
               perslot_joint_rf = per output j: ridge on RF([x_j, cue_j]; 256) + [x_j, cue_j, 1]
               perslot_tensor   = per output j: ridge on [x_j, 1] + RF(x_j; 48) (x) [1, cue_j, vech(cue_j cue_j^T)]
Compared with VCEN's frozen thresholds (P3.1/P3.2, P4.1/P4.2) and its calibration context numbers.

    PYTHONPATH=src taskset -c 52 env OMP_NUM_THREADS=1 ... python reviews/R4/checks/ADV-FAIR_on_VCEN_declared_static.py
Output: reviews/R4/checks/ADV-FAIR_on_VCEN_declared_static/*.json, ADV-FAIR_on_VCEN_declared_static.out
"""
import json
import os
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ADV-FAIR_on_VCEN_declared_static")
os.makedirs(OUT, exist_ok=True)
import clr.bench.calibrate as cal  # noqa: E402
from clr.analytic import FeatureMap, RidgeStats  # noqa: E402
from clr.bench import FAMILIES  # noqa: E402
from clr.core import BaseLearner  # noqa: E402

LAMS = (1e-3, 0.1, 10.0)
CFG = {"E-B3": {}, "E-B4": {}, "E-B8": {"n_shifts": 1000, "n_new_mech": 8, "p_new": 0.01, "delay_min": 100}}


class BlockRidge(BaseLearner):
    """One exact ridge per output group; each group has its own feature function of x."""

    def __init__(self, groups, lam):
        super().__init__()
        self.groups = groups                       # list of (output column indices, feature fn)
        self.stats = None
        self.lam = lam

    def _init(self, x):
        self.stats = [RidgeStats(f(x[:1]).shape[1], len(cols), self.lam) for cols, f in self.groups]

    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64).reshape(len(x), -1)
        if self.stats is None:
            self._init(x)
        for (cols, f), st in zip(self.groups, self.stats):
            st.update(f(x), y[:, cols])
        self.n_observed += len(x)

    def predict(self, x, task_id=None):
        x = np.asarray(x, np.float64)
        k = sum(len(c) for c, _ in self.groups)
        out = np.zeros((len(x), k))
        for (cols, f), st in zip(self.groups, self.stats):
            out[:, cols] = st.predict(f(x))
        return out

    def resources(self):
        pb = sum(st.persistent_bytes() for st in self.stats) if self.stats else 0
        return {"persistent_bytes": pb, "n_params_total": 0, "stored_samples": 0, "train_flops": 0.0}


def rf(d, D, seed):
    return FeatureMap("relu", d, D, seed=seed)


def builders(fam, ep, seed):
    if fam == "E-B3":
        d = ep.config["d_x"]
        de = ep.in_dim - d
        f_all = rf(ep.in_dim, 512, 1000 + seed)
        f1, f2 = rf(d, 128, 2000 + seed), rf(d, 64, 3000 + seed)
        k = list(range(ep.out_dim))

        def tensor(x):
            xx, e = x[:, :d], x[:, d:]
            e1 = np.concatenate([e, np.ones((len(x), 1))], 1)
            t = (f2(xx)[:, :, None] * e1[:, None, :]).reshape(len(x), -1)
            return np.concatenate([xx, np.ones((len(x), 1)), f1(xx), t], 1)
        return {"rf_schema_free": [(k, f_all)], "tensor_declared": [(k, tensor)]}
    if fam == "E-B4":
        p, ds, dc = ep.config["n_slots"], ep.config["d_s"], ep.config["d_c"]
        f_all = rf(ep.in_dim, 512, 1000 + seed)
        iu = np.triu_indices(dc)
        groups_joint, groups_tensor, groups_small = [], [], []
        for j in range(p):
            xs = slice(j * ds, (j + 1) * ds)
            cs = slice(p * ds + j * dc, p * ds + (j + 1) * dc)
            fj = rf(ds + dc, 256, 4000 + 10 * seed + j)
            fs = rf(ds + dc, 96, 6000 + 10 * seed + j)
            gj = rf(ds, 48, 5000 + 10 * seed + j)

            def joint(x, xs=xs, cs=cs, fj=fj):
                u = np.concatenate([x[:, xs], x[:, cs]], 1)
                return np.concatenate([fj(u), u, np.ones((len(x), 1))], 1)

            def joint_s(x, xs=xs, cs=cs, fs=fs):
                u = np.concatenate([x[:, xs], x[:, cs]], 1)
                return np.concatenate([fs(u), u, np.ones((len(x), 1))], 1)

            def tens(x, xs=xs, cs=cs, gj=gj):
                c = x[:, cs]
                q = np.concatenate([np.ones((len(x), 1)), c, (c[:, :, None] * c[:, None, :])[:, iu[0], iu[1]]], 1)
                t = (gj(x[:, xs])[:, :, None] * q[:, None, :]).reshape(len(x), -1)
                return np.concatenate([x[:, xs], np.ones((len(x), 1)), t], 1)
            groups_joint.append(([j], joint))
            groups_small.append(([j], joint_s))
            groups_tensor.append(([j], tens))
        return {"rf_schema_free": [(list(range(p)), f_all)], "perslot_joint_rf": groups_joint,
                "perslot_tensor": groups_tensor, "perslot_joint_rf_d96": groups_small}
    if fam == "E-B8":
        d = ep.config["d_x"]
        k = list(range(ep.out_dim))
        out = {"rf_schema_free": [(k, rf(ep.in_dim, 512, 1000 + seed))]}
        for Dp in (32, 64):
            f1, f2 = rf(d, 128, 2000 + seed), rf(d, Dp, 3000 + seed)

            def tensor(x, f1=f1, f2=f2):
                xx, e = x[:, :d], x[:, d:]
                e1 = np.concatenate([e, np.ones((len(x), 1))], 1)
                t = (f2(xx)[:, :, None] * e1[:, None, :]).reshape(len(x), -1)
                return np.concatenate([xx, np.ones((len(x), 1)), f1(xx), t], 1)
            out[f"tensor_declared_d{Dp}"] = [(k, tensor)]
        return out
    raise ValueError(fam)


def eb8_extras(ep, run):
    """calibrate.extras('E-B8') minus the fresh-learner pairs (they need a clr.bench learner spec)."""
    from collections import defaultdict
    T = ep.config["n_shifts"]
    by_third, by_type = defaultdict(list), defaultdict(list)
    for c in ep.capabilities:
        d = run["diag"].get(c.capability_id)
        by_third[min(2, 3 * c.private["shift"] // T)].append(d)
        by_type[c.private["task_type"]].append(d)
    m = lambda v: float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None
    return {"acq_early_mid_late": [m(by_third[k]) for k in range(3)], "acq_by_type": {k: m(v) for k, v in by_type.items()}}


def run(fam, name, lam, seed):
    key = f"{fam}__{name}__l{lam}__s{seed}"
    p = os.path.join(OUT, key + ".json")
    if os.path.exists(p):
        return json.load(open(p))
    ep = FAMILIES[fam].make(CFG[fam], seed)
    L = BlockRidge(builders(fam, ep, seed)[name], lam)
    t0 = time.time()
    r = cal.run_episode(ep, L)
    rec = {"family": fam, "learner": name, "lam": lam, "seed": seed, "summary": cal.summarize(ep, r),
           "extras": eb8_extras(ep, r) if fam == "E-B8" else cal.extras(fam, ep, r, {"name": "ridge"}, seed),
           "refs": cal.ref_summary(ep),
           "persistent_bytes": r["persistent_bytes"], "wall_s": time.time() - t0}
    tmp = p + ".tmp"
    json.dump(cal._jsonable(rec), open(tmp, "w"), indent=1)
    os.replace(tmp, p)
    return rec


def ci(v):
    v = np.asarray([x for x in v if x is not None], float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return f"{v.mean():.3f} ± {h:.3f} ({', '.join(f'{x:.3f}' for x in v)})"


METRICS = {
    "E-B3": [("fresh final_mean", "summary.final_mean", "P3.1 >= 0.93 (B-RF 0.867)"),
             ("boundary", "summary.split_boundary_mean", "P3.1 >= 0.85 (B-RF 0.741)"),
             ("unseen_region", "summary.split_unseen_region_mean", "P3.1 >= 0.55 (B-RF 0.457)"),
             ("novel_zero_shot", "summary.novel_mean", "P3.1 >= 0.75 (B-RF 0.510, B-RP 0.398)"),
             ("protected", "summary.split_protected_mean", "P3.2: protected - fresh <= 0.04"),
             ("forgetting_max", "summary.forgetting_max", "P3.2 <= 0.08 (B-RF 0.164)"),
             ("forgetting_mean", "summary.forgetting_mean", "P3.2 <= 0.02")],
    "E-B8": [("final_mean", "summary.final_mean", "P8.1 >= 0.90 (B-RF 0.792; B-RP 0.870), VCEN at 16.9 MB"),
             ("acq_mean", "summary.acq_mean", "context"),
             ("acq_new_mech", "extras.acq_by_type.new_mech", "P8.1 >= 0.60 (B-RF 0.482; B-RP 0.624)"),
             ("acq_novel", "extras.acq_by_type.novel", "P8.1 >= 0.90 (B-RP 0.823)"),
             ("acq_early", "extras.acq_early_mid_late[0]", "P8.1: late >= early - 0.03"),
             ("acq_late", "extras.acq_early_mid_late[2]", "P8.1: late >= early - 0.03"),
             ("forgetting_mean", "summary.forgetting_mean", "context")],
    "E-B4": [("final_mean", "summary.final_mean", "P4.1 >= 0.75 (Bayes 0.899; B-RF 0.577; B-RP 0.616)"),
             ("novel_comp_mean", "extras.novel_comp_mean", "P4.1 >= 0.55 (B-RF 0.069; B-RP 0.067)"),
             ("novelslot_mean", "extras.novelslot_mean", "P4.2: 0.20 <= novelslot <= novel_comp - 0.15"),
             ("forgetting_max", "summary.forgetting_max", "P4.1 <= 0.10"),
             ("forgetting_mean", "summary.forgetting_mean", "P4.1 <= 0.02"),
             ("bayes_final_mean (ref)", "refs.bayes_final_mean", "Bayes ceiling")],
}


def g(rec, key):
    o = rec
    for part in key.split("."):
        idx = None
        if part.endswith("]"):
            part, idx = part[:-1].split("[")
        o = o.get(part) if isinstance(o, dict) else None
        if idx is not None and o is not None:
            o = o[int(idx)]
    return o


def main():
    lines = []
    pr = lambda s: (lines.append(s), print(s, flush=True))
    import sys
    fams = sys.argv[1:] or ["E-B3", "E-B4"]
    for fam in fams:
        ep0 = FAMILIES[fam].make(CFG[fam], 100)
        for name in builders(fam, ep0, 100):
            if name == "tensor_declared_d64":      # cost: reuse the lambda tuned for d32 (stated in the output)
                tune = [(json.load(open(os.path.join(OUT, f"{fam}__tensor_declared_d32__l{l}__s100.json")))
                         ["summary"]["final_mean"], l) for l in LAMS]
            else:
                tune = [(run(fam, name, lam, 100)["summary"]["final_mean"], lam) for lam in LAMS]
            lam = max(tune)[1]
            recs = [run(fam, name, lam, s) for s in (0, 1, 2)]
            pr(f"## {fam} {'h1000' if fam == 'E-B8' else 'calib'} — {name}, lambda {lam} (seed-100 tuning final_mean "
               f"{', '.join(f'{v:.3f}' for v, _ in tune)}); persistent bytes {recs[0]['persistent_bytes']}")
            for lab, key, thr in METRICS[fam]:
                pr(f"- {lab:22s} {ci([g(r, key) for r in recs])}   [{thr}]")
            if fam == "E-B3":
                pr(f"- protected - fresh gap  {ci([g(r, 'summary.split_protected_mean') - g(r, 'summary.final_mean') for r in recs])}")
            pr("")
    with open(os.path.join(HERE, "ADV-FAIR_on_VCEN_declared_static.out"), "a") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
