"""Independent recomputation of the L4-T verdict from score-20261208/eval/*.npz (reviewer code; does not import
crucible6 or l4_protocol)."""
import glob
import json
import os
import re
import sys

import numpy as np

EV = "/workspace/crucible6-runs/l4/score-20261208/eval"
DEC = "/workspace/crucible6-runs/l4/score-20261208/decision.json"
SEEDS = [20, 21, 22, 23, 24]
MARGIN = 15.0
B = 10_000

evs = {}
for f in sorted(glob.glob(os.path.join(EV, "*.npz"))):
    m = re.match(r"(.+)_seed(\d+)\.npz$", os.path.basename(f))
    arm, s = m.group(1), int(m.group(2))
    z = np.load(f)
    evs.setdefault(arm, {})[s] = {k: z[k] for k in z.files}

out = {"arms": sorted(evs), "n_files": sum(len(v) for v in evs.values())}

# ---------------------------------------------------------------- internal consistency of the raw arrays
cons = {"recorded_all": True, "netchem_eq_chemnet": True, "gain_plus_loss_eq_net": True, "survival_bound_viol": 0,
        "spill_unattributed_nonzero": 0, "shapes": set(), "n_agent_episodes": 0, "react_ok_eq_rx_ok": True,
        "rx_counts_sum_eq_rx_ok": True}
for arm, d in evs.items():
    for s, ev in d.items():
        rec = ev["recorded"]
        cons["recorded_all"] &= bool(rec.all())
        cons["shapes"].add(tuple(ev["ep_net_chem"].shape))
        cons["n_agent_episodes"] += int(rec.size)
        nc = ev["ep_net_chem"].astype(np.int64)
        cons["netchem_eq_chemnet"] &= bool(np.array_equal(nc, np.rint(ev["ep_chem_net"]).astype(np.int64)))
        cons["gain_plus_loss_eq_net"] &= bool(np.array_equal(ev["ep_rx_gain"].astype(np.int64)
                                                             + ev["ep_rx_loss"].astype(np.int64), nc))
        cons["survival_bound_viol"] += int(np.sum(rec & (ev["ep_len"].astype(np.int64) * 1 > 300 + nc)))
        cons["spill_unattributed_nonzero"] += int(np.sum(ev["ep_spill_unattributed"] != 0))
        cons["react_ok_eq_rx_ok"] &= bool(np.array_equal(np.rint(ev["ep_react_ok"]).astype(np.int64),
                                                         ev["ep_rx_ok"].astype(np.int64)))
        cons["rx_counts_sum_eq_rx_ok"] &= bool(np.array_equal(ev["ep_rx_counts"].sum(-1), ev["ep_rx_ok"]))
cons["shapes"] = sorted(cons["shapes"])
out["consistency"] = cons


def per_world(ev, key="ep_net_chem"):
    """[W]: mean over eval episodes and agents (recorded mask) of one metric."""
    rec = ev["recorded"].astype(np.float64)
    x = ev[key].astype(np.float64)
    return (x * rec).sum(axis=(0, 2)) / np.maximum(rec.sum(axis=(0, 2)), 1.0)


def mat(arm, key="ep_net_chem", seeds=None):
    seeds = seeds or sorted(evs[arm])
    return np.stack([per_world(evs[arm][s], key) for s in seeds]), seeds


X = {a: mat(a)[0] for a in evs}
out["arm_means"] = {a: float(X[a].mean()) for a in sorted(X)}
out["arm_seed_means"] = {a: {s: float(v) for s, v in zip(sorted(evs[a]), X[a].mean(axis=1))} for a in sorted(X)}

# ---------------------------------------------------------------- point estimates
pt, sc, pm = X["ptft"], X["scratch"], X["permft"]
out["delta_ptft_scratch"] = float(pt.mean() - sc.mean())
out["delta_ptft_permft"] = float(pt.mean() - pm.mean())
out["per_seed_delta_vs_scratch_paired"] = (pt.mean(1) - sc.mean(1)).tolist()
out["per_seed_delta_vs_permft_paired"] = (pt.mean(1) - pm.mean(1)).tolist()
out["positive_seeds_vs_scratch"] = int(np.sum(pt.mean(1) - sc.mean(1) > 0))

# ---------------------------------------------------------------- bootstraps (own RNG, numpy PCG64)
rng = np.random.default_rng(20261208)
W = pt.shape[1]
S = pt.shape[0]


def boot_unpaired_seeds(arms, n=B, rng=rng):
    """Registered design: worlds resampled once per replicate (shared across arms), seeds resampled
    independently per arm. Returns arm -> [n] replicate grand means."""
    wi = rng.integers(0, W, size=(n, W))
    wc = np.zeros((n, W))
    np.add.at(wc, (np.repeat(np.arange(n), W), wi.ravel()), 1.0)
    reps = {}
    for a in arms:
        x = X[a]
        Sa = x.shape[0]
        si = rng.integers(0, Sa, size=(n, Sa))
        sc_ = np.zeros((n, Sa))
        np.add.at(sc_, (np.repeat(np.arange(n), Sa), si.ravel()), 1.0)
        reps[a] = np.einsum("ns,sw,nw->n", sc_, x, wc) / (Sa * W)
    return reps


def boot_paired_seeds(a, b, n=B, rng=rng):
    """Sensitivity: seeds resampled jointly (paired by learner seed), worlds shared."""
    d = X[a] - X[b]
    wi = rng.integers(0, W, size=(n, W))
    si = rng.integers(0, S, size=(n, S))
    wc = np.zeros((n, W)); np.add.at(wc, (np.repeat(np.arange(n), W), wi.ravel()), 1.0)
    scn = np.zeros((n, S)); np.add.at(scn, (np.repeat(np.arange(n), S), si.ravel()), 1.0)
    return np.einsum("ns,sw,nw->n", scn, d, wc) / (S * W)


reps = boot_unpaired_seeds(["ptft", "scratch", "permft", "shufft"])
res = {}
for c in ("scratch", "permft"):
    d = reps["ptft"] - reps[c]
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = (1 + np.sum(d - MARGIN <= 0)) / (B + 1)
    dp = boot_paired_seeds("ptft", c)
    lop, hip = np.percentile(dp, [2.5, 97.5])
    res[c] = {"ci95_unpaired_seeds": [float(lo), float(hi)], "p_one_sided_vs_margin": float(p),
              "ci95_paired_seeds": [float(lop), float(hip)],
              "min_replicate_delta": float(d.min()), "frac_reps_le_margin": float(np.mean(d <= MARGIN))}
# Holm over 2 tests
ps = sorted(((res[c]["p_one_sided_vs_margin"], c) for c in res))
running, stop = 0.0, False
for i, (p, c) in enumerate(ps):
    adj = min(1.0, max(running, (len(ps) - i) * p))
    running = adj
    rej = (not stop) and adj < 0.05
    stop = stop or not rej
    res[c]["p_holm"] = adj
    res[c]["holm_reject"] = rej
    res[c]["pass"] = bool(rej and res[c]["ci95_unpaired_seeds"][0] > MARGIN)
out["gating"] = res
d = reps["shufft"] - reps["scratch"]
out["shufft_vs_scratch"] = {"delta": float(X["shufft"].mean() - X["scratch"].mean()),
                            "ci95": [float(v) for v in np.percentile(d, [2.5, 97.5])]}

# seed-level only analyses (5 paired seeds): t interval of the per-seed paired deltas
from math import sqrt
for c in ("scratch", "permft"):
    ds = pt.mean(1) - X[c].mean(1)
    se = ds.std(ddof=1) / sqrt(len(ds))
    t975 = 2.7764451051977987          # t(0.975, df=4)
    out[f"seed_t_ci95_vs_{c}"] = [float(ds.mean() - t975 * se), float(ds.mean() + t975 * se)]

# world-level only: per-world deltas (seed-averaged), fraction of worlds with a positive delta
dw = pt.mean(0) - sc.mean(0)
out["worlds_positive_vs_scratch"] = int(np.sum(dw > 0))
out["worlds_negative_vs_scratch"] = int(np.sum(dw < 0))
# concentration: share of ptft agent-episodes with positive net chem; share of total from top 10% worlds
pos = np.concatenate([(evs["ptft"][s]["ep_net_chem"] > 0).ravel() for s in SEEDS])
out["ptft_frac_agent_episodes_positive"] = float(pos.mean())
w_sorted = np.sort(pt.mean(0))[::-1]
out["ptft_share_from_top_10pct_worlds"] = float(w_sorted[: W // 10].sum() / w_sorted.sum())
out["ptft_per_world_sd"] = float(pt.std(axis=1, ddof=1).mean())

# reported values: zero-shot, l1ref, auc, survival
out["l1ref"] = {"ptft_20_21": float(pt[:2].mean()), "scratch_20_21": float(sc[:2].mean()),
                "l1ref_5m": float(X["l1ref_5m"].mean()), "l1ref_50m": float(X["l1ref_50m"].mean()),
                "l1ref_50m_by_seed": X["l1ref_50m"].mean(1).tolist(), "ptft_by_seed_20_21": pt[:2].mean(1).tolist()}
out["l1ref"]["transfer_ratio"] = (out["l1ref"]["ptft_20_21"] - out["l1ref"]["scratch_20_21"]) / (
    out["l1ref"]["l1ref_50m"] - out["l1ref"]["scratch_20_21"])
out["zero_shot_minus_frozen"] = float(X["zs_pt"].mean() - X["frozen"].mean())
L = {a: mat(a, "ep_len")[0] for a in evs}
out["ep_len_means"] = {a: float(L[a].mean()) for a in sorted(L)}
out["auc"] = {a: float(np.mean([X[z].mean(), X[f"{a}_mid"].mean(), X[a].mean()]))
              for a, z in (("ptft", "zs_pt"), ("scratch", "frozen"), ("permft", "zs_perm"), ("shufft", "zs_shuf"))}

# ---------------------------------------------------------------- compare with decision.json
dec = json.load(open(DEC))
t = dec["decision"]["tests"]
cmp = {}
for c in ("scratch", "permft"):
    r = t[f"ep_net_chem_vs_{c}"]
    cmp[c] = {"delta_reported": r["delta"], "delta_mine": out[f"delta_ptft_{c}"],
              "ci95_reported": r["ci95"], "ci95_mine": res[c]["ci95_unpaired_seeds"],
              "p_holm_reported": r["p_holm"], "p_holm_mine": res[c]["p_holm"],
              "control_mean_reported": r["control_mean"], "candidate_mean_reported": r["candidate_mean"]}
cmp["per_seed_reported"] = dec["decision"]["per_seed_rule"]["per_seed_delta_vs_scratch"]
cmp["per_seed_mine"] = out["per_seed_delta_vs_scratch_paired"]
cmp["arm_means_max_abs_diff"] = max(abs(dec["arm_means"][a]["ep_net_chem"] - out["arm_means"][a]) for a in out["arm_means"])
cmp["ep_len_max_abs_diff"] = max(abs(dec["arm_means"][a]["ep_len"] - out["ep_len_means"][a]) for a in out["ep_len_means"])
out["compare"] = cmp
verdict = "PASS" if (res["scratch"]["pass"] and res["permft"]["pass"] and out["positive_seeds_vs_scratch"] >= 4
                     and cons["recorded_all"] and cons["survival_bound_viol"] == 0) else "FAIL"
out["my_verdict"] = verdict
json.dump(out, sys.stdout, indent=1, default=str)
