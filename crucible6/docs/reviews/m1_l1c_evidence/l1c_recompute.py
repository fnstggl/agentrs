"""Reviewer's independent recomputation of L1-C (L1-C-L0-ppo_rnn-intake-v1) from the per-world eval arrays.

Reads only eval/*.npz of a scoring directory (arrays [episodes, worlds, agents]); does not import crucible6. Own
per-(seed, world) scores, arm means, hierarchical bootstrap (own numpy RNG stream, NOT the registered SplitMix
stream), one-sided bootstrap p for H0 delta <= margin, Holm, per-seed rule, validity re-checks, robustness variants and
gaming diagnostics. Usage: python l1c_recompute.py <score_dir> <out.json>"""
import glob
import json
import os
import sys

import numpy as np

E0, BASAL, MARGIN, N_BOOT, ALPHA = 300, 1, 25.0, 10_000, 0.05
ACTIONS = (["WAIT", "MOVE", "TURN_L", "TURN_R"] + [f"GRASP{i}" for i in range(6)] + [f"RELEASE{i}" for i in range(6)]
           + ["REACT", "APPLY_HEAT"] + [f"EMIT{i}" for i in range(4)])


def load(score_dir):
    arms = {}
    for f in sorted(glob.glob(os.path.join(score_dir, "eval", "*_seed*.npz"))):
        arm, seed = os.path.basename(f)[:-4].rsplit("_seed", 1)
        z = np.load(f, allow_pickle=False)
        arms.setdefault(arm, {})[int(seed)] = {k: z[k] for k in z.files}
    return {a: [v[s] for s in sorted(v)] for a, v in arms.items()}, {a: sorted(v) for a, v in arms.items()}


def per_world(ev, metric):
    m = ev["recorded"].astype(np.float64)
    return (ev[metric].astype(np.float64) * m).sum(axis=(0, 2)) / np.maximum(m.sum(axis=(0, 2)), 1.0)


def scores(evals, metric):
    return {a: np.stack([per_world(ev, metric) for ev in evs]) for a, evs in evals.items()}   # arm -> [S, W]


def boot(sc, rng, n=N_BOOT):
    W = next(iter(sc.values())).shape[1]
    wi = rng.integers(0, W, size=(n, W))                                   # shared (paired) world draw
    out = {}
    for a, x in sc.items():
        si = rng.integers(0, x.shape[0], size=(n, x.shape[0]))             # independent seed draw per arm
        # mean over drawn seeds of the mean over drawn worlds
        out[a] = np.stack([x[si[r]][:, wi[r]].mean() for r in range(n)])
    return out


def holm(p):
    items = sorted(p.items(), key=lambda kv: kv[1])
    out, run = {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * v))
        out[k] = run
    return out


def main(score_dir, out_path):
    evals, seeds = load(score_dir)
    res = {"seeds": seeds, "shapes": {a: list(evs[0]["ep_len"].shape) for a, evs in evals.items()}}
    # ---- validity re-checks
    res["all_recorded"] = all(bool(ev["recorded"].all()) for evs in evals.values() for ev in evs)
    res["survival_bound_violations"] = int(sum(np.sum(ev["recorded"] & (ev["ep_len"].astype(np.int64) * BASAL >
                                                                     E0 + ev["ep_net_chem"].astype(np.int64)))
                                               for evs in evals.values() for ev in evs))
    res["identity_net_eq_gain_plus_loss_violations"] = int(sum(np.sum(ev["ep_net_chem"] != ev["ep_rx_gain"] +
                                                                      ev["ep_rx_loss"]) for evs in evals.values()
                                                               for ev in evs))
    res["chem_net_float_vs_int_max_abs"] = float(max(np.max(np.abs(ev["ep_chem_net"] - ev["ep_net_chem"]))
                                                     for evs in evals.values() for ev in evs))
    # ---- arm means
    metrics = ["ep_net_chem", "ep_len", "ep_energy_in", "ep_energy_net", "ep_react_ok", "ep_react_tries", "ep_rx_gain",
               "ep_rx_loss", "ep_rx_reversals", "ep_cap_spill", "ep_spill_unattributed", "ep_return"]
    res["arm_means"] = {a: {m: float(scores(evals, m)[a].mean()) for m in metrics} for a in evals}
    # ---- registered decision, own bootstrap
    rng = np.random.default_rng(0x11C2026)
    sc = scores(evals, "ep_net_chem")
    reps = boot(sc, rng)
    tests, pv = {}, {}
    for c in ("random", "frozen", "wait_only"):
        d = reps["trained"] - reps[c]
        lo, hi = np.percentile(d, [2.5, 97.5])
        pv[c] = float((1 + np.sum(d - MARGIN <= 0)) / (N_BOOT + 1))
        tests[c] = {"delta": float(sc["trained"].mean() - sc[c].mean()), "ci95": [float(lo), float(hi)],
                    "p_one_sided_vs_margin": pv[c], "p_one_sided_vs_zero": float((1 + np.sum(d <= 0)) / (N_BOOT + 1))}
    ph = holm(pv)
    for c in tests:
        tests[c]["p_holm"] = ph[c]
        tests[c]["pass"] = bool(ph[c] < ALPHA and tests[c]["ci95"][0] - MARGIN > 0)
    per_seed = (sc["trained"].mean(axis=1) - sc["random"].mean()).tolist()
    res["decision_own_bootstrap"] = {"tests": tests, "per_seed_delta_vs_random": per_seed,
                                     "positive_seeds": int(sum(x > 0 for x in per_seed)),
                                     "verdict": "PASS" if all(t["pass"] for t in tests.values())
                                     and sum(x > 0 for x in per_seed) >= 4 else "FAIL"}
    # ---- robustness: seeds as the unit (t interval over the 5 trained seed means vs each control's grand mean)
    from math import sqrt
    t975_4 = 2.7764451051977987
    sm = sc["trained"].mean(axis=1)
    rob = {}
    for c in ("random", "frozen", "wait_only"):
        dd = sm - sc[c].mean()
        rob[c] = {"seed_t95": [float(dd.mean() - t975_4 * dd.std(ddof=1) / sqrt(len(dd))),
                               float(dd.mean() + t975_4 * dd.std(ddof=1) / sqrt(len(dd)))],
                  "min_seed_delta": float(dd.min()),
                  "frac_worlds_trained_seedmean_gt_control_seedmean": float(np.mean(sc["trained"].mean(0) >
                                                                                     sc[c].mean(0)))}
    res["robustness_ep_net_chem"] = rob
    # ---- survival (reported, not gating) + the dropped L1-A2 test (ii) margin 10 vs WAIT-only
    sl = scores(evals, "ep_len")
    rs = boot(sl, np.random.default_rng(0x11C2027))
    surv = {}
    for c in ("random", "frozen", "wait_only"):
        d = rs["trained"] - rs[c]
        surv[c] = {"delta": float(sl["trained"].mean() - sl[c].mean()), "ci95": [float(x) for x in
                                                                              np.percentile(d, [2.5, 97.5])]}
    surv["test_ii_wait_only_margin10_pass"] = bool(surv["wait_only"]["ci95"][0] - 10 > 0)
    res["survival"] = surv
    # ---- gaming / attribution diagnostics (trained arm, agent-episode level)
    tr = evals["trained"]
    cat = lambda k: np.concatenate([ev[k].astype(np.float64).ravel() for ev in tr])
    net, gain, loss, rev, ok = cat("ep_net_chem"), cat("ep_rx_gain"), cat("ep_rx_loss"), cat("ep_rx_reversals"), \
        cat("ep_rx_ok")
    lens, enet = cat("ep_len"), cat("ep_energy_net")
    res["trained_agent_episode"] = {
        "n": int(net.size), "net_chem_quantiles_5_25_50_75_95": [float(q) for q in np.percentile(net, [5, 25, 50, 75, 95])],
        "frac_net_gt0": float(np.mean(net > 0)), "frac_net_lt0": float(np.mean(net < 0)), "frac_net_eq0": float(np.mean(net == 0)),
        "frac_net_gt25": float(np.mean(net > 25)),
        "top10pct_share_of_total_net": float(np.sort(net)[::-1][: net.size // 10].sum() / net.sum()),
        "gain_over_abs_loss": float(gain.sum() / max(1.0, -loss.sum())),
        "reversals_per_successful_react": float(rev.sum() / max(1.0, ok.sum())),
        "corr_gain_abs_loss": float(np.corrcoef(gain, -loss)[0, 1]),
        "frac_alive_at_300": float(np.mean(lens > 300)), "frac_reach_horizon_512": float(np.mean(lens >= 512)),
        "mean_nonchem_energy_change": float(np.mean(enet - net + BASAL * lens)),   # = -(action costs) (+ other non-chem)
    }
    for a in evals:
        ah = np.sum([ev["action_hist"].sum(axis=0) for ev in evals[a]], axis=0).astype(np.float64)
        res.setdefault("action_frac", {})[a] = {ACTIONS[i]: round(float(ah[i] / ah.sum()), 4) for i in range(len(ah))}
        rc = np.sum([ev["ep_rx_counts"].sum(axis=(0, 1, 2)) for ev in evals[a]], axis=0)
        res.setdefault("rx_counts_by_index", {})[a] = [int(x) for x in rc]
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps({"arm_means_net_chem": {a: round(v["ep_net_chem"], 3) for a, v in res["arm_means"].items()},
                      "decision": res["decision_own_bootstrap"], "survival": res["survival"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
