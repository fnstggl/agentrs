"""Generate results/cam_rehab/C/REPORT.md from the raw-derived summaries (C0, C1, C2 summary.json files, which the
analysis scripts build from the per-seed raw result files). Narrative statements are computed from those numbers;
nothing is typed in by hand except fixed method descriptions and the stated decision rules."""
from __future__ import annotations

import json
import os

import ckit
from ckit import RESULTS

C0 = os.path.join(RESULTS, "CAM-REHAB-C0", "summary.json")
C1 = os.path.join(RESULTS, "CAM-REHAB-C1", "summary.json")
C2 = os.path.join(RESULTS, "CAM-REHAB-C2", "summary.json")
TASKS = ["markov", "recurring", "delayed", "silent_rare", "labworld", "sparse"]


METHODS = [
    "## Methods (fixed text; code in `cam_rehab/C/rehab_c/`, tests `tests/test_cam_rehab_c.py`)", "",
    "**Deliverable 1 — rehabilitated CAM (`rehab`)** = REHAB-A's faithful research copy (imported read-only) with",
    "REHAB-B's components (imported read-only) on every write path:",
    "- *unified operator* (`rehab_b.operator` via `rehab_b.adapter_a.Governor`, governed mode, extended in",
    "  `rehab_c.rehab.GovernorC`): one audited, hash-chained transaction per learning event over ALL learned state",
    "  (parameters, buffers, both AdamW optimisers, schedules, fast state, anchors, retention sets, CAM's promotion",
    "  manager, the LCL betting-test state that sets authority, every RNG — D-REHABB-1 — plus the analytic head, the",
    "  evidence trackers, the lineage registry and its promoted state, the raw-record archive); evaluation is a guarded",
    "  block with an empty write set (any write raises). Governed on seeds 0-4; seeds >= 5 ungoverned after the",
    "  registered bitwise equivalence check (table below).",
    "- *information-gated updates* (REHAB-B `gate_info`, tau = 1e-3 nats): per-decision LCL steps and matured updates",
    "  are applied only when the mean verified information of their targets (KL belief change of a Bayesian readout over",
    "  frozen reference features of the initial network; LCL value targets with a pending outcome in their n-step window",
    "  carry 0) reaches tau. Skipped per-decision steps do not stop the remaining steps of the decision.",
    "- *versioned float64 analytic head* (REHAB-B `VersionedAnalyticHead`, forgetting 1.0) on a hash-versioned frozen",
    "  snapshot of every module that determines CAM's fast-layer features phi; columns = verified progress",
    "  (FastBeliefState's target) and the fully verified discounted return G_t (no bootstrap). Persisted across warm",
    "  starts (CAM's FastBeliefState stays, reset at warm starts as in CAM). Re-versioned (new snapshot + exact",
    "  backfill from the raw archive) at granted promotions only if the held-out predictive log-likelihood on",
    "  validation episodes does not drop. Enabled (`rehab`): U = (2/3)(Q + P_verified + G_hat) (U keeps CAM's [0, 2]",
    "  range, so the maximal tilt at a given alpha is unchanged); disabled (`rehab_off`): maintained, not in U.",
    "- *lineage gate* (REHAB-B `LineageGate`, noise-aware): historical bests of verified-outcome log loss and world NLL",
    "  per retention set across the whole lineage, ADDED to CAM's per-run gate (unchanged); refusals roll back to the",
    "  last state promoted anywhere in the lineage, optimiser moments included.",
    "- *authority*: CAM's LCL rule and betting tests verbatim; alpha comes only from the ordinary betting test.",
    "",
    "**Tasks** (family label withheld; constant public label): `markov` (REHAB-A informative), `recurring` (silent",
    "regimes R0 R1 R0 R1, R1 reverses action effects), `delayed` (one-decision action delay, verification lag 4),",
    "`silent_rare` (60 episodes of exact-zero verified outcomes, then rare binary successes), `labworld` (CAM's own",
    "LabWorld, byte-identical copy, through CAM's contracts with LabVerifier-signed delayed count outcomes and its own",
    "mechanism change), `sparse` (live-like). 120 learning episodes (LabWorld 80 of 10 decisions), evaluations after",
    "every block on sealed episodes with common random numbers; matched episode streams and objective budgets.",
    "",
    "**Item 10 arms**: REX-CAM (`rehab_c.rex`, SYN-SIMPLE §7 at research scale, under CAM's betting authority; (iv) =",
    "readouts reset, (v) = archive deleted, (vi) = fresh process after a hard kill); `mech` / `mech_gated`",
    "(`rehab_c.mechagent`: RES-E MechLearner world model + particle-rollout scorer; VMWM itself is not implemented;",
    "mech = fixed authority 4 diagnostic, mech_gated = CAM's betting authority, identification bonus only in the",
    "experiment channel; operator-governed). kNN retrieval in every comparison.",
    "",
]


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def f(c, d=2, signed=True):
    if not c or c.get("mean") is None:
        return "—"
    s = "+" if signed else ""
    if c.get("lo") is None:
        return f"{c['mean']:{s}.{d}f} (n={c.get('n', 1)})"
    return f"{c['mean']:{s}.{d}f} [{c['lo']:{s}.{d}f}, {c['hi']:{s}.{d}f}] (n={c['n']})"


def sig(c):
    """'>0' / '<0' when the 95 % CI excludes 0, else 'n.s.'"""
    if not c or c.get("lo") is None:
        return "n/a"
    return ">0" if c["lo"] > 0 else "<0" if c["hi"] < 0 else "n.s."


def con(s1, task, key):
    return s1["contrasts"].get(task, {}).get(key)


def main():
    s0, s1, s2 = load(C0), load(C1), load(C2)
    L = ["# REHAB-C report: rehabilitated CAM, Stage F decision usefulness, simplified variants, warm-start drift",
         "",
         "Generated by `cam_rehab/C/scripts/make_report.py` from `results/cam_rehab/C/CAM-REHAB-C{0,1,2}/summary.json`",
         "(built by `analyze_c1.py` / `analyze_c2.py` / `c0_gate.py` from the per-seed raw result files). Every number is",
         "[EMP-ours] of a registered experiment (`experiments/CAM-REHAB-C*/manifest.json`, registry",
         "`experiments/CAM-REHAB-C/REGISTRY.jsonl`), research-copy scale (316 k trainable parameters vs 85.6 M live),",
         "controlled tasks + CAM's LabWorld, family label withheld from every learner, single team, not independently",
         "rerun. Intervals are 95 % t-intervals over seeds of paired differences (same sealed episodes). Nothing was",
         "deployed; live CAM was never imported, run or signalled; no authority was raised (all CAM-type arms act",
         "through CAM's unchanged betting test; `learned` = LCL's pi_L at full authority is a measurement only).", ""]
    if s1:
        L += narrative(s0, s1, s2)
    L += METHODS
    L += ["## C0 — VMWM Stage C0 gate (registered rule; RES-E MechLearner as the instrument)", ""]
    if s0:
        L += ["| task | sparse in-degree (seeds) | recurring versions (seeds) | PASS | switches / spawns per seed | truth |",
              "|---|---|---|---|---|---|"]
        truth = {"markov": "stationary", "recurring": "2 recurring regimes", "delayed": "stationary (hidden lagged action)",
                 "silent_rare": "stationary dynamics", "labworld": "one change (w -> -w), counts"}
        for t, v in s0.items():
            sw = ", ".join(f"{p['counts'].get('switch', 0)}/{p['counts'].get('spawn', 0)}" for p in v["per_seed"])
            L.append(f"| {t} | {v['sparse_seeds']}/3 | {v['recurring_seeds']}/3 | {v['PASS']} | {sw} | {truth.get(t, '')} |")
        L.append("")
    if s1:
        L += c1_tables(s1)
    if s2:
        L += c2_tables(s2)
    with open(os.path.join(RESULTS, "REPORT.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("REPORT.md written")


def narrative(s0, s1, s2):
    from report_text import NARRATIVE           # written after the results exist; computes its statements
    return NARRATIVE(s0, s1, s2, f, sig, con)


def c1_tables(s1):
    L = ["## C1 — Stage F arms, REX-CAM, mech: held-out normalised return after the last learning block", ""]
    for t in TASKS:
        A = s1["arms"].get(t)
        if not A:
            continue
        L += [f"### {t}", "", "| arm | n | executed (ordinary) | learned (full authority) | param_init | raw return "
              "executed / learned | success (ordinary) | alpha>0 share (learning) | parameter drift from init |",
              "|---|---:|---|---|---|---|---|---|---|"]
        for a in ["cam_frozen", "cam_live", "rehab_off", "rehab", "rehab_noretr", "retrieval", "rex", "mech", "mech_gated",
                  "rehab_ungov", "cam_live_a2rep"]:
            r = A.get(a)
            if not r:
                continue
            g = lambda p, k="norm_return": f(r[p][k]) if p in r else "—"   # noqa: E731
            rw = lambda p: f(r[p]["return"], 3) if p in r and "return" in r[p] else "—"   # noqa: E731
            L.append(f"| {a} | {r['n']} | {g('ordinary')} | {g('learned')} | {g('param_init')} | {rw('ordinary')} / "
                     f"{rw('learned')} | {g('ordinary', 'success')} | "
                     f"{f(r.get('alpha_pos_frac'), signed=False)} | {f(r.get('drift_total'), signed=False)} |")
        L += ["", "| paired contrast | Δ normalised return | Δ raw return | Δ success | Δ AUC (5 checkpoints) |",
              "|---|---|---|---|---|"]
        for k, c in s1["contrasts"].get(t, {}).items():
            L.append(f"| {c['label']} | {f(c)} | {f(c.get('return'), 3)} | {f(c['success'])} | {f(c['auc'])} |")
        L.append("")
    L += ["### Resources (mean per cell at the end of learning)", "",
          "| task | arm | trainable parameters | persistent bytes (all learned state counted) |", "|---|---|---:|---:|"]
    for t in ("markov", "labworld"):
        for a, r in sorted(s1["arms"].get(t, {}).items()):
            res = r.get("resources")
            if not res:
                continue
            tot = sum(v for k, v in res.items() if k.startswith("bytes_"))
            L.append(f"| {t} | {a} | {int(res.get('trainable_params', 0)):,} | {int(tot):,} |")
    L.append("")
    return L


def c2_tables(s2):
    L = ["## C2 — drift across warm starts (8 runs, 4 families cycled, family label withheld)", "",
         "| regime | arm | n | successive-increment cosine | diffusion ratio R | MSD exponent | across-warm-start "
         "displacement | U: cosine / R | capability slope (learned) | form |", "|---|---|---:|---|---|---|---|---|---|---|"]
    for regime, agg in s2["aggregate"].items():
        for arm in ("cam_live", "rehab"):
            a = agg.get(arm)
            if not a:
                continue
            L.append(f"| {regime} | {arm} | {a['n']} | {f(a['cos_mean'])} | {f(a['R'], signed=False)} | "
                     f"{f(a['msd_exponent'], signed=False)} | {f(a['displacement_sum'], signed=False)} | "
                     f"{f(a['U_cos_mean'])} / {f(a['U_R'], signed=False)} | {f(a['capability_slope_learned'], 3)} | "
                     f"{a.get('form', 'n/a')} |")
        if "rehab_over_cam_displacement" in agg:
            L.append(f"| {regime} | rehab / cam_live displacement ratio | | {f(agg['rehab_over_cam_displacement'], signed=False)} "
                     f"| U ratio {f(agg['rehab_over_cam_U_displacement'], signed=False)} | stops it: "
                     f"{agg['rehab_stops_it']} | | | | |")
    L.append("")
    return L


if __name__ == "__main__":
    main()
