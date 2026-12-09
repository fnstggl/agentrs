#!/usr/bin/env python
"""Phase 3 (Gate 3) preregistration DRAFT: compute plan and PROVISIONAL power, from existing numbers only.

DRAFT - NOT REGISTERED. Nothing here builds a world, runs a learner or calls a verifier. Every constant is quoted
from a committed document, named beside it. The power figures are PROVISIONAL: WS-DX's calibrations (Family A v1, and
Family A v2 at 32 worlds with homogeneous seeds, DISCOVERY_PROTOCOL 8.10) and the Phase 2 pilot's held-out confidence
intervals (null-like variance: nobody learned) stand in for the values WS-STAT rounds 2 and 3 will provide
(docs/PHASE3_PREREG_DRAFT.md, slots).

    cd crucible6
    taskset -c <lane> python -I experiments/discovery/phase3/estimate.py              # markdown tables
    taskset -c <lane> python -I experiments/discovery/phase3/estimate.py --json OUT   # also a JSON dump

Standard library only (no numpy, jax or crucible6 import); it reads one committed file,
experiments/discovery/phase2/results/summary_full.json.gz (Phase 2 development data).

Revision 2 (after WS-REV's REV_PHASE3_DRAFT and the lead's D6-106 rulings): the confirmation is an independent
replication (fresh seeds re-trained to the claimed checkpoint), costed as a CONDITIONAL component spent only if a
discovery occurs; the cut order keeps the primary question intact; the analytic independence bound on confirmed false
discoveries is removed; the late-learning leniency of an AUC-only equivalence test is quantified.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2_SUMMARY = HERE.parent / "phase2" / "results" / "summary_full.json.gz"

TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")

# ----------------------------------------------------------------------------------------------------------------
# Registered-design parameters of the DRAFT (docs/PHASE3_PREREG_DRAFT.md sections 3-4).
# ----------------------------------------------------------------------------------------------------------------
DESIGN = {
    "seeds": 5,                                   # D6-103: >= 5 seeds per arm
    "worlds_per_type": 64,                        # D6-103: >= 64 worlds per type (D3 fresh block; also test-novel)
    "episodes_per_world": 4,                      # every arm, CAM included (lead ruling (e))
    "agents_per_world": 2,
    "ticks": 256,                                 # Family A horizon
    "claim_grid": (100_000, 300_000, 1_000_000, 3_000_000),   # K = 4 claim checkpoints (fixed; not a cut)
    "common_budget": 3_000_000,                   # B_common: every learning arm reaches it; contrasts stop here
    "familiar_worlds_per_type": 32,               # familiar (training-pool) and start-moved sets, E = 2
    "familiar_episodes": 2,
    "train_pool_worlds": 1024,
    "sealed_sets_per_type": 4,                    # fresh, test-novel, confirmation fresh, confirmation test-novel
}
# lambda: trapezoid on log10(n) over the claim grid, normalised to sum 1 (the primary estimator's weights)
_LOG = [math.log10(g) for g in DESIGN["claim_grid"]]
_W = [_LOG[i + 1] - _LOG[i] for i in range(len(_LOG) - 1)]
LAMBDA = tuple(x / sum(_W) for x in ([_W[0] / 2] + [(_W[i] + _W[i + 1]) / 2 for i in range(len(_W) - 1)]
                                     + [_W[-1] / 2]))

# arm -> (budget in active transitions, cost key, learns?)
ARMS = {
    "random": (0, None, False),                   # evaluation-only control (no training run)
    "frozen": (0, None, False),                   # PPO-RNN at its seed's initialisation; evaluation-only
    "ppo": (10_000_000, "ppo", True),             # declared extension to 1e7 (descriptive); contrasts at B_common
    "cam": (3_000_000, "cam", True),              # CAM-baseline, adapter 6.0, as vendored
    "wm_dreamer": (3_000_000, "wm_dreamer", True),
    "ppo_icm": (10_000_000, "ppo_icm", True),     # declared extension to 1e7 (descriptive); contrasts at B_common
}
OPTIONAL_ARMS = {"wm_dreamer_p2hp": (3_000_000, "wm_dreamer", True)}   # reported arm, cut first

# ----------------------------------------------------------------------------------------------------------------
# Measured costs (Phase 2 development pilot and WS-DX). Sources in comments.
# ----------------------------------------------------------------------------------------------------------------
# CPU-h per 1e6 ACTIVE real transitions per seed, training (PHASE2_PILOT.md section 6, "per 1e6 real transitions and
# seed": CAM 17 (adapter 5.0, 8 threads, in-process evaluation included, about 16% of its wall), PPO 0.25,
# wm_dreamer 1.06, ppo_icm 0.43 (1.29 CPU-h / 3 runs of 1e6)).
TRAIN_CPUH_PER_1E6 = {"cam": 17.0, "ppo": 0.25, "wm_dreamer": 1.06, "ppo_icm": 0.43}
# CAM adapter 6.0 as packed in the pilot (amendment C; PHASE2_PILOT section 5): about 50-55 active transitions/s per
# run on one physical core + its hyperthread (torch threads 2) -> at most 2 CPU x 1e6 / 50 s = 11.1 CPU-h per 1e6,
# training only (Phase 3 has no in-process evaluation). Valid only once cam60's measured cost confirms it.
CAM_PACKED_CPUH_PER_1E6 = 2.0 * 1e6 / 50.0 / 3600.0
CAM_TRANSITIONS_PER_S = 50.0                      # per run, 2 logical CPUs (cam60 packing)
# Wall-clock hours per 1e6 per run (PHASE2_PILOT section 6: PPO 0.10, wm_dreamer 0.41; ppo_icm 0.50 h / 3 runs).
TRAIN_WALL_H_PER_1E6 = {"cam": 1e6 / CAM_TRANSITIONS_PER_S / 3600.0, "ppo": 0.10, "wm_dreamer": 0.41,
                        "ppo_icm": 0.167}
CPUS_PER_RUN = {"cam": 2, "ppo": 3, "wm_dreamer": 3, "ppo_icm": 3}    # CPU-h / wall-h in the pilot, rounded up

# Object-path (CAM) decision costs, CPU-h per 1e6 agent-decisions (decisions = worlds x episodes x agents x ticks).
# Frozen evaluation: cam60, 245,760 decisions in about 12 min on 2 threads (PHASE2_PILOT section 5) -> 1.63.
CAM_EVAL_CPUH_PER_1E6_DEC = 12.0 / 60.0 * 2.0 / 0.24576
# D3 scoring on the object path (verifier overhead included): Phase 2 "CAM D3 on the object path about 40 min per
# type on 3 CPUs" (PHASE2_PILOT section 6) for about 9 rollout sets of 3 seeds x 32 worlds x 1 episode x 2 agents x
# 256 ticks = 49,152 decisions each -> 2.0 CPU-h / 0.442e6 = 4.5. Planning value (conservative). The separate learner
# process required for verification (ruling O2) is assumed not to change it (to be measured by the build).
CAM_D3_CPUH_PER_1E6_DEC = (40.0 / 60.0 * 3.0) / (9 * 49_152 / 1e6)
# Fused D3 scoring (DISCOVERY_PROTOCOL section 11: 2 logical CPUs, 32 worlds, full=False: about 1 min per type when
# reproducibility fails, 3-5 min when it passes), scaled by the decisions per rollout set (Phase 2: 3 seeds x 32 x 4).
FUSED_D3_CPUH_PER_TYPE = {"fail": 1.0 / 60.0 * 2.0, "pass": 5.0 / 60.0 * 2.0}
P2_FUSED_SET_DECISIONS = 3 * 32 * 4 * 2 * 256
# Fused frozen evaluation: 10-36 s per checkpoint for 245,760 decisions on 2 CPUs (PHASE2_PILOT section 6).
FUSED_EVAL_CPUH_PER_1E6_DEC = 36.0 * 2.0 / 3600.0 / 0.24576
# World generation: Family A v2 heat types about 8 CPU-s per world (STAT_C6SCI3_A2.md B9); other types assumed 1 s.
GEN_CPU_S = {"thermal": 8.0, "ignition": 8.0, "intake": 1.0, "mixing": 1.0, "catalysis": 1.0}
# Allowances (not measured): descriptive D1 / D2 (Phase 2: the slowest scoring part, about 4.3 h on 4 CPUs for two
# arms), smoke runs, tests and the build (now including the verification learner process and its tests).
ALLOWANCE_CPUH = {"d1_d2_descriptive": 10.0, "smoke_tests_build": 15.0}
# Disk (PHASE2_PROTOCOL preamble: 334 MB per CAM checkpoint; DIAGNOSIS_PHASE2 8: PPO 3.2-3.9 MB). wm_dreamer and
# ppo_icm checkpoint sizes are not recorded in the committed documents: 10 MB assumed.
CKPT_GB = {"cam": 0.334, "ppo": 0.0039, "ppo_icm": 0.006, "wm_dreamer": 0.010}
DISK_FREE_GB, DISK_RESERVE_GB = 24.0, 15.0       # RESUME.md section 6 (about 24 GB free at D6-102; hard reserve)

# ----------------------------------------------------------------------------------------------------------------
# Verifier power, PROVISIONAL.
# ----------------------------------------------------------------------------------------------------------------
# DISCOVERY_PROTOCOL 8.4 model (Family A v1 setting; 5 seeds, heterogeneous worlds, seed multiplier lognormal(0, 0.25)),
# detection probability at 1x / 2x / 4x the margin, by chance base rate b and episodes per world.
POWER_84 = {  # (b, E) -> {W: (1x, 2x, 4x)}
    (0.01, 4): {32: (0.00, 0.66, 1.00), 64: (0.01, 0.92, 1.00), 128: (0.01, 0.99, 1.00)},
    (0.10, 4): {32: (0.00, 0.28, 0.99), 64: (0.00, 0.65, 1.00), 128: (0.00, 0.90, 1.00)},
    (0.01, 1): {32: (0.00, 0.18, 0.98), 64: (0.00, 0.50, 1.00), 128: (0.00, 0.84, 1.00)},
}
# DISCOVERY_PROTOCOL 8.10 (WS-DX E2, DISC_D3 v3 on Family A v2, 4 world sets of 32 per type, 5 homogeneous seeds,
# E 4): MDE80 0.15 for every type; detection at 2x margin by type; FPR 0/220 [0, 0.017].
E2_V3_A2 = {"mde80_W32_homogeneous": 0.15,
            "p_detect_2x": {"intake": 0.66, "thermal": 0.67, "ignition": 0.71, "mixing": 0.74, "catalysis": 0.76},
            "fpr": "0/220 [0, 0.017]"}
STAT_P4 = {"k2": (0.068, 0.108), "k4": (0.58, 0.63)}   # W 32, S 5, kappa 4 (seed heterogeneity), P(VERIFIED)
MARGIN = 0.05              # levels.margin("D3")
EQ_MARGIN = 0.05           # equivalence margin of the primary contrast (caused-rate gain units)


def _z(p: float) -> float:
    """Standard normal quantile (Acklam's rational approximation; |error| < 1.2e-9)."""
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    lo = 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > 1 - lo:
        return -_z(1 - p)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def set_decisions(seeds=DESIGN["seeds"], worlds=DESIGN["worlds_per_type"], episodes=DESIGN["episodes_per_world"]):
    return seeds * worlds * episodes * DESIGN["agents_per_world"] * DESIGN["ticks"]


# ----------------------------------------------------------------------------------------------------------------
# Compute plan
# ----------------------------------------------------------------------------------------------------------------
def compute_plan(cam_cpuh_per_1e6: float = TRAIN_CPUH_PER_1E6["cam"], arms=None, d1d2: bool = True) -> dict:
    arms = dict(ARMS if arms is None else arms)
    grid = DESIGN["claim_grid"]
    S, K, B = DESIGN["seeds"], len(DESIGN["claim_grid"]), DESIGN["common_budget"]
    out = {"training": {}, "evaluation": {}, "scoring_expected": {}, "scoring_upper": {},
           "confirmation_conditional": {}, "other": {}}
    cam_set = set_decisions() / 1e6
    fused_scale = set_decisions() / P2_FUSED_SET_DECISIONS
    per_fail = FUSED_D3_CPUH_PER_TYPE["fail"] * fused_scale
    per_pass = FUSED_D3_CPUH_PER_TYPE["pass"] * fused_scale

    def train_rate(key):
        return cam_cpuh_per_1e6 if key == "cam" else TRAIN_CPUH_PER_1E6[key]

    fam_dec = 5 * DESIGN["familiar_worlds_per_type"] * 2 * DESIGN["familiar_episodes"] * 2 * DESIGN["ticks"]
    for arm, (budget, key, learns) in arms.items():
        ext = 1 if budget > B else 0                                  # the 1e7 extension (descriptive)
        # training
        out["training"][arm] = S * budget / 1e6 * train_rate(key) if learns else 0.0
        # frozen evaluation on familiar + start-moved (E 2) at g0 and the claim grid (+ the extension)
        n_ck = (1 + K + ext) if learns else 1
        rate = CAM_EVAL_CPUH_PER_1E6_DEC if key == "cam" else FUSED_EVAL_CPUH_PER_1E6_DEC
        out["evaluation"][arm] = S * n_ck * fam_dec / 1e6 * rate
        # D3 scoring on the primary blocks: expected = every claim fails reproducibility (as all 122 Phase 2 claims
        # did); upper = every gating check at every claim checkpoint
        if key == "cam":
            out["scoring_expected"][arm] = 5 * (K + 1) * cam_set * CAM_D3_CPUH_PER_1E6_DEC
            # candidate fresh, novel, nuisance, ablation, knockout, role twin (6 sets) per claim checkpoint; the
            # initial weights on fresh, novel, nuisance (3, once: the cached frozen-control tables)
            out["scoring_upper"][arm] = 5 * (6 * K + 3) * cam_set * CAM_D3_CPUH_PER_1E6_DEC
        elif not learns:                                              # one verdict per type at g0
            out["scoring_expected"][arm] = 5 * per_fail
            out["scoring_upper"][arm] = 5 * per_pass
        else:
            out["scoring_expected"][arm] = 5 * (K + 1 + ext) * per_fail
            out["scoring_upper"][arm] = 5 * ((K + ext) * per_pass + per_fail)
        # CONDITIONAL confirmation (lead ruling D6-106 item 1): only if a discovery occurs. Worst case: the arm is
        # re-trained from scratch with 5 fresh seeds to B_common and every type is confirmed on F'_t / N'_t
        # (candidate 6 sets + the fresh seeds' initial weights 3 sets per type). Non-learning arms (trip-wire):
        # fresh-seed verification only.
        if key == "cam":
            out["confirmation_conditional"][arm] = (S * B / 1e6 * train_rate(key)
                                                    + 5 * 9 * cam_set * CAM_D3_CPUH_PER_1E6_DEC)
        elif learns:
            out["confirmation_conditional"][arm] = S * B / 1e6 * train_rate(key) + 5 * 2 * per_pass
        else:
            out["confirmation_conditional"][arm] = 5 * per_pass
    gen_pool = DESIGN["train_pool_worlds"] * sum(GEN_CPU_S.values()) / 5 / 3600.0
    gen_sealed = DESIGN["sealed_sets_per_type"] * DESIGN["worlds_per_type"] * sum(GEN_CPU_S.values()) / 3600.0
    allow = dict(ALLOWANCE_CPUH)
    if not d1d2:
        allow["d1_d2_descriptive"] = 0.0
    out["other"] = {"train_pool_generation": gen_pool, "sealed_generation": gen_sealed, **allow}
    tot = lambda d: sum(d.values())                                         # noqa: E731
    t = {k: tot(out[k]) for k in ("training", "evaluation", "scoring_expected", "scoring_upper",
                                  "confirmation_conditional", "other")}
    t["expected_no_discovery"] = t["training"] + t["evaluation"] + t["scoring_expected"] + t["other"]
    t["upper_primary"] = t["training"] + t["evaluation"] + t["scoring_upper"] + t["other"]
    t["upper_with_confirmation"] = t["upper_primary"] + t["confirmation_conditional"]
    t["cam_confirmation_worst"] = out["confirmation_conditional"].get("cam", 0.0)
    out["totals"] = t
    return out


def wall_clock(plan: dict, lane_cpus: int, arms=None, efficiency: float = 0.85) -> dict:
    """Phase A: CAM runs (2 CPUs each) in parallel, fused training on the remaining CPUs; Phase B: hashing, minting,
    then evaluation and scoring spread over the lane at the given parallel efficiency. Phase C (conditional): the
    fresh-seed confirmation re-training (CAM again on the critical path) and its scoring."""
    arms = dict(ARMS if arms is None else arms)
    S = DESIGN["seeds"]
    cam_wall_run = arms["cam"][0] / 1e6 * TRAIN_WALL_H_PER_1E6["cam"]
    conc = max(1, min(S, lane_cpus // CPUS_PER_RUN["cam"]))
    cam_wall = math.ceil(S / conc) * cam_wall_run
    left = lane_cpus - conc * CPUS_PER_RUN["cam"]
    fused_cpuh = sum(v for a, v in plan["training"].items() if a != "cam")
    fused_wall = fused_cpuh / left if left > 0 else 0.0
    train_wall = max(cam_wall, fused_wall) if left > 0 else cam_wall + fused_cpuh / lane_cpus
    sealed = plan["other"]["sealed_generation"]
    post_exp = (plan["totals"]["evaluation"] + plan["totals"]["scoring_expected"] + sealed) / (lane_cpus * efficiency)
    post_up = (plan["totals"]["evaluation"] + plan["totals"]["scoring_upper"] + sealed) / (lane_cpus * efficiency)
    # conditional confirmation, worst case: CAM re-trained to B_common (the same critical path as phase A; fused
    # re-training fits beside it), then every type's confirmation scored
    cam_conf_score = 5 * 9 * set_decisions() / 1e6 * CAM_D3_CPUH_PER_1E6_DEC
    fused_conf = sum(v for a, v in plan["confirmation_conditional"].items() if a != "cam")
    conf_wall = (DESIGN["common_budget"] / 1e6 * TRAIN_WALL_H_PER_1E6["cam"] * math.ceil(S / conc)
                 + (cam_conf_score + fused_conf) / (lane_cpus * efficiency))
    return {"lane_cpus": lane_cpus, "cam_concurrent_runs": conc, "cam_wall_h": cam_wall,
            "training_wall_h": train_wall, "post_training_wall_h_expected": post_exp,
            "post_training_wall_h_upper": post_up, "total_wall_h_expected": train_wall + post_exp,
            "total_wall_h_upper_primary": train_wall + post_up,
            "confirmation_wall_h_worst": conf_wall}


def disk_plan(arms=None) -> dict:
    arms = dict(ARMS if arms is None else arms)
    S = DESIGN["seeds"]
    out = {}
    for arm, (budget, key, learns) in arms.items():
        if not learns:
            continue
        n_keep = len(DESIGN["claim_grid"]) + 1 + (1 if budget > DESIGN["common_budget"] else 0)
        if key != "cam":
            n_keep += 4                                                   # 1e3, 3e3, 1e4, 3e4 (descriptive)
        out[arm] = S * n_keep * CKPT_GB[key]
    out["total_gb"] = sum(out.values())
    out["usable_gb"] = DISK_FREE_GB - DISK_RESERVE_GB
    out["cam_confirmation_worst_gb"] = S * (len(DESIGN["claim_grid"]) + 1) * CKPT_GB["cam"]
    return out


# ----------------------------------------------------------------------------------------------------------------
# Provisional precision of the primary contrast and of the NO DIFFERENT rule
# ----------------------------------------------------------------------------------------------------------------
def contrast_precision(summary_path: Path = P2_SUMMARY, at: int = 1_000_000) -> dict:
    """Half-width of the CI95 of a CAM-vs-X gain contrast at ONE checkpoint, at the registered design, scaled from the
    Phase 2 pilot's held-out per-type 'caused' gain over each arm's own initial weights (16 worlds, 3 seeds, 4
    episodes; hierarchical bootstrap). hw(delta) = sqrt(hw_CAM^2 + hw_X^2) (independent seeds; the positive
    covariance of shared worlds is ignored: conservative). Scaling from S 3, W 16 to S 5, W 64: x sqrt(3/5)
    (seed-dominated, conservative) or x sqrt(16/64) (world-dominated). NULL-LIKE variance (nobody learned in Phase 2):
    optimistic for any scenario with learning and seed heterogeneity (WS-REV; WS-STAT round 3).

    NO DIFFERENT needs the AUC TOST AND a TOST at every claim checkpoint (lead ruling D6-106 item 2). With the AUC's
    half-width taken equal to one checkpoint's (perfect correlation; conservative for the AUC), P(NO DIFFERENT at a
    true delta of 0) lies between p^K (independent checkpoint estimates) and p (perfectly correlated), p = one
    checkpoint's TOST power. The late-only leniency: a difference d present only at B_common enters the AUC as
    lambda_K d, so the AUC TOST alone passes d up to (margin - hw90) / lambda_K; the checkpoint TOST at B_common caps it
    at margin - hw90."""
    s = json.loads(gzip.open(summary_path).read())
    comp = s["comparisons"]
    arms = {"cam (adapter 5.0)": f"cam@{at}", "ppo": f"ppo@{at}", "wm_dreamer": f"wm_dreamer@{at}",
            "ppo_icm": f"ppo_icm@{at}"}
    hw = {}
    for name, key in arms.items():
        held = comp[key]["heldout"]
        hw[name] = {}
        for t in TYPES:
            c = held[f"caused/{t}"]
            lo, hi = c["vs_init_paired"]["ci95"]
            hw[name][t] = {"hw95_p2": (hi - lo) / 2.0, "n_seeds": c["n_seeds"], "n_worlds": c["n_worlds"],
                           "gain_p2": c["vs_init_paired"]["delta"]}
    f_seed, f_world = math.sqrt(3 / 5), math.sqrt(16 / 64)
    z975, z95, z80 = _z(0.975), _z(0.95), _z(0.80)
    K = len(DESIGN["claim_grid"])
    out = {"source": str(summary_path.relative_to(HERE.parent.parent.parent)), "checkpoint": at,
           "scaling": {"conservative": f_seed, "optimistic": f_world}, "lambda": LAMBDA, "pairs": {}}
    cam = "cam (adapter 5.0)"
    for x in ("ppo", "wm_dreamer", "ppo_icm"):
        rows = {}
        for t in TYPES:
            hw_d = math.sqrt(hw[cam][t]["hw95_p2"] ** 2 + hw[x][t]["hw95_p2"] ** 2)
            row = {"hw95_delta_p2": hw_d}
            for lab, f in (("conservative", f_seed), ("optimistic", f_world)):
                h = hw_d * f
                se = h / z975
                hw90 = z95 * se
                p1 = max(0.0, 2 * _phi((EQ_MARGIN - hw90) / se) - 1) if se > 0 else 1.0
                row[lab] = {"hw95": h, "mde80_superiority": (z975 + z80) * se,
                            "tost_power_one_checkpoint": p1,
                            "p_no_different_at_zero": (p1 ** K, p1),
                            "late_only_d_max_auc_tost_alone": max(0.0, (EQ_MARGIN - hw90) / LAMBDA[-1]),
                            "late_only_d_max_with_checkpoint_tost": max(0.0, EQ_MARGIN - hw90)}
            rows[t] = row
        out["pairs"][f"cam-vs-{x}"] = rows
    out["per_arm_hw95_p2"] = hw
    return out


def report(out_json: Path | None = None) -> dict:
    plan = compute_plan()
    plan_packed = compute_plan(cam_cpuh_per_1e6=CAM_PACKED_CPUH_PER_1E6)
    arms_opt = dict(ARMS, **OPTIONAL_ARMS)
    # Allowed cuts only (lead ruling D6-106 item 3), cumulative, starting from the full draft. None touches the
    # primary question. If compute is still short after step 4, Phase 3 is delayed, not cut.
    steps = []
    a = dict(arms_opt)
    steps.append(("0 full draft (optional reported arm included)", compute_plan(arms=a)))
    a.pop("wm_dreamer_p2hp")
    steps.append(("1 drop the optional tuned arm wm_dreamer_p2hp", compute_plan(arms=a)))
    a["ppo"], a["ppo_icm"] = (3_000_000, "ppo", True), (3_000_000, "ppo_icm", True)
    steps.append(("2 drop the PPO and ppo_icm extensions beyond 3e6", compute_plan(arms=a)))
    steps.append(("3 drop the descriptive D1/D2", compute_plan(arms=a, d1d2=False)))
    steps.append(("4 plan CAM at the packed rate (only once cam60's measured cost validates it)",
                  compute_plan(arms=a, d1d2=False, cam_cpuh_per_1e6=CAM_PACKED_CPUH_PER_1E6)))
    cuts = {k: {"expected_no_discovery": p["totals"]["expected_no_discovery"],
                "upper_with_confirmation": p["totals"]["upper_with_confirmation"]} for k, p in steps}
    lanes = {n: wall_clock(plan, n) for n in (10, 14, 22, 30)}
    res = {"status": "DRAFT - NOT REGISTERED; provisional; development numbers only; revision 2 (D6-106)",
           "design": DESIGN, "lambda": LAMBDA, "arms": {k: v[0] for k, v in ARMS.items()},
           "rates": {"cam_train_cpuh_per_1e6_planning": TRAIN_CPUH_PER_1E6["cam"],
                     "cam_train_cpuh_per_1e6_packed": CAM_PACKED_CPUH_PER_1E6,
                     "cam_eval_cpuh_per_1e6_decisions": CAM_EVAL_CPUH_PER_1E6_DEC,
                     "cam_d3_cpuh_per_1e6_decisions": CAM_D3_CPUH_PER_1E6_DEC,
                     "decisions_per_d3_set": set_decisions()},
           "plan": plan, "plan_cam_packed": plan_packed, "plan_with_optional": compute_plan(arms=arms_opt),
           "allowed_cuts": cuts, "wall_clock": lanes, "disk": disk_plan(),
           "power": {"d3_model_84_A1": {f"b{b}_E{e}": v for (b, e), v in POWER_84.items()},
                     "d3_v3_A2_E2": E2_V3_A2, "stat_p4_W32": STAT_P4,
                     "contrast": contrast_precision()}}
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def _md(res: dict) -> str:
    L = []
    p, pk = res["plan"], res["plan_cam_packed"]
    L.append("## Compute plan (CPU-h; DRAFT, development rates)\n")
    L.append("| component | arm | planning (CAM 17 CPU-h / 1e6) | CAM packed (11.1 / 1e6) |")
    L.append("|---|---|---|---|")
    for comp in ("training", "evaluation", "scoring_expected", "confirmation_conditional"):
        for arm in p[comp]:
            L.append(f"| {comp} | {arm} | {p[comp][arm]:.1f} | {pk[comp][arm]:.1f} |")
    for k, v in p["other"].items():
        L.append(f"| other | {k} | {v:.1f} | {v:.1f} |")
    t, tk = p["totals"], pk["totals"]
    L.append(f"| **total, expected (no discovery, so no confirmation)** | | **{t['expected_no_discovery']:.0f}** | "
             f"**{tk['expected_no_discovery']:.0f}** |")
    L.append(f"| upper bound, primary (every check at every claim checkpoint) | | {t['upper_primary']:.0f} | "
             f"{tk['upper_primary']:.0f} |")
    L.append(f"| conditional confirmation, worst case (every learning arm re-trained with 5 fresh seeds to 3e6, every "
             f"type confirmed) | | +{t['confirmation_conditional']:.0f} | +{tk['confirmation_conditional']:.0f} |")
    L.append(f"| of which CAM | | +{t['cam_confirmation_worst']:.0f} | +{tk['cam_confirmation_worst']:.0f} |")
    L.append(f"| upper bound with confirmation | | {t['upper_with_confirmation']:.0f} | "
             f"{tk['upper_with_confirmation']:.0f} |")
    L.append(f"\nWith the optional reported arm wm_dreamer_p2hp: "
             f"{res['plan_with_optional']['totals']['expected_no_discovery']:.0f} CPU-h expected.\n")
    L.append("## Wall clock (planning rates; CAM 50 transitions/s per 2-CPU run)\n")
    L.append("| lane CPUs | CAM runs in parallel | training wall (h) | post-training, expected (h) | total expected (h) "
             "| total upper, primary (h) | conditional confirmation, worst (h) |")
    L.append("|---|---|---|---|---|---|---|")
    for n, w in res["wall_clock"].items():
        L.append(f"| {n} | {w['cam_concurrent_runs']} | {w['training_wall_h']:.1f} | "
                 f"{w['post_training_wall_h_expected']:.1f} | {w['total_wall_h_expected']:.1f} | "
                 f"{w['total_wall_h_upper_primary']:.1f} | +{w['confirmation_wall_h_worst']:.1f} |")
    L.append("\n## Allowed cuts (cumulative; none touches the primary question; then delay, never cut)\n")
    L.append("| step | expected (no discovery) | upper with confirmation |")
    L.append("|---|---|---|")
    for k, v in res["allowed_cuts"].items():
        L.append(f"| {k} | {v['expected_no_discovery']:.0f} | {v['upper_with_confirmation']:.0f} |")
    d = res["disk"]
    L.append("\n## Disk\n\nKept checkpoints: " + ", ".join(
        f"{a} {v:.2f} GB" for a, v in d.items() if a not in ("total_gb", "usable_gb", "cam_confirmation_worst_gb"))
        + f"; total {d['total_gb']:.1f} GB against {d['usable_gb']:.0f} GB usable above the reserve; a CAM "
        f"confirmation re-training adds up to {d['cam_confirmation_worst_gb']:.1f} GB.\n")
    L.append("## Provisional power\n")
    e2 = res["power"]["d3_v3_A2_E2"]
    L.append(f"D3 verdict, DISC_D3 v3 on Family A v2 (DISCOVERY_PROTOCOL 8.10; W 32, S 5 homogeneous, E 4): MDE80 "
             f"{e2['mde80_W32_homogeneous']}; P(detect) at 2x margin " +
             ", ".join(f"{k} {v:.2f}" for k, v in e2["p_detect_2x"].items()) + f"; FPR {e2['fpr']}.\n")
    L.append("D3 verdict, DISCOVERY_PROTOCOL 8.4 model (A v1 setting; S 5, heterogeneous worlds), P(detect) at 1x / 2x "
             "/ 4x margin:\n")
    for k, v in res["power"]["d3_model_84_A1"].items():
        L.append(f"* {k}: " + "; ".join(f"W {w}: {a:.2f} / {b:.2f} / {c:.2f}" for w, (a, b, c) in v.items()))
    L.append("\nPrimary contrast, one checkpoint, scaled from Phase 2 at 1e6 (null-like variance), S 5, W 64 "
             "(conservative = seed-dominated scaling). P(NO DIFFERENT | delta 0) is the range [p^4, p] of the "
             "AUC-plus-checkpoint rule; late-only d_max = the largest difference present only at 3e6 that passes:\n")
    L.append("| contrast | type | hw95 cons. | MDE80 cons. | TOST power, one checkpoint, cons. | P(NO DIFFERENT), cons. "
             "| late-only d_max, AUC TOST alone, cons. / opt. | late-only d_max, with checkpoint TOSTs, cons. / opt. |")
    L.append("|---|---|---|---|---|---|---|---|")
    for pair, rows in res["power"]["contrast"]["pairs"].items():
        for t, r in rows.items():
            c, o = r["conservative"], r["optimistic"]
            lo, hi = c["p_no_different_at_zero"]
            L.append(f"| {pair} | {t} | {c['hw95']:.3f} | {c['mde80_superiority']:.3f} | "
                     f"{c['tost_power_one_checkpoint']:.2f} | {lo:.2f}-{hi:.2f} | "
                     f"{c['late_only_d_max_auc_tost_alone']:.3f} / {o['late_only_d_max_auc_tost_alone']:.3f} | "
                     f"{c['late_only_d_max_with_checkpoint_tost']:.3f} / "
                     f"{o['late_only_d_max_with_checkpoint_tost']:.3f} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", default=None, help="also write the full result as JSON to this path")
    a = ap.parse_args()
    res = report(Path(a.json) if a.json else None)
    print(_md(res))


if __name__ == "__main__":
    main()
