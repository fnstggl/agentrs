#!/usr/bin/env python
"""Phase 3 (Gate 3) preregistration DRAFT: compute plan and PROVISIONAL power, from existing numbers only.

DRAFT - NOT REGISTERED. Nothing here builds a world, runs a learner or calls a verifier. Every constant is quoted
from a committed document, named beside it. The power figures are PROVISIONAL: WS-DX's Family A v1 / DISC_D3 v1-v2
calibrations and the Phase 2 pilot's held-out confidence intervals stand in for the Family A v2 / DISC_D3 v3 values
that WS-DX E2 and WS-STAT round 2 will provide (docs/PHASE3_PREREG_DRAFT.md, slots).

    cd crucible6
    taskset -c <lane> python experiments/discovery/phase3/estimate.py              # markdown tables
    taskset -c <lane> python experiments/discovery/phase3/estimate.py --json OUT   # also a JSON dump

Standard library only (no numpy, jax or crucible6 import); it reads one committed file,
experiments/discovery/phase2/results/summary_full.json.gz (Phase 2 development data).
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
    "episodes_per_world": 4,                      # every arm, CAM included (D6-103: > 1 for CAM; WS-STAT cell E = 4)
    "agents_per_world": 2,
    "ticks": 256,                                 # Family A horizon
    "claim_grid": (100_000, 300_000, 1_000_000, 3_000_000),   # K = 4 D3 claim checkpoints (WS-STAT round 2: K in {1, 4})
    "common_budget": 3_000_000,                   # B_common: every learning arm reaches it; contrasts stop here
    "familiar_worlds_per_type": 32,               # familiar (training-pool) and start-moved sets, E = 2
    "familiar_episodes": 2,
    "train_pool_worlds": 1024,
    "sealed_sets_per_type": 4,                    # fresh, test-novel, confirmation fresh, confirmation test-novel
}

# arm -> (budget in active transitions, cost key, learns?)
ARMS = {
    "random": (0, None, False),                   # evaluation-only control (no training run)
    "frozen": (0, None, False),                   # PPO-RNN at its seed's initialisation; evaluation-only
    "ppo": (10_000_000, "ppo", True),             # declared extension to 1e7 (cheap); contrasts at B_common only
    "cam": (3_000_000, "cam", True),              # CAM-baseline, adapter 6.0, as vendored
    "wm_dreamer": (3_000_000, "wm_dreamer", True),
    "ppo_icm": (10_000_000, "ppo_icm", True),     # declared extension to 1e7; contrasts at B_common only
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
# training only (no in-process evaluation in Phase 3). Reported as the optimistic alternative.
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
# 256 ticks = 49,152 decisions each -> 2.0 CPU-h / 0.442e6 = 4.5. Planning value (conservative).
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
# arms), smoke runs, tests and the build.
ALLOWANCE_CPUH = {"d1_d2_descriptive": 10.0, "smoke_tests_build": 10.0}
# Disk (PHASE2_PROTOCOL preamble: 334 MB per CAM checkpoint; DIAGNOSIS_PHASE2 8: PPO 3.2-3.9 MB). wm_dreamer and
# ppo_icm checkpoint sizes are not recorded in the committed documents: 10 MB assumed.
CKPT_GB = {"cam": 0.334, "ppo": 0.0039, "ppo_icm": 0.006, "wm_dreamer": 0.010}
DISK_FREE_GB, DISK_RESERVE_GB = 24.0, 15.0       # RESUME.md section 6 (about 24 GB free at D6-102; hard reserve)

# ----------------------------------------------------------------------------------------------------------------
# Verifier power, PROVISIONAL (Family A v1 / DISC_D3 v1-v2; DISCOVERY_PROTOCOL 8.4, 8.7, 8.9; STAT_C6SCI3 11.3).
# ----------------------------------------------------------------------------------------------------------------
# 8.4 model (5 seeds, heterogeneous worlds, seed multiplier lognormal(0, 0.25)), detection probability at 1x / 2x / 4x
# the margin, by chance base rate b and episodes per world.
POWER_84 = {  # (b, E) -> {W: (1x, 2x, 4x)}
    (0.01, 4): {32: (0.00, 0.66, 1.00), 64: (0.01, 0.92, 1.00), 128: (0.01, 0.99, 1.00)},
    (0.10, 4): {32: (0.00, 0.28, 0.99), 64: (0.00, 0.65, 1.00), 128: (0.00, 0.90, 1.00)},
    (0.01, 1): {32: (0.00, 0.18, 0.98), 64: (0.00, 0.50, 1.00), 128: (0.00, 0.84, 1.00)},
}
MDE80_A1 = 0.15            # 8.7: learners E 4, W 32, S 5, every type (3x margin)
P2X_E1 = {"A thermal": (0.37, 0.65), "A ignition": (0.23, 0.52), "A2 thermal": (0.60, 0.60), "A2 ignition": (0.67, 0.67)}
STAT_P4 = {"k2": (0.068, 0.108), "k4": (0.58, 0.63)}   # W 32, S 5, kappa 4 (seed heterogeneity), P(VERIFIED)
STAT_LFC_WORST = 0.028     # round 1: worst single-component least-favourable size (WAIT-only, heat types)
STAT_FULL_RULE_WORST = 0.014   # round 1: worst full-rule size at the boundary (P5, S 3)
MARGIN = 0.05              # levels.margin("D3")
EQ_MARGIN = 0.05           # draft equivalence margin for the primary contrast (one D3 margin)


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
def compute_plan(cam_cpuh_per_1e6: float = TRAIN_CPUH_PER_1E6["cam"], arms=None, cam_d3_episodes: int = 4,
                 claim_grid=None) -> dict:
    arms = dict(ARMS if arms is None else arms)
    grid = tuple(DESIGN["claim_grid"] if claim_grid is None else claim_grid)
    S = DESIGN["seeds"]
    K = len(grid)
    out = {"training": {}, "evaluation": {}, "scoring_expected": {}, "scoring_upper": {}, "other": {}}
    # training
    for arm, (budget, key, learns) in arms.items():
        if not learns:
            out["training"][arm] = 0.0
            continue
        rate = cam_cpuh_per_1e6 if key == "cam" else TRAIN_CPUH_PER_1E6[key]
        out["training"][arm] = S * budget / 1e6 * rate
    # frozen evaluation on familiar + start-moved (E 2) at the claim grid and the initial checkpoint
    fam_dec = 5 * DESIGN["familiar_worlds_per_type"] * 2 * DESIGN["familiar_episodes"] * 2 * DESIGN["ticks"]
    for arm, (budget, key, learns) in arms.items():
        n_ck = 1 + sum(1 for g in grid if g <= max(budget, 1)) + (1 if budget > DESIGN["common_budget"] else 0)
        n_ck = n_ck if learns else 1
        rate = CAM_EVAL_CPUH_PER_1E6_DEC if key == "cam" else FUSED_EVAL_CPUH_PER_1E6_DEC
        out["evaluation"][arm] = S * n_ck * fam_dec / 1e6 * rate
    # D3 scoring: expected (every claim fails reproducibility, as all 122 Phase 2 claims did) and upper bound (every
    # gating check computed at every claim checkpoint, plus one confirmation per type)
    cam_set = set_decisions(episodes=cam_d3_episodes) / 1e6
    fused_scale = set_decisions() / P2_FUSED_SET_DECISIONS
    for arm, (budget, key, learns) in arms.items():
        n_claim = K if learns else 1
        n_ext = 1 if budget > DESIGN["common_budget"] else 0          # the 1e7 extension: descriptive verdict
        if key == "cam":
            # per type: candidate fresh at each claim checkpoint + the initial weights (the frozen control, shared)
            exp_sets = (n_claim + 1)
            # upper: candidate fresh, novel, nuisance, ablation, knockout, role twin (6 sets) per claim checkpoint;
            # frozen initial weights on fresh, novel, nuisance (3, once); confirmation: 6 + 3 sets
            up_sets = 6 * n_claim + 3 + 9
            out["scoring_expected"][arm] = 5 * exp_sets * cam_set * CAM_D3_CPUH_PER_1E6_DEC
            out["scoring_upper"][arm] = 5 * up_sets * cam_set * CAM_D3_CPUH_PER_1E6_DEC
        else:
            per_fail = FUSED_D3_CPUH_PER_TYPE["fail"] * fused_scale
            per_pass = FUSED_D3_CPUH_PER_TYPE["pass"] * fused_scale
            if not learns:                                  # one verdict per type at the initial checkpoint
                out["scoring_expected"][arm] = 5 * per_fail
                out["scoring_upper"][arm] = 5 * per_pass
                continue
            out["scoring_expected"][arm] = 5 * (n_claim + 1 + n_ext) * per_fail
            out["scoring_upper"][arm] = 5 * ((n_claim + n_ext) * per_pass + per_fail + 2 * per_pass)
    # world generation: training pool at registration; sealed blocks after training
    gen_pool = DESIGN["train_pool_worlds"] * sum(GEN_CPU_S.values()) / 5 / 3600.0
    gen_sealed = DESIGN["sealed_sets_per_type"] * DESIGN["worlds_per_type"] * sum(GEN_CPU_S.values()) / 3600.0
    out["other"] = {"train_pool_generation": gen_pool, "sealed_generation": gen_sealed, **ALLOWANCE_CPUH}
    tot = lambda d: sum(d.values())                                         # noqa: E731
    out["totals"] = {"training": tot(out["training"]), "evaluation": tot(out["evaluation"]),
                     "scoring_expected": tot(out["scoring_expected"]), "scoring_upper": tot(out["scoring_upper"]),
                     "other": tot(out["other"])}
    out["totals"]["expected"] = (out["totals"]["training"] + out["totals"]["evaluation"]
                                 + out["totals"]["scoring_expected"] + out["totals"]["other"])
    out["totals"]["upper"] = (out["totals"]["training"] + out["totals"]["evaluation"]
                              + out["totals"]["scoring_upper"] + out["totals"]["other"])
    return out


def wall_clock(plan: dict, lane_cpus: int, arms=None, efficiency: float = 0.85) -> dict:
    """Phase A: CAM runs (2 CPUs each) in parallel, fused training on the remaining CPUs; Phase B: hashing, minting,
    then evaluation and scoring spread over the lane at the given parallel efficiency."""
    arms = dict(ARMS if arms is None else arms)
    S = DESIGN["seeds"]
    cam_budget = arms["cam"][0]
    cam_wall_run = cam_budget / 1e6 * TRAIN_WALL_H_PER_1E6["cam"]
    conc = max(1, min(S, lane_cpus // CPUS_PER_RUN["cam"]))
    waves = math.ceil(S / conc)
    cam_wall = waves * cam_wall_run
    left = lane_cpus - conc * CPUS_PER_RUN["cam"]
    fused_cpuh = sum(v for a, v in plan["training"].items() if a != "cam")
    fused_wall = fused_cpuh / left if left > 0 else 0.0
    train_wall = max(cam_wall, fused_wall) if left > 0 else cam_wall + fused_cpuh / lane_cpus
    post_exp = (plan["totals"]["evaluation"] + plan["totals"]["scoring_expected"]
                + plan["other"]["sealed_generation"]) / (lane_cpus * efficiency)
    post_up = (plan["totals"]["evaluation"] + plan["totals"]["scoring_upper"]
               + plan["other"]["sealed_generation"]) / (lane_cpus * efficiency)
    return {"lane_cpus": lane_cpus, "cam_concurrent_runs": conc, "cam_waves": waves, "cam_wall_h": cam_wall,
            "training_wall_h": train_wall, "post_training_wall_h_expected": post_exp,
            "post_training_wall_h_upper": post_up, "total_wall_h_expected": train_wall + post_exp,
            "total_wall_h_upper": train_wall + post_up}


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
    return out


# ----------------------------------------------------------------------------------------------------------------
# Provisional power
# ----------------------------------------------------------------------------------------------------------------
def contrast_precision(summary_path: Path = P2_SUMMARY, at: int = 1_000_000) -> dict:
    """Half-width of the CI95 of the PRIMARY contrast at the registered design, scaled from the Phase 2 pilot's
    held-out per-type 'caused' gain over each arm's own initial weights (16 worlds, 3 seeds, 4 episodes; hierarchical
    bootstrap). delta = gain(CAM) - gain(X); its half-width is taken as sqrt(hw_CAM^2 + hw_X^2) (independent seeds;
    the positive covariance of shared worlds is ignored: conservative). The AUC over 4 claim checkpoints is bounded by
    the single-checkpoint precision (perfect correlation across checkpoints: conservative). Scaling from S 3, W 16 to
    S 5, W 64: x sqrt(3/5) (seed-dominated, conservative) or x sqrt(16/64) (world-dominated)."""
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
    out = {"source": str(summary_path.relative_to(HERE.parent.parent.parent)), "checkpoint": at,
           "scaling": {"conservative": f_seed, "optimistic": f_world}, "pairs": {}}
    cam = "cam (adapter 5.0)"
    for x in ("ppo", "wm_dreamer", "ppo_icm"):
        rows = {}
        for t in TYPES:
            hw_d = math.sqrt(hw[cam][t]["hw95_p2"] ** 2 + hw[x][t]["hw95_p2"] ** 2)
            row = {"hw95_delta_p2": hw_d}
            for lab, f in (("conservative", f_seed), ("optimistic", f_world)):
                h = hw_d * f
                se = h / z975
                row[lab] = {"hw95": h, "mde80_superiority": (z975 + z80) * se,
                            "tost_power_at_zero": max(0.0, 2 * _phi((EQ_MARGIN - z95 * se) / se) - 1) if se > 0 else 1.0}
            rows[t] = row
        out["pairs"][f"cam-vs-{x}"] = rows
    out["per_arm_hw95_p2"] = hw
    return out


def multiplicity_bounds(alpha_claim: float, types: int = 5, checkpoints: int = 4) -> dict:
    """Per-learner family-wise error of a FALSE confirmed discovery under the per-type confirmation rule (draft
    section 5.3, option C): for each type, P(some false VERIFIED among K primary looks) <= K alpha (Bonferroni) and
    the confirmation on an independent block is false with probability <= alpha, so <= K alpha^2 per type and
    T K alpha^2 per learner. Holm over the T K claims instead tests each at alpha / (T K) at the first step."""
    per_type = min(1.0, checkpoints * alpha_claim) * alpha_claim
    return {"alpha_claim": alpha_claim, "per_type_bound": per_type,
            "per_learner_bound": min(1.0, types * per_type),
            "holm_first_step_alpha": 0.05 / (types * checkpoints)}


def report(out_json: Path | None = None) -> dict:
    plan = compute_plan()
    plan_packed = compute_plan(cam_cpuh_per_1e6=CAM_PACKED_CPUH_PER_1E6)
    arms_opt = dict(ARMS, **OPTIONAL_ARMS)
    plan_opt = compute_plan(arms=arms_opt)
    # Cumulative cut order, starting from the full draft (optional arm included): each step keeps the earlier cuts.
    steps = []
    a, kw, allow = dict(arms_opt), {}, 0.0
    steps.append(("0 full draft (optional reported arm included)", compute_plan(arms=a)["totals"]["expected"]))
    a.pop("wm_dreamer_p2hp")
    steps.append(("1 drop the reported arm wm_dreamer_p2hp", compute_plan(arms=a)["totals"]["expected"]))
    a["ppo_icm"] = (3_000_000, "ppo_icm", True)
    steps.append(("2 ppo_icm extension 1e7 -> 3e6 (PPO keeps 1e7)", compute_plan(arms=a)["totals"]["expected"]))
    allow -= ALLOWANCE_CPUH["d1_d2_descriptive"]
    steps.append(("3 drop descriptive D1/D2", compute_plan(arms=a)["totals"]["expected"] + allow))
    kw["cam_d3_episodes"] = 2
    steps.append(("4 CAM D3 episodes 4 -> 2 (needs a WS-STAT cell or ruling)",
                  compute_plan(arms=a, **kw)["totals"]["expected"] + allow))
    kw["claim_grid"] = (100_000, 1_000_000, 3_000_000)
    steps.append(("5 claim grid K 4 -> 3 (drop 3e5)", compute_plan(arms=a, **kw)["totals"]["expected"] + allow))
    a["cam"], a["wm_dreamer"] = (1_000_000, "cam", True), (1_000_000, "wm_dreamer", True)
    kw["claim_grid"] = (100_000, 300_000, 1_000_000)
    steps.append(("6 B_common 3e6 -> 1e6 (CAM, wm_dreamer to 1e6; grid 1e5, 3e5, 1e6; last resort)",
                  compute_plan(arms=a, **kw)["totals"]["expected"] + allow))
    cuts = {k: v for k, v in steps}
    lanes = {n: wall_clock(plan, n) for n in (10, 14, 22, 30)}
    res = {"status": "DRAFT - NOT REGISTERED; provisional; development numbers only",
           "design": DESIGN, "arms": {k: v[0] for k, v in ARMS.items()},
           "rates": {"cam_train_cpuh_per_1e6_planning": TRAIN_CPUH_PER_1E6["cam"],
                     "cam_train_cpuh_per_1e6_packed": CAM_PACKED_CPUH_PER_1E6,
                     "cam_eval_cpuh_per_1e6_decisions": CAM_EVAL_CPUH_PER_1E6_DEC,
                     "cam_d3_cpuh_per_1e6_decisions": CAM_D3_CPUH_PER_1E6_DEC,
                     "decisions_per_d3_set": set_decisions()},
           "plan": plan, "plan_cam_packed": plan_packed, "plan_with_optional": plan_opt,
           "cuts_cpuh": cuts, "wall_clock": lanes, "disk": disk_plan(),
           "power": {"d3_model_84": {f"b{b}_E{e}": v for (b, e), v in POWER_84.items()},
                     "mde80_A1_W32": MDE80_A1, "p_detect_2x_E1": P2X_E1, "stat_p4_W32": STAT_P4,
                     "contrast": contrast_precision(),
                     "multiplicity": {"nominal": multiplicity_bounds(0.05),
                                      "round1_lfc_worst": multiplicity_bounds(STAT_LFC_WORST),
                                      "round1_full_rule_worst": multiplicity_bounds(STAT_FULL_RULE_WORST)}}}
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def _md(res: dict) -> str:
    L = []
    p, pk = res["plan"], res["plan_cam_packed"]
    L.append("## Compute plan (CPU-h; DRAFT, development rates)\n")
    L.append("| component | arm | planning (CAM 17 CPU-h / 1e6) | CAM packed (11.1 / 1e6) |")
    L.append("|---|---|---|---|")
    for comp in ("training", "evaluation", "scoring_expected"):
        for arm in p[comp]:
            L.append(f"| {comp} | {arm} | {p[comp][arm]:.1f} | {pk[comp][arm]:.1f} |")
    for k, v in p["other"].items():
        L.append(f"| other | {k} | {v:.1f} | {v:.1f} |")
    t, tk = p["totals"], pk["totals"]
    L.append(f"| **total, expected** | | **{t['expected']:.0f}** | **{tk['expected']:.0f}** |")
    L.append(f"| total, upper bound (every claim fully checked + 5 confirmations per learner) | | {t['upper']:.0f} | "
             f"{tk['upper']:.0f} |")
    L.append(f"\nCAM D3 scoring upper bound alone: {p['scoring_upper']['cam']:.0f} CPU-h; "
             f"with the optional reported arm wm_dreamer_p2hp: {res['plan_with_optional']['totals']['expected']:.0f} "
             "CPU-h expected.\n")
    L.append("## Wall clock (planning rates; CAM 50 transitions/s per 2-CPU run)\n")
    L.append("| lane CPUs | CAM runs in parallel | CAM training wall (h) | training wall (h) | post-training, expected "
             "(h) | total expected (h) | total upper (h) |")
    L.append("|---|---|---|---|---|---|---|")
    for n, w in res["wall_clock"].items():
        L.append(f"| {n} | {w['cam_concurrent_runs']} | {w['cam_wall_h']:.1f} | {w['training_wall_h']:.1f} | "
                 f"{w['post_training_wall_h_expected']:.1f} | {w['total_wall_h_expected']:.1f} | "
                 f"{w['total_wall_h_upper']:.1f} |")
    L.append("\n## Cut order (cumulative; expected total CPU-h after each step; decided before registration)\n")
    for k, v in res["cuts_cpuh"].items():
        L.append(f"* {k}: {v:.0f}")
    d = res["disk"]
    L.append(f"\n## Disk\n\nKept checkpoints: " + ", ".join(f"{a} {v:.2f} GB" for a, v in d.items()
                                                             if a not in ("total_gb", "usable_gb"))
             + f"; total {d['total_gb']:.1f} GB against {d['usable_gb']:.0f} GB usable above the reserve.\n")
    L.append("## Provisional power (Family A v1 / DISC_D3 v1-v2 values; Phase 2 CIs)\n")
    L.append("D3 verdict, DISCOVERY_PROTOCOL 8.4 model (S 5, heterogeneous worlds), P(detect) at 1x / 2x / 4x margin:\n")
    for k, v in res["power"]["d3_model_84"].items():
        L.append(f"* {k}: " + "; ".join(f"W {w}: {a:.2f} / {b:.2f} / {c:.2f}" for w, (a, b, c) in v.items()))
    L.append("\nPrimary contrast (AUC of the gain over own initial weights), CI95 half-width and MDE80 at S 5, W 64, "
             "scaled from Phase 2 at 1e6 (conservative = seed-dominated scaling):\n")
    L.append("| contrast | type | hw95 conservative | MDE80 conservative | TOST power at 0 (margin 0.05), "
             "conservative | hw95 optimistic | MDE80 optimistic |")
    L.append("|---|---|---|---|---|---|---|")
    for pair, rows in res["power"]["contrast"]["pairs"].items():
        for t, r in rows.items():
            c, o = r["conservative"], r["optimistic"]
            L.append(f"| {pair} | {t} | {c['hw95']:.3f} | {c['mde80_superiority']:.3f} | "
                     f"{c['tost_power_at_zero']:.2f} | {o['hw95']:.3f} | {o['mde80_superiority']:.3f} |")
    L.append("\nPer-type confirmation rule, bound on a false confirmed discovery per learner (5 types, K 4):\n")
    for k, v in res["power"]["multiplicity"].items():
        L.append(f"* alpha per claim {v['alpha_claim']:.3f} ({k}): per type <= {v['per_type_bound']:.4f}, per learner "
                 f"<= {v['per_learner_bound']:.4f}; Holm first-step alpha {v['holm_first_step_alpha']:.4f}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", default=None, help="also write the full result as JSON to this path")
    a = ap.parse_args()
    res = report(Path(a.json) if a.json else None)
    print(_md(res))


if __name__ == "__main__":
    main()
