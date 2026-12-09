#!/usr/bin/env python
"""Phase 3 (Gate 3) preregistration DRAFT: compute plan and the exact properties of the seed-level tests, from
existing numbers only.

DRAFT - NOT REGISTERED. Nothing here builds a world, runs a learner or calls a verifier. Every measured constant is
quoted from a committed document, named beside it. Power and size figures are QUOTED from WS-STAT rounds 2-4
(STAT_C6SCI3_A2.md, STAT_PHASE3_CONTRASTS.md, STAT_PHASE3_R4.md); the values at the registered S = 6 come from WS-STAT
round 5 (STAT_PHASE3_R5.md; quoted below, revision 4).

    cd crucible6
    taskset -c <lane> python -I experiments/discovery/phase3/estimate.py              # markdown tables
    taskset -c <lane> python -I experiments/discovery/phase3/estimate.py --json OUT   # also a JSON dump

Standard library only (no numpy, jax or crucible6 import); it reads no file.

Revision 3 (D6-108 and the lead's rulings to be recorded as D6-109):
* S = 6 seeds per arm (and 6 fresh confirmation seeds);
* the primary contrast is an exact seed-level permutation test: this script computes its attainable p-values and
  per-test levels by exact enumeration (C(2S, S) splits; 2^S sign flips for the floor), replacing revision 2's
  bootstrap precision from Phase 2 (that contrast was found anti-conservative and is withdrawn);
* descriptive D1/D2 are cut (D6-108), so their allowance is gone;
* allowed cuts: the optional tuned wm_dreamer arm, the PPO / ppo_icm extensions beyond 3e6, the packed CAM rate.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")

# ----------------------------------------------------------------------------------------------------------------
# Registered-design parameters of the DRAFT (docs/PHASE3_PREREG_DRAFT.md sections 3-4).
# ----------------------------------------------------------------------------------------------------------------
DESIGN = {
    "seeds": 6,                                   # D6-109 (lead): S = 6 per arm (was 5)
    "worlds_per_type": 64,                        # kept: WS-STAT round 3 (d)
    "episodes_per_world": 4,                      # every arm, CAM included (ruling (e))
    "agents_per_world": 2,
    "ticks": 256,                                 # Family A horizon
    "claim_grid": (100_000, 300_000, 1_000_000, 3_000_000),   # K = 4 claim checkpoints (fixed; not a cut)
    "common_budget": 3_000_000,                   # B_common
    "familiar_worlds_per_type": 32,               # familiar (training-pool) and start-moved sets, E = 2
    "familiar_episodes": 2,
    "train_pool_worlds": 1024,
    "sealed_sets_per_type": 4,                    # fresh, test-novel, confirmation fresh, confirmation test-novel
}
# lambda: the exact trapezoid weights on log10(n) over the claim grid, normalised to sum 1, in double precision
# (D6-108 ruling 1: the definition governs; the four-decimal print is a rounding)
_LOG = [math.log10(g) for g in DESIGN["claim_grid"]]
_W = [_LOG[i + 1] - _LOG[i] for i in range(len(_LOG) - 1)]
_RAW = [_W[0] / 2] + [(_W[i] + _W[i + 1]) / 2 for i in range(len(_W) - 1)] + [_W[-1] / 2]
LAMBDA = tuple(x / math.fsum(_W) for x in _RAW)

# arm -> (budget in active transitions, cost key, learns?)
ARMS = {
    "random": (0, None, False),                   # evaluation-only control (no training run)
    "frozen": (0, None, False),                   # PPO-RNN at its seed's initialisation; evaluation-only
    "ppo": (10_000_000, "ppo", True),             # declared extension to 1e7 (descriptive); contrasts at B_common
    "cam": (3_000_000, "cam", True),              # CAM-baseline, adapter 6.0, as vendored
    "wm_dreamer": (3_000_000, "wm_dreamer", True),
    "ppo_icm": (10_000_000, "ppo_icm", True),     # declared extension to 1e7 (descriptive); contrasts at B_common
}
OPTIONAL_ARMS = {"wm_dreamer_p2hp": (3_000_000, "wm_dreamer", True)}   # reported arm, the first allowed cut

# ----------------------------------------------------------------------------------------------------------------
# Measured costs (Phase 2 development pilot and WS-DX). Sources in comments.
# ----------------------------------------------------------------------------------------------------------------
# CPU-h per 1e6 ACTIVE real transitions per seed, training (PHASE2_PILOT.md section 6: CAM 17 (adapter 5.0, 8 threads,
# in-process evaluation included, about 16% of its wall), PPO 0.25, wm_dreamer 1.06, ppo_icm 0.43).
TRAIN_CPUH_PER_1E6 = {"cam": 17.0, "ppo": 0.25, "wm_dreamer": 1.06, "ppo_icm": 0.43}
# CAM adapter 6.0 as packed in the pilot (amendment C): about 50-55 active transitions/s per run on one physical core +
# its hyperthread (torch threads 2) -> at most 2 CPU x 1e6 / 50 s = 11.1 CPU-h per 1e6, training only. Valid only
# once cam60's measured cost confirms it.
CAM_PACKED_CPUH_PER_1E6 = 2.0 * 1e6 / 50.0 / 3600.0
CAM_TRANSITIONS_PER_S = 50.0                      # per run, 2 logical CPUs (cam60 packing)
TRAIN_WALL_H_PER_1E6 = {"cam": 1e6 / CAM_TRANSITIONS_PER_S / 3600.0, "ppo": 0.10, "wm_dreamer": 0.41,
                        "ppo_icm": 0.167}
CPUS_PER_RUN = {"cam": 2, "ppo": 3, "wm_dreamer": 3, "ppo_icm": 3}    # CPU-h / wall-h in the pilot, rounded up
# Object-path (CAM) decision costs, CPU-h per 1e6 agent-decisions. Frozen evaluation: cam60, 245,760 decisions in about
# 12 min on 2 threads (PHASE2_PILOT section 5) -> 1.63. D3 scoring: Phase 2's "about 40 min per type on 3 CPUs" for
# about 9 rollout sets of 49,152 decisions -> 4.5 (planning value). PHASE3_BUILD.md section 3: the O2 learner process
# costs CAM -10% to +3% (noise), so the rate is kept.
CAM_EVAL_CPUH_PER_1E6_DEC = 12.0 / 60.0 * 2.0 / 0.24576
CAM_D3_CPUH_PER_1E6_DEC = (40.0 / 60.0 * 3.0) / (9 * 49_152 / 1e6)
# Fused D3 scoring (DISCOVERY_PROTOCOL section 11: 2 logical CPUs, 32 worlds, full=False: about 1 min per type when
# reproducibility fails, 3-5 min when it passes), scaled by decisions per rollout set (Phase 2: 3 seeds x 32 x 4).
FUSED_D3_CPUH_PER_TYPE = {"fail": 1.0 / 60.0 * 2.0, "pass": 5.0 / 60.0 * 2.0}
P2_FUSED_SET_DECISIONS = 3 * 32 * 4 * 2 * 256
FUSED_EVAL_CPUH_PER_1E6_DEC = 36.0 * 2.0 / 3600.0 / 0.24576
GEN_CPU_S = {"thermal": 8.0, "ignition": 8.0, "intake": 1.0, "mixing": 1.0, "catalysis": 1.0}   # STAT A2 B9
ALLOWANCE_CPUH = {"smoke_tests_registration_evidence": 15.0}   # D1/D2 cut (D6-108); O2 evidence regenerated
CKPT_GB = {"cam": 0.334, "ppo": 0.0039, "ppo_icm": 0.006, "wm_dreamer": 0.010}
DISK_FREE_GB, DISK_RESERVE_GB = 24.0, 15.0       # RESUME.md section 6; D6-107 disk plan (archive first)

# ----------------------------------------------------------------------------------------------------------------
# Quoted validation numbers (development data; S = 5 unless stated). Round 5 provides S = 6.
# ----------------------------------------------------------------------------------------------------------------
M_STAR_S5 = {"intake": 0.243, "thermal": 0.183, "ignition": 0.184, "mixing": 0.247, "catalysis": 0.228}  # round 3 (d)
# WS-STAT round 5 (STAT_PHASE3_R5.md 9.2-9.4, c6/stat-1 bcd7673bc): the registered S = 6 values
M_STAR_S6 = {"intake": 0.233, "thermal": 0.162, "ignition": 0.165, "mixing": 0.225, "catalysis": 0.216}
R5_CONFIRMATION_S6 = {"fwer_per_arm_A4": "0/250 [0, 1.46%]", "fwer_per_arm_FH": "0.60% [0.22, 1.30]",
                      "six_arm_upper_FH": "3.55%", "power_2x": "3.5-15.5%", "power_4x": "66.5-98.5%"}
R5_F1_POWER_S6 = {"vs_nonlearner_2x_4x": (2.4, 34.3), "both_learn_2x_4x": (13.0, 57.8),
                  "unequal_shape_family_dir_with_floor": (6.02, 6.20), "without_floor": (7.90, 10.67)}
R4_S_TABLE = {  # STAT_PHASE3_R4 9.5: F1 intake, kappa 4; size a3 / a4 / a9 (no floor / d3); power no floor / d3
    5: {"size_a3_a4": (4.4, 3.5), "size_a9": (7.4, 5.0), "vs_nonlearner_2x_4x": ((46.1, 88.1), (2.1, 29.0)),
        "both_learn_2x_4x": ((16.2, 52.8), (8.9, 46.2))},
    6: {"size_a3_a4": (4.3, 4.0), "size_a9": (7.3, 5.1), "vs_nonlearner_2x_4x": ((64.9, 98.2), (1.9, 28.6)),
        "both_learn_2x_4x": ((21.7, 65.4), (12.5, 56.9))},
    8: {"size_a3_a4": (4.5, 4.9), "size_a9": (7.2, 5.1), "vs_nonlearner_2x_4x": ((85.6, 99.8), (0.9, 26.8)),
        "both_learn_2x_4x": ((35.1, 84.2), (15.7, 71.4))},
}
R4_F2_HOLM12 = {"null_any_directional": {5: 0.0, 6: 1.3, 8: 4.0}, "power_2x_vs_nonlearner_no_floor": {5: 0, 6: 87.0, 8: 98.6}}
E2_V3_A2 = {"mde80_W32_homogeneous": 0.15, "fpr": "0/220 [0, 0.017]"}
CONFIRMED_DISCOVERY_POWER_S5 = {"2x": "1.0-9.5%", "4x": "57-92.5%"}     # round 2 R9, W 64, S 5
ALPHA, EQ_MARGIN = 0.05, 0.05


def set_decisions(seeds=DESIGN["seeds"], worlds=DESIGN["worlds_per_type"], episodes=DESIGN["episodes_per_world"]):
    return seeds * worlds * episodes * DESIGN["agents_per_world"] * DESIGN["ticks"]


# ----------------------------------------------------------------------------------------------------------------
# Exact properties of the seed-level tests (by enumeration)
# ----------------------------------------------------------------------------------------------------------------
def permutation_properties(S: int, alpha: float = ALPHA, families=(3, 12)) -> dict:
    """Two-sided exact permutation test of the mean difference over all C(2S, S) splits, for generic (tie-free) data:
    a split and its complement give D and -D, so |D| takes |PI|/2 values, each twice, and the k-th largest has
    p = 2k/|PI|. Reject iff p < alpha. Also the one-sided sign-flip test of S seed gains (the floor), checked by
    enumerating {+1,-1}^S for the all-positive sample with distinct magnitudes."""
    n_pi = math.comb(2 * S, S)
    k_max = math.ceil(alpha / 2 * n_pi) - 1
    level = 2 * k_max / n_pi
    p_min = 2 / n_pi
    out = {"S": S, "splits": n_pi, "p_min": p_min, "level_at_alpha": level,
           "holm_first_step_attainable": {m: p_min < alpha / m for m in families}}
    # sign flip: an all-positive sample with distinct magnitudes 1..S
    g = list(range(1, S + 1))
    obs = math.fsum(g)
    cnt = sum(1 for eps in itertools.product((1, -1), repeat=S)
              if math.fsum(e * x for e, x in zip(eps, g)) >= obs - 1e-12)
    out["sign_flip"] = {"assignments": 2 ** S, "p_min": cnt / 2 ** S,
                        "max_count_rejecting": math.ceil(alpha * 2 ** S) - 1}
    return out


# ----------------------------------------------------------------------------------------------------------------
# Compute plan
# ----------------------------------------------------------------------------------------------------------------
def compute_plan(cam_cpuh_per_1e6: float = TRAIN_CPUH_PER_1E6["cam"], arms=None) -> dict:
    arms = dict(ARMS if arms is None else arms)
    S, K, B = DESIGN["seeds"], len(DESIGN["claim_grid"]), DESIGN["common_budget"]
    out = {"training": {}, "evaluation": {}, "scoring_expected": {}, "scoring_upper": {},
           "confirmation_conditional": {}, "other": {}}
    cam_set = set_decisions() / 1e6
    fused_scale = set_decisions() / P2_FUSED_SET_DECISIONS
    per_fail = FUSED_D3_CPUH_PER_TYPE["fail"] * fused_scale
    per_pass = FUSED_D3_CPUH_PER_TYPE["pass"] * fused_scale

    def train_rate(key):
        return cam_cpuh_per_1e6 if key == "cam" else TRAIN_CPUH_PER_1E6[key]

    fam_dec_per_seed = 5 * DESIGN["familiar_worlds_per_type"] * 2 * DESIGN["familiar_episodes"] * 2 * DESIGN["ticks"]
    for arm, (budget, key, learns) in arms.items():
        ext = 1 if budget > B else 0
        out["training"][arm] = S * budget / 1e6 * train_rate(key) if learns else 0.0
        n_ck = (1 + K + ext) if learns else 1
        rate = CAM_EVAL_CPUH_PER_1E6_DEC if key == "cam" else FUSED_EVAL_CPUH_PER_1E6_DEC
        out["evaluation"][arm] = S * n_ck * fam_dec_per_seed / 1e6 * rate
        if key == "cam":
            out["scoring_expected"][arm] = 5 * (K + 1) * cam_set * CAM_D3_CPUH_PER_1E6_DEC
            out["scoring_upper"][arm] = 5 * (6 * K + 3) * cam_set * CAM_D3_CPUH_PER_1E6_DEC
        elif not learns:
            out["scoring_expected"][arm] = 5 * per_fail
            out["scoring_upper"][arm] = 5 * per_pass
        else:
            out["scoring_expected"][arm] = 5 * (K + 1 + ext) * per_fail
            out["scoring_upper"][arm] = 5 * ((K + ext) * per_pass + per_fail)
        # CONDITIONAL confirmation (D6-106 item 1): only if a discovery occurs. Worst case: re-trained from scratch
        # with S fresh seeds to B_common, every type confirmed (candidate 6 sets + fresh initial weights 3 sets).
        if key == "cam":
            out["confirmation_conditional"][arm] = (S * B / 1e6 * train_rate(key)
                                                    + 5 * 9 * cam_set * CAM_D3_CPUH_PER_1E6_DEC)
        elif learns:
            out["confirmation_conditional"][arm] = S * B / 1e6 * train_rate(key) + 5 * 2 * per_pass
        else:
            out["confirmation_conditional"][arm] = 5 * per_pass
    gen_pool = DESIGN["train_pool_worlds"] * sum(GEN_CPU_S.values()) / 5 / 3600.0
    gen_sealed = DESIGN["sealed_sets_per_type"] * DESIGN["worlds_per_type"] * sum(GEN_CPU_S.values()) / 3600.0
    out["other"] = {"train_pool_generation": gen_pool, "sealed_generation": gen_sealed, **ALLOWANCE_CPUH}
    t = {k: math.fsum(out[k].values()) for k in ("training", "evaluation", "scoring_expected", "scoring_upper",
                                                 "confirmation_conditional", "other")}
    t["expected_no_discovery"] = t["training"] + t["evaluation"] + t["scoring_expected"] + t["other"]
    t["upper_primary"] = t["training"] + t["evaluation"] + t["scoring_upper"] + t["other"]
    t["upper_with_confirmation"] = t["upper_primary"] + t["confirmation_conditional"]
    t["cam_confirmation_worst"] = out["confirmation_conditional"].get("cam", 0.0)
    t["cam_confirmation_retraining"] = S * B / 1e6 * train_rate("cam")
    out["totals"] = t
    return out


def wall_clock(plan: dict, lane_cpus: int, arms=None, efficiency: float = 0.85) -> dict:
    arms = dict(ARMS if arms is None else arms)
    S = DESIGN["seeds"]
    cam_wall_run = arms["cam"][0] / 1e6 * TRAIN_WALL_H_PER_1E6["cam"]
    conc = max(1, min(S, lane_cpus // CPUS_PER_RUN["cam"]))
    waves = math.ceil(S / conc)
    cam_wall = waves * cam_wall_run
    left = lane_cpus - conc * CPUS_PER_RUN["cam"]
    fused_cpuh = sum(v for a, v in plan["training"].items() if a != "cam")
    # fused training uses the CPUs CAM leaves free; what remains when CAM ends runs on the whole lane
    train_wall = cam_wall + max(0.0, fused_cpuh - max(0, left) * cam_wall) / lane_cpus
    sealed = plan["other"]["sealed_generation"]
    post_exp = (plan["totals"]["evaluation"] + plan["totals"]["scoring_expected"] + sealed) / (lane_cpus * efficiency)
    post_up = (plan["totals"]["evaluation"] + plan["totals"]["scoring_upper"] + sealed) / (lane_cpus * efficiency)
    cam_conf_score = 5 * 9 * set_decisions() / 1e6 * CAM_D3_CPUH_PER_1E6_DEC
    fused_conf = sum(v for a, v in plan["confirmation_conditional"].items() if a != "cam")
    conf_wall = (DESIGN["common_budget"] / 1e6 * TRAIN_WALL_H_PER_1E6["cam"] * waves
                 + (cam_conf_score + fused_conf) / (lane_cpus * efficiency))
    return {"lane_cpus": lane_cpus, "cam_concurrent_runs": conc, "cam_waves": waves, "cam_wall_h": cam_wall,
            "training_wall_h": train_wall, "post_training_wall_h_expected": post_exp,
            "post_training_wall_h_upper": post_up, "total_wall_h_expected": train_wall + post_exp,
            "total_wall_h_upper_primary": train_wall + post_up, "confirmation_wall_h_worst": conf_wall}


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


def report(out_json: Path | None = None) -> dict:
    plan = compute_plan()
    plan_packed = compute_plan(cam_cpuh_per_1e6=CAM_PACKED_CPUH_PER_1E6)
    arms_opt = dict(ARMS, **OPTIONAL_ARMS)
    steps = []
    a = dict(arms_opt)
    steps.append(("0 full draft (optional reported arm included)", compute_plan(arms=a)))
    a.pop("wm_dreamer_p2hp")
    steps.append(("1 drop the optional tuned arm wm_dreamer_p2hp", compute_plan(arms=a)))
    a["ppo"], a["ppo_icm"] = (3_000_000, "ppo", True), (3_000_000, "ppo_icm", True)
    steps.append(("2 drop the PPO and ppo_icm extensions beyond 3e6", compute_plan(arms=a)))
    steps.append(("3 plan CAM at the packed rate (only once cam60's measured cost validates it)",
                  compute_plan(arms=a, cam_cpuh_per_1e6=CAM_PACKED_CPUH_PER_1E6)))
    cuts = {k: {"expected_no_discovery": p["totals"]["expected_no_discovery"],
                "upper_with_confirmation": p["totals"]["upper_with_confirmation"]} for k, p in steps}
    s5 = dict(DESIGN)
    res = {"status": "DRAFT - NOT REGISTERED; development numbers only; revision 3 (D6-108, D6-109)",
           "design": DESIGN, "lambda_exact": LAMBDA, "lambda_repr": [repr(x) for x in LAMBDA],
           "lambda_sum_fsum": math.fsum(LAMBDA), "arms": {k: v[0] for k, v in ARMS.items()},
           "rates": {"cam_train_cpuh_per_1e6_planning": TRAIN_CPUH_PER_1E6["cam"],
                     "cam_train_cpuh_per_1e6_packed": CAM_PACKED_CPUH_PER_1E6,
                     "cam_eval_cpuh_per_1e6_decisions": CAM_EVAL_CPUH_PER_1E6_DEC,
                     "cam_d3_cpuh_per_1e6_decisions": CAM_D3_CPUH_PER_1E6_DEC,
                     "decisions_per_d3_set": set_decisions()},
           "plan": plan, "plan_cam_packed": plan_packed, "plan_with_optional": compute_plan(arms=arms_opt),
           "allowed_cuts": cuts, "wall_clock": {n: wall_clock(plan, n) for n in (10, 14, 22, 30)},
           "disk": disk_plan(),
           "tests": {S: permutation_properties(S) for S in (5, 6, 8)},
           "quoted": {"m_star_S6_round5": M_STAR_S6, "confirmation_S6_round5": R5_CONFIRMATION_S6,
                      "f1_S6_round5": R5_F1_POWER_S6, "m_star_S5_round3": M_STAR_S5, "r4_seed_table": R4_S_TABLE, "r4_F2_holm12": R4_F2_HOLM12,
                      "dx_e2": E2_V3_A2, "confirmed_discovery_power_S5": CONFIRMED_DISCOVERY_POWER_S5}}
    del s5
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def _md(res: dict) -> str:
    L = []
    p, pk = res["plan"], res["plan_cam_packed"]
    L.append(f"lambda (exact, double precision): {', '.join(res['lambda_repr'])}; fsum = {res['lambda_sum_fsum']!r}\n")
    L.append("## Compute plan (CPU-h; DRAFT, development rates; S = 6)\n")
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
    L.append(f"| upper bound, primary | | {t['upper_primary']:.0f} | {tk['upper_primary']:.0f} |")
    L.append(f"| conditional confirmation, worst case | | +{t['confirmation_conditional']:.0f} | "
             f"+{tk['confirmation_conditional']:.0f} |")
    L.append(f"| of which CAM (re-training {t['cam_confirmation_retraining']:.0f} / "
             f"{tk['cam_confirmation_retraining']:.0f}) | | +{t['cam_confirmation_worst']:.0f} | "
             f"+{tk['cam_confirmation_worst']:.0f} |")
    L.append(f"| upper bound with confirmation | | {t['upper_with_confirmation']:.0f} | "
             f"{tk['upper_with_confirmation']:.0f} |")
    L.append(f"\nWith the optional reported arm wm_dreamer_p2hp: "
             f"{res['plan_with_optional']['totals']['expected_no_discovery']:.0f} CPU-h expected.\n")
    L.append("## Wall clock (planning rates; CAM 50 transitions/s per 2-CPU run)\n")
    L.append("| lane CPUs | CAM runs in parallel (waves) | training wall (h) | post-training, expected (h) | total "
             "expected (h) | total upper, primary (h) | conditional confirmation, worst (h) |")
    L.append("|---|---|---|---|---|---|---|")
    for n, w in res["wall_clock"].items():
        L.append(f"| {n} | {w['cam_concurrent_runs']} ({w['cam_waves']}) | {w['training_wall_h']:.1f} | "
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
    L.append("## Exact properties of the seed-level tests (enumeration; alpha 0.05)\n")
    L.append("| S | splits C(2S, S) | smallest two-sided p | per-test level | Holm-3 / Holm-12 first step attainable "
             "| sign-flip assignments | smallest sign-flip p | sign-flip rejects iff count <= |")
    L.append("|---|---|---|---|---|---|---|---|")
    for S, r in res["tests"].items():
        h = r["holm_first_step_attainable"]
        sf = r["sign_flip"]
        L.append(f"| {S} | {r['splits']} | {r['p_min']:.5f} | {r['level_at_alpha']:.4f} | {h[3]} / {h[12]} | "
                 f"{sf['assignments']} | {sf['p_min']:.5f} | {sf['max_count_rejecting']} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", default=None, help="also write the full result as JSON to this path")
    a = ap.parse_args()
    res = report(Path(a.json) if a.json else None)
    print(_md(res))


if __name__ == "__main__":
    main()
