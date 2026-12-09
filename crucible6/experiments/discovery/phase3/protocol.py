"""Phase 3 protocol module (PHASE3_PREREG_DRAFT revision 4 with the lead's D6-109 to D6-111 rulings; build item 9g).
Standard library only: the training
launcher, the sealing script, the scorer and the analysis read their constants from here, and `protocol_sha256()`
is the hash the registry entry records ([[SLOT: protocol_sha256]]).

DRAFT — NOT REGISTERED. Nothing here mints, trains or scores; constants follow the draft and change only with it.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

EXPERIMENT_ID = "G3-P3-A2-elementary-discovery-v1"
SMOKE_EXPERIMENT_ID = "c6-phase3-smoke"                 # draft 6.5: smoke runs never carry the registered id
SEALED_ROOT = "/root/.crucible6_sealed"                 # the O1-approved sealed root (never touched by smoke or tests)
SMOKE_ROOT = "/workspace/crucible6-runs/p3b/smoke"     # WS-P3B smoke runs (the draft names .../p3/smoke)
RUNS_ROOT = "/workspace/crucible6-runs/p3"
O2_EVIDENCE_ROOT = "/workspace/crucible6-runs/p3/o2-evidence"   # <commit>/: outside the pinned trees (D6-111 R5)
# the registry whose entry carries the salt commitments the registered mint and scorer check (D6-111 R5); tests replace
# it with a temporary file
EXPERIMENT_REGISTRY = str(Path(__file__).resolve().parents[3] / "docs" / "EXPERIMENT_REGISTRY.json")
REGISTRY_SALT_FIELDS = {"train": ("seeds", "train_world_seeds", "salt_commitment"),
                        "eval": ("seeds", "sealed_eval_world_seeds", "sha256_commitment"),
                        "confirm": ("seeds", "sealed_confirmation_world_seeds", "sha256_commitment")}

TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
TYPE_FAMILY = {t: f"A2-{t}" for t in TYPES}
TRAIN_FAMILY = "A2-mixed"
MODE = "intake"                                         # the ONE declared signal (D6-22), every arm
N_SLOTS = 32                                            # world slots in training (2 agents each: 64 actors)
PPO_T = 64

# ------------------------------------------------------------------------------------------------ arms
# benchmarks.runner.L1_PPO (copied so that this module stays standard-library; a test checks equality)
L1_PPO = dict(lr=3e-4, anneal_lr=False, gamma=0.99, gae_lambda=0.95, clip_eps=0.2, ent_coef=0.05, vf_coef=0.5,
              max_grad_norm=0.5, update_epochs=4, n_minibatches=4, n_steps=64, hidden=128, conv_channels=16,
              vec_hidden=64, head_gain=0.01)
ARM_SPECS = {                                            # learners.arm_factory specs: untuned for all (draft 2.2)
    "random": {"arm": "random"},
    "frozen": {"arm": "frozen", "ppo_hp": L1_PPO},
    "ppo": {"arm": "ppo", "ppo_hp": L1_PPO},
    "cam": {"arm": "cam", "cam": {"variant": "CAM-baseline", "adapter_version": "6.0", "impl": "fast",
                                  "overrides": {"threads": 2}}},
    "wm_dreamer": {"arm": "wm_dreamer", "dreamer_hp": "defaults", "frozen": False},
    "ppo_icm": {"arm": "ppo_icm", "ppo_hp": L1_PPO, "icm_hp": None},
}
OPTIONAL_ARMS = {"wm_dreamer_p2hp": {"arm": "wm_dreamer", "dreamer_hp": "PHASE2_HP", "frozen": False}}
LEARNING_ARMS = ("ppo", "cam", "wm_dreamer", "ppo_icm")
CONTROL_ARMS = ("random", "frozen")
COMPETITORS = ("ppo", "wm_dreamer", "ppo_icm")
CAM_LABEL = "CAM-baseline, adapter 6.0"

# ------------------------------------------------------------------------------------------------ seeds, budgets
PRIMARY_SEEDS = (50, 51, 52, 53, 54, 55)               # S = 6 per arm (lead, D6-109: 924 permutation splits)
CONFIRM_SEEDS = (60, 61, 62, 63, 64, 65)
SMOKE_PRIMARY_SEEDS = (950, 951)                        # smoke runs never use the registered learner seeds
SMOKE_CONFIRM_SEEDS = (960, 961)
CLAIM_GRID = (100_000, 300_000, 1_000_000, 3_000_000)
B_COMMON = 3_000_000
BUDGET = {"random": 0, "frozen": 0, "ppo": 10_000_000, "ppo_icm": 10_000_000, "wm_dreamer": 3_000_000,
          "cam": 3_000_000, "wm_dreamer_p2hp": 3_000_000}
LOG_TARGETS = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000)
# kept checkpoint files (draft 4.2): fused arms every target (0 included); CAM the claim grid + the latest resume
# state, its initial checkpoint regenerated from the seed (sha256 recorded at run start and checked)
KEEP_FUSED = (0,) + LOG_TARGETS
KEEP_CAM = CLAIM_GRID
# CAM resume states between claim checkpoints (D6-111 item 8): a checkpoint every CAM_RESUME_EVERY transitions that is
# not a log target, pruned when the next checkpoint is written, so a crash costs at most this many transitions (CAM
# had none between 1e6 and 3e6: up to 2e6 lost). Saving a checkpoint does not change training (tested)
CAM_RESUME_EVERY = 250_000
EXTENDED = {"ppo": (10_000_000,), "ppo_icm": (10_000_000,)}   # descriptive only (draft 1.6 item 7)

# ------------------------------------------------------------------------------------------------ worlds
TRAIN_POOL_WORLDS = 1024
W_BLOCK = 64                                            # F_t, N_t, F'_t, N'_t worlds per type
FAMILIAR_PER_TYPE = 32
EPISODES_D3 = 4                                         # every arm, CAM included (ruling e)
EPISODES_SECONDARY = 2                                  # familiar and start-moved
SMOKE_DEV_START = 90000                                 # A2 development block 90000-90063 (draft 6.5)
SALT_ROLES = ("train", "eval", "confirm")
MINT_ROLES = ("eval", "confirm")
TRAIN_ROLE_MINT = {"primary": "eval", "confirm": "confirm"}   # training role -> the mint receipt that closes it
SET_SPLITS = {"F": "val", "N": "test-novel"}


def set_name(kind: str, mtype: str, role: str) -> str:
    """'F-intake' / 'N-intake' (eval) and 'Fc-intake' / 'Nc-intake' (confirm: F'_t, N'_t)."""
    return f"{kind}{'c' if role == 'confirm' else ''}-{mtype}"


# ------------------------------------------------------------------------------------------------ labels
def salt_commitment_label(experiment_id: str, role: str) -> str:
    return f"crucible6/{experiment_id}/salt-commitment/{role}/"


def seed_label(experiment_id: str, role: str, family: str, split: str, salt: str, i: int) -> str:
    return f"crucible6/{experiment_id}/{role}/{family}/{split}/{salt}/{int(i)}"


def candidate_seed(experiment_id: str, role: str, family: str, split: str, salt: str, i: int) -> int:
    h = hashlib.sha256(seed_label(experiment_id, role, family, split, salt, i).encode()).digest()
    return int.from_bytes(h[:4], "little") | 0x80000000      # top bit set; development seeds have it clear


def candidate_tag(arm: str, g: int, conf: bool = False) -> str:
    """D3 candidate arm tag at a claim checkpoint (draft 1.4.1): 'ppo@1000000', 'cam-conf@300000'."""
    return f"{arm}{'-conf' if conf else ''}@{int(g)}"


def init_tag(arm: str, conf: bool = False) -> str:
    """D3 frozen-control tag: '<arm>@init' (the key label does not depend on the claim checkpoint)."""
    return f"{arm}{'-conf' if conf else ''}@init"


def d3_key_label(set_id_tiled: str, tag: str, seed: int) -> str:
    """The verifier's fused action-sampling key label (DiscVerifier.episode; documented, not used to compute)."""
    return f"crucible6/discovery/verify/disc/{set_id_tiled}/{tag}/{int(seed)}"


def claim_id(arm: str, g: int, mtype: str, conf: bool = False) -> str:
    return f"p3-{arm}{'-conf' if conf else ''}-{int(g)}-{mtype}"


def eval_key_label(experiment_id: str, set_name_: str, arm: str, seed: int) -> str:
    """Secondary (familiar / start-moved) evaluation keys of fused arms: fixed per (set, arm, seed), identical across
    checkpoints (draft 1.4.1, last bullet)."""
    return f"crucible6/{experiment_id}/eval/{set_name_}/{arm}/s{int(seed)}"


def contrast_stream(experiment_id: str, mtype: str, x: str) -> str:
    return f"crucible6/{experiment_id}/contrast/v1/{mtype}/cam-vs-{x}"


def secondary_stream(experiment_id: str, mtype: str, what: str) -> str:
    return f"crucible6/{experiment_id}/secondary/v1/{mtype}/{what}"


# ------------------------------------------------------------------------------------------------ statistics
def trapezoid_log_weights(grid=CLAIM_GRID) -> tuple:
    """lambda: the trapezoid rule on log10(n) over the claim grid, normalised to sum 1."""
    x = [math.log10(g) for g in grid]
    d = [x[i + 1] - x[i] for i in range(len(x) - 1)]
    w = [math.fsum(([d[i - 1] / 2] if i > 0 else []) + ([d[i] / 2] if i < len(d) else [])) for i in range(len(x))]
    s = math.fsum(w)                                    # correctly rounded sums (lead's tie ruling, 2026-12-09)
    return tuple(v / s for v in w)


LAMBDA = trapezoid_log_weights()                       # (0.1615, 0.3385, 0.3385, 0.1615) to 4 decimals
# the registered lambda is the exact trapezoid weights (lead's ruling; WS-STAT's v2 / v3 fixtures use them too). The
# vector as PRINTED in draft revision 2 (4 decimals) is kept only for the r2 cross-test against WS-STAT's v1 fixtures
LAMBDA_PRINTED = (0.1615, 0.3385, 0.3385, 0.1615)
ALPHA = 0.05
TIE_TOL = 1e-12                                         # p-values count ties inclusively within 1e-12 (lead)
MARGIN = 0.05                                           # equivalence margin = levels.margin("D3"), caused-rate units
# m* per type: the D3 verdict's measured minimum detectable effect at S = 6, W = 64, E = 4 (WS-STAT round 5,
# c6/stat-1 bcd7673bc, STAT_PHASE3_R5 9.2; lead D6-110). No fallback: a type without m* is an error
M_STAR_BY_TYPE = {"intake": 0.233, "thermal": 0.162, "ignition": 0.165, "mixing": 0.225, "catalysis": 0.216}
CONTRAST_RULE = "d6-109"                                # seed-level permutation rule (contrast.SeedPermutation)
# what each verdict claims (lead D6-111 R1: FASTER / SLOWER are a DISTRIBUTIONAL claim; the shape label is dropped).
# Every directional record also carries each arm's per-seed AUC gains with their SD and range (raw)
CLAIM_TYPE = {
    "FASTER": "distributional, direction by mean difference",
    "SLOWER": "distributional, direction by mean difference",
    "FASTER (within the equivalence margin)": "distributional, direction by mean difference; mean AUC gain and "
                                              "every checkpoint gain also within the equivalence margin",
    "SLOWER (within the equivalence margin)": "distributional, direction by mean difference; mean AUC gain and "
                                              "every checkpoint gain also within the equivalence margin",
    "NO DIFFERENT": "equivalence: mean AUC gain and every checkpoint gain within the margin (permutation TOST)",
    "INCONCLUSIVE": "none",
    "NOT ANSWERED (floor)": "none (neither arm learns detectably)",
    "INCOMPLETE": "none (a declared seed of an arm is missing)"}
DIRECTIONAL_CLAIM = ("the exact permutation test rejects that the two arms' per-seed AUC-gain distributions are equal "
                     "(Holm within the family); the direction is the sign of the mean difference; a mean-speed reading "
                     "additionally assumes similar seed-distribution shapes")
HOLM_MISSING = 1.0                      # an INCOMPLETE or missing family member enters its family's Holm with p = 1
TAU = "descriptive only (draft 1.5): per arm and per seed, no inferential verdict"
# a run that can never complete (lead D6-111, round 4): guards.incomplete_runs / phase3_driver.py mark-incomplete
MAX_FAILED_RESUMES = 3
INCOMPLETE_RUN = ("declared INCOMPLETE by the lead after an unrecoverable error or after 3 failed resume attempts from "
                  "its last kept checkpoint (a crash counts; signals and vanished processes are infrastructure and do "
                  "not); append-only ledger; never resumed or replaced; the mint accepts it as ended; its kept "
                  "checkpoints are scored descriptively only (no registry record, no first VERIFIED claim); every "
                  "contrast of its arm is INCOMPLETE and enters Holm with p = 1")
CONFIRM_MINT = "requires the eval receipt to exist and verify, and the manifest's arms to be exactly the confirm plan's"
FAMILIES = {"F1": {"types": ("intake",), "competitors": COMPETITORS, "confirmatory": True},
            "F2": {"types": ("thermal", "ignition", "mixing", "catalysis"), "competitors": COMPETITORS,
                   "confirmatory": False}}
DISC_D3_V3_SHA256 = "0c94adfdb7b40c145bb141c3015f7a49f3214b3761111a082755218027f934df"
NUMERIC_ENV = {"MKL_DYNAMIC": "FALSE", "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"}
# lead ruling (round 2; D6-102: D1 / D2 cannot detect weak positives at this design): descriptive D1 / D2 are CUT from
# Phase 3; no driver command scores them
D1_D2 = "CUT from Phase 3 (lead, WS-P3B round 2)"


def declaration() -> dict:
    """Every protocol constant (hashed by protocol_sha256)."""
    return {"experiment_id": EXPERIMENT_ID, "types": TYPES, "type_family": TYPE_FAMILY, "train_family": TRAIN_FAMILY,
            "mode": MODE, "n_slots": N_SLOTS, "ppo_t": PPO_T, "arm_specs": ARM_SPECS, "optional_arms": OPTIONAL_ARMS,
            "learning_arms": LEARNING_ARMS, "control_arms": CONTROL_ARMS, "competitors": COMPETITORS,
            "primary_seeds": PRIMARY_SEEDS, "confirm_seeds": CONFIRM_SEEDS, "claim_grid": CLAIM_GRID,
            "b_common": B_COMMON, "budget": BUDGET, "log_targets": LOG_TARGETS, "keep_fused": KEEP_FUSED,
            "keep_cam": KEEP_CAM, "extended": EXTENDED, "train_pool_worlds": TRAIN_POOL_WORLDS,
            "w_block": W_BLOCK, "familiar_per_type": FAMILIAR_PER_TYPE, "episodes_d3": EPISODES_D3,
            "episodes_secondary": EPISODES_SECONDARY, "salt_roles": SALT_ROLES, "mint_roles": MINT_ROLES,
            "train_role_mint": TRAIN_ROLE_MINT, "set_splits": SET_SPLITS, "lambda": LAMBDA, "alpha": ALPHA,
            "margin": MARGIN, "tie_tolerance": TIE_TOL, "contrast_rule": CONTRAST_RULE,
            "m_star_by_type": M_STAR_BY_TYPE, "checkpoint_sums": "math.fsum, ascending checkpoints",
            "claim_type": CLAIM_TYPE, "directional_claim": DIRECTIONAL_CLAIM,
            "holm_missing_member_p": HOLM_MISSING, "tau": TAU, "cam_resume_every": CAM_RESUME_EVERY,
            "max_failed_resumes": MAX_FAILED_RESUMES, "incomplete_run": INCOMPLETE_RUN, "confirm_mint": CONFIRM_MINT,
            "families": FAMILIES,
            "disc_d3_v3_sha256": DISC_D3_V3_SHA256, "numeric_env": NUMERIC_ENV, "d1_d2": D1_D2,
            "labels": {"salt_commitment": salt_commitment_label("<exp>", "<role>"),
                       "seed": seed_label("<exp>", "<role>", "<family>", "<split>", "<salt>", 0)[:-1] + "<i>",
                       "candidate_tag": "<arm>[-conf]@<g>", "init_tag": "<arm>[-conf]@init",
                       "d3_key": d3_key_label("<set id of the block tiled x4>", "<tag>", 0)[:-1] + "<seed>",
                       "claim_id": "p3-<arm>[-conf]-<g>-<type>",
                       "eval_key": eval_key_label("<exp>", "<set>", "<arm>", 0)[:-2] + "s<seed>",
                       "contrast_stream": contrast_stream("<exp>", "<type>", "<X>"),
                       "secondary_stream": secondary_stream("<exp>", "<type>", "<what>")}}


def protocol_sha256() -> str:
    return hashlib.sha256(json.dumps(declaration(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def module_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def seeds_for(role: str, smoke: bool) -> tuple:
    if role == "primary":
        return SMOKE_PRIMARY_SEEDS if smoke else PRIMARY_SEEDS
    if role == "confirm":
        return SMOKE_CONFIRM_SEEDS if smoke else CONFIRM_SEEDS
    raise ValueError(f"unknown training role {role!r}")


def kept_targets(arm: str) -> tuple:
    return KEEP_CAM if arm == "cam" else KEEP_FUSED


def run_id(arm: str, seed: int, role: str) -> str:
    return f"{arm}-s{int(seed)}" + ("-conf" if role == "confirm" else "")


def m_star(mtype: str, table=None) -> float:
    """The type's m* (a float or a {type: m*} table; default M_STAR_BY_TYPE). A missing type is an error."""
    t = M_STAR_BY_TYPE if table is None else table
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        return float(t)
    if not isinstance(t, dict) or mtype not in t or t[mtype] is None:
        raise KeyError(f"no m* for type {mtype!r} (no default: lead D6-110)")
    return float(t[mtype])
