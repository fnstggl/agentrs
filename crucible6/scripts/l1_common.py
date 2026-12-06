"""Shared definitions of the L1 experiment (Track A elementary control): config, seed sets, budget, statistics.

Used by l1_register.py (prints the registry entry), l1_run.py (training + sealed evaluation, raw metrics) and
l1_analyze.py (the preregistered statistics). Nothing here reads results; changing a definition after results exist
requires a new experiment version (registry rule).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from crucible6.config import WorldConfig  # noqa: E402

EXPERIMENT_ID = "L1-A-ppo_rnn-viability-v1"
EXPERIMENT_ID_B = "L1-B-ppo_rnd-viability-v1"      # RND treatment (proposed; see l1b_register.py)
VERSION = 1

# ------------------------------------------------------------------ world and episode
CFG = WorldConfig()                     # contract defaults: 32x32, 4 agents, K=6 species, R<=8 reactions, view 7
HORIZON = CFG.horizon                   # 512 ticks
MODE = "viability"                      # declared environment signal (D6-7): agent_last_denergy / 16

# ------------------------------------------------------------------ seeds
N_TRAIN_WORLDS = 512                    # training pool (world seeds 1_000_000 .. 1_000_511; top bit clear)
TRAIN_SEED_BASE = 1_000_000
N_EVAL_WORLDS = 128                     # sealed evaluation pool (top bit set: disjoint from training by construction)
EVAL_SALT_ENV = "CRUCIBLE6_L1_EVAL_SALT"
LEARNER_SEEDS = (0, 1, 2, 3, 4)         # PPO init/training seeds; frozen control s = PPO seed s at initialisation
EVAL_EPISODES = 2                       # policy-sampling repeats per evaluation world (world dynamics deterministic)

# ------------------------------------------------------------------ learner and budget
# ent_coef 0.05 (not the purejaxrl default 0.01): chosen from the pilots on training worlds + the pilot validation set
# (never the sealed set). With 0.01 (pilot 1) and with gamma 0.999 (pilot 2a) the policy collapsed to WAIT-only by
# ~1.5M agent-steps (survival 300, energy acquired 0); with 0.05 (pilot 2b) it kept acting and reacting.
PPO = dict(lr=3e-4, anneal_lr=True, gamma=0.99, gae_lambda=0.95, clip_eps=0.2, ent_coef=0.05, vf_coef=0.5,
           max_grad_norm=0.5, update_epochs=4, n_minibatches=4, n_steps=64, hidden=128, conv_channels=16,
           vec_hidden=64, head_gain=0.01)
N_WORLDS_PARALLEL = 64                  # world slots per rollout -> 256 actors (agents) x 64 steps per update
BUDGET_AGENT_STEPS = 20_000_000         # per learner seed (sized from the pilot; see l1_register.py)

# RND treatment (L1-B). int_coef chosen from pilots on the validation set only (see docs/status/EL.json).
RND = dict(int_coef=1.0, int_gamma=0.99, feat=128, hidden=256, rnd_loss_coef=1.0, obs_clip=5.0)
# episodic count bonus (crucible6.learn.count), pilot arm with the intake signal
COUNT = dict(beta=0.05, n_bits=12)

# ------------------------------------------------------------------ statistics
BOOTSTRAP_RESAMPLES = 10_000
ALPHA = 0.05
# co-primary: energy acquired per agent-episode (sum of positive per-tick energy changes: only agent-catalysed
# reactions can make an agent's energy rise) and survival ticks. Net energy change (E_end - E_0) is secondary: with
# E_0 = 300, upkeep 1/tick and horizon 512 every agent that does not acquire >= 212 energy dies and scores exactly
# -E_0, so net change cannot separate policies that do not acquire energy (seen in the smoke run before any pilot
# learning result; recorded in docs/status/EL.json).
METRICS = ("ep_energy_in", "ep_len")     # L1-A as registered (COMPROMISED, review R-L1-1..3)
SECONDARY = ("ep_energy_net", "ep_react_ok", "ep_return")
# L1-A2 / L1-B: NET chemical energy (signed sum of the agent's own REACT energy; reaction cycles net <= 0) and
# survival, with WAIT-only as a gating control for survival (review R-L1-1/R-L1-2; evaluator crucible6.evalx.l1a2)
METRICS_V2 = ("ep_chem_net", "ep_len")
CONTROLS_V2 = ("random", "frozen", "wait_only")
CONTROLS = ("random", "frozen")


def train_seeds(n: int = N_TRAIN_WORLDS) -> list[int]:
    return [TRAIN_SEED_BASE + i for i in range(n)]


PILOT_SALT = "pilot-validation-v1"      # pilots evaluate on their own validation worlds, never on the sealed set


def eval_seeds(n: int = N_EVAL_WORLDS, salt: str | None = None, pilot: bool = False,
               experiment: str = EXPERIMENT_ID) -> list[int]:
    """Sealed evaluation world seeds: sha256(salt, i) with the top bit set (never in the training range). With the
    salt held only by the orchestrator (env CRUCIBLE6_L1_EVAL_SALT) the list is not derivable from the repository;
    without it a public default salt is used and the registry says so. Pilots use PILOT_SALT (a validation set
    disjoint in practice from any private-salt sealed set; checked at run time)."""
    if pilot:                                  # one shared validation set for every L1 pilot (A and B)
        salt, experiment = PILOT_SALT, EXPERIMENT_ID
    salt = salt if salt is not None else os.environ.get(EVAL_SALT_ENV, "public-default-v1")
    out, i = [], 0
    while len(out) < n:
        h = hashlib.sha256(f"crucible6/{experiment}/eval/{salt}/{i}".encode()).digest()
        s = int.from_bytes(h[:4], "little") | 0x80000000
        if s not in out:
            out.append(s)
        i += 1
    return out


def seed_commitment(seeds) -> str:
    return hashlib.sha256(json.dumps([int(s) for s in seeds]).encode()).hexdigest()


def salt_is_public() -> bool:
    return EVAL_SALT_ENV not in os.environ


# ------------------------------------------------------------------ statistics (preregistered)
def paired_bootstrap(diff_per_world: np.ndarray, n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 0) -> dict:
    """Paired bootstrap over evaluation worlds of mean(trained - control). Returns mean, 95% percentile CI and the
    one-sided bootstrap p-value for H0: mean <= 0 (fraction of resampled means <= 0, with the +1 correction)."""
    d = np.asarray(diff_per_world, dtype=np.float64)
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(d), size=(n_resamples, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = (1 + np.sum(means <= 0)) / (n_resamples + 1)
    return {"mean": float(d.mean()), "ci95": [float(lo), float(hi)], "p_one_sided": float(p), "n_worlds": int(len(d))}


def holm(pvals: dict, alpha: float = ALPHA) -> dict:
    """Holm-Bonferroni: {name: (adjusted p, rejected)} for a family of one-sided tests."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running, stop = {}, 0.0, False
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        rej = (not stop) and adj < alpha
        stop = stop or not rej
        out[k] = (adj, rej)
    return out


def hierarchical_bootstrap(scores_a: np.ndarray, scores_b: np.ndarray, n_resamples: int = 2000, seed: int = 1) -> dict:
    """Secondary robustness check: scores [seeds, worlds] for two policies; resample seeds (independently per policy)
    and worlds (paired) -> 95% CI of mean difference."""
    a, b = np.asarray(scores_a, np.float64), np.asarray(scores_b, np.float64)
    g = np.random.default_rng(seed)
    W = a.shape[1]
    out = np.empty(n_resamples)
    for r in range(n_resamples):
        w = g.integers(0, W, W)
        sa = g.integers(0, a.shape[0], a.shape[0])
        sb = g.integers(0, b.shape[0], b.shape[0])
        out[r] = a[sa][:, w].mean() - b[sb][:, w].mean()
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"mean": float(a.mean() - b.mean()), "ci95": [float(lo), float(hi)]}
