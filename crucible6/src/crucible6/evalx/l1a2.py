"""L1-A2: corrected evaluation of the L1-A checkpoints (Track A elementary control), defined before any scoring.

L1-A (docs/EXPERIMENT_REGISTRY.json, "L1-A-ppo_rnn-viability-v1") was marked COMPROMISED before any sealed result
was read (review crucible6/docs/reviews/M1_REVIEW.md, findings R-L1-1, R-L1-2, R-L1-3). L1-A2 re-scores the trained
L1-A checkpoints and the controls on a FRESH sealed set, with corrected metrics and a stricter rule. This module is
the single definition of that protocol; scripts/l1a2_register.py prints it as a registry entry, scripts/l1a2_score.py
refuses to score unless the registered entry carries the same protocol hash.

Metrics (computed from the world, never from learner claims; unit = an agent's FIRST episode on an evaluation world,
ending at its death or the horizon):

* ``ep_net_chem`` (co-primary) NET chemical energy acquired: the signed sum, over the agent's successful REACT
  actions, of the energy the world credited to the agent for the reaction it catalysed, i.e. ``rx_delta_e[r*]`` of
  the reaction r* the world applied, minus any excess above the agent energy cap released as heat on that REACT.
  r* is attributed exactly by replaying the world's REACT rule on the PRE-tick state (first reaction in index order
  whose reactants and catalyst are in the carry and that the agent can afford, after basal upkeep and the REACT cost)
  and is verified against the world's own outcome on every tick (``attribution_checks``: energy change, success
  flag, carry change; any mismatch makes the evaluation INVALID). Because ``rx_delta_e = mu(reactants) -
  mu(products)``, any sequence of reactions that returns the carry to its starting composition (a reaction and its
  reverse, or any longer cycle) nets exactly 0 here, and the REACT costs paid make it strictly negative for the
  agent: cycling cannot raise this metric.
* ``ep_len`` (co-primary) survival ticks (ticks alive, capped at the horizon).  With basal upkeep 1 and every
  other cost >= 0, an agent's survival obeys ``ep_len <= E0 + ep_net_chem`` exactly (checked for every
  agent-episode): WAIT-only survives exactly E0 / basal = 300 ticks, and only net chemical acquisition can exceed it.
* diagnostics only: ``ep_energy_in`` (the old L1-A co-primary: gross sum of positive per-tick energy changes),
  ``ep_energy_net``, ``ep_return``, ``ep_react_ok``, ``ep_react_tries``, ``ep_rx_gain`` / ``ep_rx_loss`` (positive /
  negative parts of ep_net_chem), ``ep_cap_spill``, ``ep_rx_reversals`` (successful REACTs that exactly undo the
  agent's previous reaction: reaction-pair cycling), per-reaction agent counts, action histograms.

Decision rule: see DECISION (numbers proposed by the evaluator, registered by the lead) and `decide`.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .. import schema
from ..config import WorldConfig

EXPERIMENT_ID = "L1-A2-ppo_rnn-viability-rescore-v1"
SUPERSEDES = "L1-A-ppo_rnn-viability-v1"
PROTOCOL_VERSION = 1

# ---------------------------------------------------------------------------------------- world, episodes, seeds
CFG = WorldConfig()                      # identical to L1-A (contract defaults); checked against the run manifests
HORIZON = CFG.horizon                    # 512
MODE = "viability"
E0 = CFG.agent_energy_init               # 300
WAIT_SURVIVAL = E0 // CFG.basal_cost     # 300 ticks: WAIT costs 0, basal upkeep 1 per tick
LEARNER_SEEDS = (0, 1, 2, 3, 4)          # the L1-A learner seeds (checkpoints seed<s>/learner.msgpack)
L1A_RUN_DIRS = ("/workspace/crucible6-runs/l1/L1A-reg-s012", "/workspace/crucible6-runs/l1/L1A-reg-s34")
L1A_TRAIN_COMMIT = "95f6d522f2e5fe9d8658ae019ff26198a273bbc3"
N_SEALED_WORLDS = 256
EVAL_EPISODES = 2                        # policy-sampling repeats per sealed world (world dynamics deterministic)
WAIT_EPISODES = 1                        # WAIT-only is deterministic
SEALED_DIR = "/root/.crucible6_sealed/l1a2"
TRAIN_SEED_RULE = (1_000_000, 512)       # L1-A training worlds: 1_000_000 + i, i < 512

# ---------------------------------------------------------------------------------------- arms
CANDIDATE = "trained"
CONTROLS = ("random", "frozen", "wait_only")
ARM_DEFS = {
    "trained": "L1-A PPO-RNN checkpoint of learner seed s (L.load of seed<s>/learner.msgpack); acts by sampling",
    "random": "uniform random over the 22 elementary actions; action-sampling seed s",
    "frozen": "Frozen(cfg, s, hp): exactly the initial weights of learner seed s, never updated; acts by sampling",
    "wait_only": "Track D inaction baseline: every agent always WAITs (deterministic); GATING control for survival "
                 "and for net energy",
}

# ---------------------------------------------------------------------------------------- metrics
PRIMARY = ("ep_net_chem", "ep_len")
DIAGNOSTIC = ("ep_energy_in", "ep_energy_net", "ep_return", "ep_react_ok", "ep_react_tries", "ep_rx_gain",
              "ep_rx_loss", "ep_cap_spill", "ep_rx_reversals")
ACC_KEYS = ("ep_net_chem", "ep_rx_gain", "ep_rx_loss", "ep_cap_spill", "ep_spill_unattributed", "ep_react_tries",
            "ep_rx_ok", "ep_rx_reversals")
CHECK_KEYS = ("energy_checked", "energy_mismatch", "ok_checked", "ok_mismatch", "carry_checked", "carry_mismatch",
              "credit_checked", "credit_mismatch")

# ---------------------------------------------------------------------------------------- decision rule
DECISION = {
    "alpha": 0.05,
    "ci": "two-sided 95% percentile interval of the hierarchical bootstrap distribution of (candidate - control)",
    "bootstrap_resamples": 10_000,
    "bootstrap_stream": "crucible6/L1-A2/bootstrap/v1",
    "min_effect": {"ep_net_chem": 25.0, "ep_len": 10.0},
    "tests": [["ep_net_chem", "random"], ["ep_net_chem", "frozen"], ["ep_net_chem", "wait_only"],
              ["ep_len", "wait_only"]],
    "multiplicity": "Holm-Bonferroni over the 4 tests",
}


def protocol() -> dict:
    """The registered content of L1-A2 that scoring depends on (hashed into the registry entry)."""
    return {
        "experiment": EXPERIMENT_ID, "protocol_version": PROTOCOL_VERSION, "supersedes": SUPERSEDES,
        "config": json.loads(CFG.to_json()), "horizon": HORIZON, "mode": MODE,
        "learner_seeds": list(LEARNER_SEEDS), "l1a_train_commit": L1A_TRAIN_COMMIT,
        "n_sealed_worlds": N_SEALED_WORLDS, "eval_episodes": EVAL_EPISODES, "wait_episodes": WAIT_EPISODES,
        "candidate": CANDIDATE, "controls": list(CONTROLS), "primary": list(PRIMARY), "decision": DECISION,
        "unit": "an agent's first episode on a sealed world (death or horizon); per-(seed, world) score = mean over "
                "the world's agents and its eval episodes",
        "policy_key_rule": "jax.random.PRNGKey(uint32 little-endian of sha256('crucible6/L1-A2/policy/<arm>/<seed>/"
                           "<episode>')[:4])",
        "sealed_seed_rule": "sha256('crucible6/L1-A2-ppo_rnn-viability-rescore-v1/sealed/<salt>/<i>')[:4] little-"
                            "endian | 2**31, first N distinct",
    }


def protocol_sha256() -> str:
    return hashlib.sha256(json.dumps(protocol(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def policy_key_int(arm: str, seed: int, episode: int) -> int:
    h = hashlib.sha256(f"crucible6/L1-A2/policy/{arm}/{int(seed)}/{int(episode)}".encode()).digest()
    return int.from_bytes(h[:4], "little")


# ======================================================================================== attribution (exact)
def _take_rows(xp, table, idx):
    """table [B, R, K], idx [B, A] -> table[b, idx[b, a], :] as [B, A, K]."""
    B, A = idx.shape
    K = table.shape[-1]
    return xp.take_along_axis(table, xp.broadcast_to(idx[:, :, None], (B, A, K)), axis=1)


def react_attribution(xp, cfg: WorldConfig, params: dict, state: dict, actions) -> dict:
    """Exact attribution of every agent's REACT outcome for one tick, from the PRE-tick state (batched [B, ...]).

    Replays INTERFACE_CONTRACTS 3.1 step 1-2 for the acting agent only, which is exact because an agent's carry and
    energy can be changed during steps 1-2 only by its own upkeep and its own action: basal = min(basal_cost, e),
    the REACT cost is charged iff e - basal >= react_cost, then r* = the first reaction (index order, rx_valid) whose
    reactants are in the carry, whose catalyst (if any) is carried and with e' + rx_delta_e[r] >= 0; the excess above
    agent_energy_cap after a charged REACT is released as heat. `params` may be jaxb-padded (rx_valid) or unpadded
    (every reaction valid). Returns int arrays [B, A] (and [B, A, K] for the carry change):

    tried, pay, ok, r_star (-1 if none), de_star, spill, credited (= de_star - spill when ok, else 0),
    spill_unattributed (excess released on a charged REACT that applied no reaction; 0 in the valid state domain),
    dcarry (products - reactants of r*), expected_denergy (the agent's energy change over the tick).
    """
    i64 = xp.int64
    reac = xp.asarray(params["rx_reactants"]).astype(i64)              # [B, R, K]
    prod = xp.asarray(params["rx_products"]).astype(i64)
    cat = xp.asarray(params["rx_catalyst"]).astype(i64)                # [B, R]
    de = xp.asarray(params["rx_delta_e"]).astype(i64)                  # [B, R]
    B, R, K = reac.shape
    valid = (xp.asarray(params["rx_valid"]) != 0) if "rx_valid" in params else xp.ones((B, R), bool)
    carry = xp.asarray(state["agent_carry"]).astype(i64)               # [B, A, K]
    e = xp.asarray(state["agent_energy"]).astype(i64)                  # [B, A]
    alive = xp.asarray(state["agent_alive"]) != 0
    a = xp.asarray(actions).astype(i64)
    A = e.shape[1]

    basal = xp.where(alive, xp.minimum(i64(cfg.basal_cost), e), 0)
    e1 = e - basal
    tried = alive & (a == schema.a_react(cfg))
    pay = tried & (e1 >= cfg.react_cost)
    e1p = xp.where(pay, e1 - cfg.react_cost, e1)
    if R == 0:
        z = xp.zeros((B, A), i64)
        ok = xp.zeros((B, A), bool)
        r_star = z - 1
        de_star = z
        dcarry = xp.zeros((B, A, K), i64)
        rs = z
    else:
        has_cat = cat >= 0
        cat_c = xp.clip(cat, 0, K - 1)
        carry_cat = xp.take_along_axis(carry, xp.broadcast_to(cat_c[:, None, :], (B, A, R)), axis=2)   # [B, A, R]
        enough = xp.all(carry[:, :, None, :] >= reac[:, None, :, :], axis=-1)
        feas = (valid[:, None, :] & enough & ((~has_cat[:, None, :]) | (carry_cat >= 1))
                & (e1p[:, :, None] + de[:, None, :] >= 0))
        ok = pay & xp.any(feas, axis=-1)
        rs = xp.argmax(feas, axis=-1).astype(i64)                     # first feasible reaction
        r_star = xp.where(ok, rs, -1)
        de_star = xp.where(ok, xp.take_along_axis(de, rs, axis=1), 0)
        dcarry = xp.where(ok[:, :, None], _take_rows(xp, prod - reac, rs), 0)
    e2 = e1p + de_star
    spill = xp.where(pay, xp.maximum(e2 - cfg.agent_energy_cap, 0), 0)
    credited = xp.where(ok, de_star - spill, 0)
    return {"tried": tried, "pay": pay, "ok": ok, "r_star": r_star, "rs": rs, "de_star": de_star, "spill": spill,
            "credited": credited, "spill_unattributed": xp.where(ok, 0, spill), "dcarry": dcarry,
            "expected_denergy": -basal - xp.where(pay, cfg.react_cost, 0) + de_star - spill}


def zeros_acc(xp, B: int, A: int, R: int) -> dict:
    acc = {k: xp.zeros((B, A), xp.int32) for k in ACC_KEYS}
    acc["rx_counts"] = xp.zeros((B, A, max(R, 1)), xp.int32)
    acc["last_r"] = xp.full((B, A), -1, xp.int32)
    acc["checks"] = {k: xp.zeros((), xp.int64) for k in CHECK_KEYS}
    return acc


def update_acc(xp, params: dict, acc: dict, att: dict, s_prev: dict, info: dict, e0_prev, s_next=None) -> dict:
    """Accumulate one tick into the per-agent episode accumulators and verify the attribution against the world.

    * energy check (every tick, every world): the agent's energy after the tick is e0 + info["ep_energy_net"]
      (VecEnv reports it before any auto-reset), so its change must equal att["expected_denergy"];
    * success-flag and carry checks: on worlds that did not reset this tick (their post-tick state is `s_next`):
      agent_last_ok must equal att["ok"], and for agents still alive the carry change must equal att["dcarry"].
    The caller resets the accumulators of worlds that reset (`reset_acc`)."""
    i64 = xp.int64
    tried, ok = att["tried"], att["ok"]
    # ONE definition of the credited chemical energy (EL-C6): the environment's `intake` term
    # (crucible6.env.signals.intake_energy, reported per tick by VecEnv as info["chem_step"], computed before any
    # auto-reset). This module's pre-tick attribution is kept as an independent cross-check: every tick where the two
    # differ counts as a credit_mismatch, and any mismatch makes the evaluation INVALID (`validity`).
    if "chem_step" in info:
        cred = xp.round(xp.asarray(info["chem_step"])).astype(xp.int32)
    else:                                       # callers without the VecEnv info (unit tests of this function)
        cred = att["credited"].astype(xp.int32)
    reac = xp.asarray(params["rx_reactants"]).astype(i64)
    prod = xp.asarray(params["rx_products"]).astype(i64)
    R = reac.shape[1]
    new = dict(acc)
    new["ep_net_chem"] = acc["ep_net_chem"] + cred
    new["ep_rx_gain"] = acc["ep_rx_gain"] + xp.maximum(cred, 0)
    new["ep_rx_loss"] = acc["ep_rx_loss"] + xp.minimum(cred, 0)
    new["ep_cap_spill"] = acc["ep_cap_spill"] + xp.where(ok, att["spill"], 0).astype(xp.int32)
    new["ep_spill_unattributed"] = acc["ep_spill_unattributed"] + att["spill_unattributed"].astype(xp.int32)
    new["ep_react_tries"] = acc["ep_react_tries"] + tried.astype(xp.int32)
    new["ep_rx_ok"] = acc["ep_rx_ok"] + ok.astype(xp.int32)
    if R:
        last = acc["last_r"].astype(i64)
        lc = xp.clip(last, 0, R - 1)
        rs = att["rs"]
        rev = (ok & (last >= 0) & xp.all(_take_rows(xp, reac, rs) == _take_rows(xp, prod, lc), axis=-1)
               & xp.all(_take_rows(xp, prod, rs) == _take_rows(xp, reac, lc), axis=-1))
        new["ep_rx_reversals"] = acc["ep_rx_reversals"] + rev.astype(xp.int32)
        onehot = (xp.arange(R)[None, None, :] == rs[:, :, None]) & ok[:, :, None]
        new["rx_counts"] = acc["rx_counts"] + onehot.astype(xp.int32)
        new["last_r"] = xp.where(ok, rs, last).astype(xp.int32)
    # ---- checks against the world's own outcome
    e_prev = xp.asarray(s_prev["agent_energy"]).astype(i64)
    e_after = xp.asarray(e0_prev).astype(i64) + xp.round(xp.asarray(info["ep_energy_net"])).astype(i64)
    ch = dict(acc["checks"])
    if "chem_step" in info:
        alive_prev = xp.asarray(s_prev["agent_alive"]) != 0
        ch["credit_checked"] = ch["credit_checked"] + xp.sum(alive_prev).astype(i64)
        ch["credit_mismatch"] = ch["credit_mismatch"] + xp.sum(alive_prev & (cred != att["credited"].astype(xp.int32))
                                                               ).astype(i64)
    bad_e = tried & ((e_after - e_prev) != att["expected_denergy"])
    ch["energy_checked"] = ch["energy_checked"] + xp.sum(tried).astype(i64)
    ch["energy_mismatch"] = ch["energy_mismatch"] + xp.sum(bad_e).astype(i64)
    if s_next is not None:
        keep = tried & ~xp.asarray(info["world_done"])[:, None]
        ok_world = xp.asarray(s_next["agent_last_ok"]) != 0
        ch["ok_checked"] = ch["ok_checked"] + xp.sum(keep).astype(i64)
        ch["ok_mismatch"] = ch["ok_mismatch"] + xp.sum(keep & (ok_world != ok)).astype(i64)
        keep_c = keep & (xp.asarray(s_next["agent_alive"]) != 0)
        dc = xp.asarray(s_next["agent_carry"]).astype(i64) - xp.asarray(s_prev["agent_carry"]).astype(i64)
        ch["carry_checked"] = ch["carry_checked"] + xp.sum(keep_c).astype(i64)
        ch["carry_mismatch"] = ch["carry_mismatch"] + xp.sum(keep_c & xp.any(dc != att["dcarry"], axis=-1)).astype(i64)
    new["checks"] = ch
    return new


def episode_info(acc: dict) -> dict:
    """The accumulators as VecEnv-style info entries (episode totals so far)."""
    out = {k: acc[k] for k in ACC_KEYS}
    out["ep_rx_counts"] = acc["rx_counts"]
    return out


def reset_acc(xp, acc: dict, world_done) -> dict:
    wd = xp.asarray(world_done)
    out = dict(acc)
    for k in ACC_KEYS:
        out[k] = xp.where(wd[:, None], 0, acc[k]).astype(xp.int32)
    out["rx_counts"] = xp.where(wd[:, None, None], 0, acc["rx_counts"]).astype(xp.int32)
    out["last_r"] = xp.where(wd[:, None], -1, acc["last_r"]).astype(xp.int32)
    return out


# ======================================================================================== statistics
_M64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15


def mix64_py(z: int) -> int:
    """SplitMix64 finaliser (pure Python reference, used by the golden test)."""
    z &= _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return z ^ (z >> 31)


def _mix64(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.uint64)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def stream_base(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")


def resample_indices(stream: str, n_resamples: int, n: int) -> np.ndarray:
    """[n_resamples, n] indices in [0, n): SplitMix64 counter stream (state_c = base + (c + 1) * gamma, c = r * n + j)
    of sha256(stream), reduced mod n. Fully specified, independent of numpy's generators."""
    c = np.arange(n_resamples * n, dtype=np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        z = np.uint64(stream_base(stream)) + c * np.uint64(_GAMMA)
    return (_mix64(z) % np.uint64(n)).astype(np.int64).reshape(n_resamples, n)


def _counts(idx: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((idx.shape[0], n), np.float64)
    np.add.at(out, (np.repeat(np.arange(idx.shape[0]), idx.shape[1]), idx.ravel()), 1.0)
    return out


def hierarchical_replicates(scores: dict, n_resamples: int, stream: str) -> dict:
    """Bootstrap replicates of every arm's grand mean. scores: arm -> [S_arm, W] per-(seed, world) scores (same
    world order for every arm). Each replicate resamples the W worlds with replacement (the SAME world draw for every
    arm: paired by world) and, independently per arm, its S_arm seeds with replacement; the arm's replicate is the mean
    over the drawn seeds and worlds. Returns arm -> [n_resamples]."""
    W = {np.asarray(v).shape[1] for v in scores.values()}
    if len(W) != 1:
        raise ValueError(f"arms disagree on the number of worlds: {W}")
    W = W.pop()
    mw = _counts(resample_indices(f"{stream}/worlds", n_resamples, W), W)          # [n, W]
    out = {}
    for arm, x in scores.items():
        x = np.asarray(x, np.float64)
        S = x.shape[0]
        cs = _counts(resample_indices(f"{stream}/seeds/{arm}", n_resamples, S), S)  # [n, S]
        out[arm] = np.sum((cs @ x) * mw, axis=1) / (S * W)
    return out


def holm(pvals: dict, alpha: float) -> dict:
    """Holm-Bonferroni step-down: name -> (adjusted p, rejected)."""
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out, running, stop = {}, 0.0, False
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        rej = (not stop) and adj < alpha
        stop = stop or not rej
        out[k] = (adj, rej)
    return out


def per_world_scores(ev: dict, metric: str) -> np.ndarray:
    """ev[metric]: [K, W, A] (episodes, worlds, agents) with ev["recorded"] -> [W] mean over recorded episodes and
    agents (every agent-episode is recorded in a valid evaluation)."""
    m = np.asarray(ev["recorded"], np.float64)
    if metric == "beyond_wait":
        x = (np.asarray(ev["ep_len"], np.float64) > WAIT_SURVIVAL).astype(np.float64)
    else:
        x = np.asarray(ev[metric], np.float64)
    return (x * m).sum(axis=(0, 2)) / np.maximum(m.sum(axis=(0, 2)), 1.0)


def decide(scores: dict, decision: dict = DECISION, candidate: str = CANDIDATE) -> dict:
    """Apply the preregistered rule. scores: metric -> arm -> [S_arm, W] per-(seed, world) scores.

    For every test (metric m, control c): delta = mean(candidate) - mean(c), margin = min_effect[m];
    replicates from `hierarchical_replicates`; ci95 = 2.5/97.5 percentiles of the replicate deltas; one-sided
    bootstrap p for H0: delta <= margin is (1 + #{delta* - margin <= 0}) / (n + 1); Holm over the tests.
    A test passes iff its Holm-adjusted p < alpha AND ci95[0] - margin > 0. PASS iff every test passes."""
    n = int(decision["bootstrap_resamples"])
    alpha = float(decision["alpha"])
    reps = {m: hierarchical_replicates(scores[m], n, f"{decision['bootstrap_stream']}/{m}")
            for m in sorted({t[0] for t in decision["tests"]})}
    tests, pvals = {}, {}
    for m, c in decision["tests"]:
        name = f"{m}_vs_{c}"
        margin = float(decision["min_effect"][m])
        cand, ctrl = np.asarray(scores[m][candidate], np.float64), np.asarray(scores[m][c], np.float64)
        d = reps[m][candidate] - reps[m][c]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = float((1 + np.sum(d - margin <= 0)) / (n + 1))
        pvals[name] = p
        per_seed = (cand.mean(axis=1) - ctrl.mean()).tolist()
        tests[name] = {"metric": m, "control": c, "candidate_mean": float(cand.mean()), "control_mean": float(ctrl.mean()),
                       "delta": float(cand.mean() - ctrl.mean()), "margin": margin, "ci95": [float(lo), float(hi)],
                       "ci95_lo_minus_margin": float(lo - margin), "p_one_sided": p,
                       "per_candidate_seed_delta": per_seed,
                       "n_seeds": {"candidate": int(cand.shape[0]), "control": int(ctrl.shape[0])},
                       "n_worlds": int(cand.shape[1])}
    adj = holm(pvals, alpha)
    for name, t in tests.items():
        t["p_holm"], rej = adj[name]
        t["pass"] = bool(rej and t["ci95_lo_minus_margin"] > 0)
    verdict = "PASS" if all(t["pass"] for t in tests.values()) else "FAIL"
    return {"verdict": verdict, "candidate": candidate, "alpha": alpha, "bootstrap_resamples": n, "tests": tests}


def scores_from_evals(evals: dict, metrics=PRIMARY) -> dict:
    """evals: arm -> list over seeds of ev dicts ([K, W, A] arrays) -> metric -> arm -> [S, W]."""
    return {m: {arm: np.stack([per_world_scores(ev, m) for ev in evs]) for arm, evs in evals.items()}
            for m in metrics}


def validity(evals: dict, checks: dict) -> dict:
    """Validity preconditions of a scoring (any failure -> INVALID, not PASS/FAIL): every agent-episode recorded,
    zero attribution mismatches, the survival bound ep_len * basal <= E0 + ep_net_chem in every agent-episode."""
    recorded = all(bool(np.all(ev["recorded"])) for evs in evals.values() for ev in evs)
    mism = {k: int(v) for k, v in checks.items() if k.endswith("mismatch")}
    viol = 0
    for evs in evals.values():
        for ev in evs:
            m = np.asarray(ev["recorded"], bool)
            lhs = np.asarray(ev["ep_len"], np.int64) * CFG.basal_cost
            rhs = E0 + np.asarray(ev["ep_net_chem"], np.int64)
            viol += int(np.sum(m & (lhs > rhs)))
    ok = recorded and all(v == 0 for v in mism.values()) and viol == 0
    return {"valid": bool(ok), "all_recorded": recorded, "attribution_mismatches": mism,
            "checked": {k: int(v) for k, v in checks.items() if k.endswith("checked")},
            "survival_bound_violations": viol}
