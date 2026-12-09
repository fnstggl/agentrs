"""Controlled decision tasks for REHAB-C on REHAB-A's sealed evaluator (camrehab.envs.Evaluator, imported read-only).

REHAB-A's caveat (cam_rehab/A/RESULTS.md §4.3): its tasks are almost Markov in the current observation, so
integrating history (the ExperientialCore's job) is rarely needed. REHAB-C adds tasks where it is needed:

    markov     REHAB-A's informative task, unchanged (one task family per seed, verification lag 2)
    recurring  two silent regimes of the same task family that RECUR in blocks during learning (R0 R1 R0 R1 ...):
               in R1 every action's effect is reversed (a_eff = -a), so the best proposal under R0 is a bad one under
               R1. The family label the learner receives is the same in both regimes (no task id, no boundary). The
               regime is identifiable only from history: within an episode from the observed effect of the agent's
               own earlier actions, across episodes from the recent stream. Held-out evaluation covers both regimes.
    delayed    delayed action effects: an action takes effect one decision later (clr.worlds WorldSpec(delay=1): the
               transition observed after decision t is caused by decision t-1), so the verified outcome of decision t
               reflects the previous decision and the consequence of decision t is only seen in later outcomes;
               verification lag 4 decisions. Credit assignment needs the history (previous action) or multi-step
               returns.
    sparse     REHAB-A's live-like regime (objective beyond the state clip: success impossible)

The evaluator keeps every private quantity (world, variants, regime schedule, sealed seeds, true values, scores). The
learner receives exactly the same public events as in REHAB-A (goal vector, noisy observations, proposals, verified
outcomes of its own decisions, the family label).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from camrehab.envs import N_OBS, EnvConfig, Evaluator, _seed
from clr.worlds import WorldFamily, WorldSpec

PUBLIC_LABEL = "task"

TASKS: Dict[str, Dict[str, Any]] = {
    "markov": {"regime": "informative", "delay": 0, "verify_lag": 2, "n_regimes": 1},
    "recurring": {"regime": "informative", "delay": 0, "verify_lag": 2, "n_regimes": 2},
    "delayed": {"regime": "informative", "delay": 1, "verify_lag": 4, "n_regimes": 1},
    "sparse": {"regime": "sparse", "delay": 0, "verify_lag": 2, "n_regimes": 1},
    # stretch of exact zeros, then rare binary successes (ADV-CAM O2; CAM's live regime then a working action):
    # regime 0 = objectives beyond the state clip (every verified outcome is 0), regime 1 = reachable but distant
    # objectives (|tau - s0_j| in [delta_lo, delta_hi] below); the verified "new" label is the success itself
    "silent_rare": {"regime": "informative", "delay": 0, "verify_lag": 2, "n_regimes": 2, "delta": (1.2, 1.6),
                    "binary": True, "schedule": (0, 0, 1, 1), "eval_regimes": (1,)},
}


class TaskEvaluator(Evaluator):
    """REHAB-A's sealed Evaluator with optional silent regimes (action-effect reversal) and delayed action effects.
    ``set_regime(r)`` is called by the experiment script between learning blocks (private; never sent)."""

    def __init__(self, task: str, sealed_seed: int, family_offset: int = 0, world_seed: int = 0, n_families: int = 1,
                 withhold_label: bool = True):
        spec = TASKS[task]
        cfg = EnvConfig(regime=spec["regime"], verify_lag=spec["verify_lag"], world_seed=world_seed)
        if "delta" in spec:
            cfg.delta_lo, cfg.delta_hi = spec["delta"]
        self.binary = bool(spec.get("binary", False))
        self.reachable_switch = "schedule" in spec
        super().__init__(cfg, n_families=n_families, sealed_seed=sealed_seed, family_offset=family_offset)
        self.task = task
        self.delay = int(spec["delay"])
        self.n_regimes = int(spec["n_regimes"])
        if self.delay:
            ws = WorldSpec(n_state=N_OBS, n_action=2, n_hidden=0, n_mech=cfg.n_mech, leak=cfg.leak, noise=cfg.noise,
                           clip=3.0, seed=cfg.world_seed, delay=self.delay)
            self.world = WorldFamily(ws)          # same structure / library / variants as delay 0 (same seeds)
            self.ctrl = [j for j in range(N_OBS) if any(p >= N_OBS for p in self.world.parents[j])]
            pool = self.world.make_variants(64, seed=_seed("variants", cfg.world_seed))
            self.variants = pool[family_offset:family_offset + n_families]
        # the family label is withheld from every learner (coordinator / ADV-CAM O1): the public label is constant,
        # so episode ids, validation splits, strata, anchors and retention sets carry no family / regime information
        self.private_labels = list(self.labels)
        self.withhold_label = bool(withhold_label)
        if withhold_label:
            self.labels = [PUBLIC_LABEL] * self.n_families
        self.cur_regime = 0
        self._force_regime: Optional[int] = None
        self.regime_log: List[dict] = []

    # ------------------------------------------------------------------------------------------------ private control
    def set_regime(self, r: int) -> None:
        assert 0 <= r < self.n_regimes
        self.cur_regime = int(r)
        self.regime_log.append({"tick": self.tick, "ep_counter": self.ep_counter, "regime": int(r)})

    def _episode_params(self, fam: int, rng: np.random.Generator) -> dict:
        p = super()._episode_params(fam, rng)
        p["s0"] = np.asarray(p["s0"])[:N_OBS]          # (with delay the sampled full state also holds the queue)
        p["regime"] = self.cur_regime if self._force_regime is None else self._force_regime
        if self.reachable_switch and p["regime"] == 0:        # silent phase: same draw, mapped beyond the state clip
            c = self.cfg
            frac = (abs(p["tau"] - float(p["s0"][p["j"]])) - c.delta_lo) / max(1e-9, c.delta_hi - c.delta_lo)
            p["tau"] = p["dir"] * (3.2 + 0.4 * float(np.clip(frac, 0, 1)))
            p["goal"] = p["goal"].copy()
            p["goal"][N_OBS] = p["tau"]
        return p

    def sign(self, regime: int) -> float:
        return -1.0 if (regime == 1 and not self.reachable_switch) else 1.0

    def _outcome(self, p: dict, s: np.ndarray, s_next: np.ndarray) -> dict:
        o = super()._outcome(p, s, s_next)
        if self.binary:
            o["new"] = o["success"]
        return o

    # ------------------------------------------------------------------------------------------------ episodes
    def _episode(self, h, p: dict, ep_id: str, learning: bool) -> dict:
        """As Evaluator._episode, with the regime's action transform and the world's action delay."""
        c = self.cfg
        rng = np.random.default_rng(p["noise_seed"])
        mech = self.variants[p["fam"]]
        sg = self.sign(p["regime"])
        S = np.zeros((1, self.world.n_full))
        S[0, :N_OBS] = p["s0"]
        obs = (S[0, :N_OBS] + c.obs_noise * rng.standard_normal(N_OBS)).astype(np.float32)
        h.call("begin_episode", {"episode_id": ep_id, "family": self.labels[p["fam"]], "goal": p["goal"],
                                 "obs": obs, "time": float(self.tick * 60.0)})
        ret, steps, success = 0.0, 0, 0.0
        for t in range(c.horizon):
            d = h.call("decide", {"cands": p["props"][t], "time": float(self.tick * 60.0)})
            a = p["props"][t][int(d["index"])] * sg
            S2 = self.world.step(mech, S, a[None], rng=rng)
            out = self._outcome(p, S[0, :N_OBS], S2[0, :N_OBS])
            S = S2
            obs = (S[0, :N_OBS] + c.obs_noise * rng.standard_normal(N_OBS)).astype(np.float32)
            self.tick += 1
            steps = t + 1
            self.pending.append({"episode_id": ep_id, "t": t, "due": self.tick + c.verify_lag - 1, **out})
            h.call("result", {"obs": obs, "time": float(self.tick * 60.0 - 30.0)})
            self._deliver(h)
            if out["success"] > 0:
                ret, success = c.gamma ** t, 1.0
                break
        h.call("end_episode", {"episode_id": ep_id, "steps": steps})
        return {"success": success, "return": ret, "steps": steps, "regime": int(p["regime"])}

    def heldout_eval(self, h, family: int, n_episodes: int = 24, key: str = "eval", policy: str = "ordinary",
                     regime: Optional[int] = None) -> dict:
        r = self.cur_regime if regime is None else int(regime)
        self._force_regime = r
        try:
            k = key if self.n_regimes == 1 else f"{key}-r{r}"
            out = super().heldout_eval(h, family, n_episodes, key=k, policy=policy)
        finally:
            self._force_regime = None
        out["regime"] = r
        return out

    # ------------------------------------------------------------------------------------------------ ground truth
    def _step_full(self, fam: int, S: np.ndarray, A: np.ndarray, sg: float) -> np.ndarray:
        """Noise-free true transition of one FULL state S (n_full,) under each action row of A (k, 2)."""
        SS = np.repeat(np.asarray(S, float)[None], len(A), 0)
        return self.world.step(self.variants[fam], SS, np.asarray(A, float) * sg, noise=False)

    def greedy_full(self, fam: int, p: dict, S: np.ndarray, t: int) -> int:
        """True-model planner on full states (handles the action queue): an immediately successful candidate if any,
        else the candidate whose best depth-2 continuation (over the actual next proposals) moves s_j furthest in the
        goal direction. Equals REHAB-A's greedy_index when delay = 0 and the regime is R0."""
        c, j, dr = self.cfg, p["j"], p["dir"]
        sg = self.sign(p["regime"])
        S1 = self._step_full(fam, S, p["props"][t], sg)
        succ = dr * (S1[:, j] - p["tau"]) >= 0
        if succ.any():
            return int(np.argmax(succ))
        if t + 1 >= c.horizon:
            return int(np.argmax(dr * S1[:, j]))
        sc = np.array([np.max(dr * self._step_full(fam, S1[i], p["props"][t + 1], sg)[:, j]) for i in range(len(S1))])
        return int(np.argmax(sc))

    def references(self, family: int, n_episodes: int, key: str) -> dict:
        ck = (family, n_episodes, key, self._force_regime)
        if ck in self._oracle_cache:
            return self._oracle_cache[ck]
        c = self.cfg
        rng = np.random.default_rng(_seed(self.sealed, key, family))
        out = {"random_return": 0.0, "oracle_return": 0.0, "random_success": 0.0, "oracle_success": 0.0}
        for i in range(n_episodes):
            p = self._episode_params(family, rng)
            sg = self.sign(p["regime"])
            for pol in ("random", "oracle"):
                r2 = np.random.default_rng(p["noise_seed"])
                S = np.zeros((1, self.world.n_full))
                S[0, :N_OBS] = p["s0"]
                prng = np.random.default_rng(_seed("refpol", i, pol))
                for t in range(c.horizon):
                    k = int(prng.integers(c.n_cand)) if pol == "random" else self.greedy_full(family, p, S[0], t)
                    S2 = self.world.step(self.variants[family], S, (p["props"][t][k] * sg)[None], rng=r2)
                    o = self._outcome(p, S[0, :N_OBS], S2[0, :N_OBS])
                    S = S2
                    if o["success"] > 0:
                        out[f"{pol}_return"] += c.gamma ** t / n_episodes
                        out[f"{pol}_success"] += 1.0 / n_episodes
                        break
        self._oracle_cache[ck] = out
        return out

    def describe(self) -> dict:
        """Private description for the result files (never sent to the learner)."""
        return {"task": self.task, "delay": self.delay, "n_regimes": self.n_regimes, "env": self.cfg.to_dict(),
                "family": self.private_labels, "public_label": self.labels[0],
                "variants": [v.tolist() for v in self.variants], "ctrl": list(self.ctrl),
                "parents_x": self.world.parent_sets(), "regime_log": list(self.regime_log)}


def make_evaluator(task: str, sealed_seed: int, family_offset: int = 0, n_families: int = 1,
                   withhold_label: bool = True):
    if task == "labworld":
        from .labtask import LabTaskEvaluator
        return LabTaskEvaluator(sealed_seed, family_offset, target=30, n_families=n_families)
    return TaskEvaluator(task, sealed_seed, family_offset, n_families=n_families, withhold_label=withhold_label)


def eval_regimes(task: str) -> tuple:
    if task == "labworld":
        return (0, 1)
    return tuple(TASKS[task].get("eval_regimes", range(TASKS[task]["n_regimes"])))


def learning_schedule(task: str, n_episodes: int, block: int) -> List[int]:
    """Regime of each learning block (blocks of ``block`` episodes): recurring = R0 R1 R0 R1 ...; else all R0."""
    nb = n_episodes // block
    if task == "labworld":
        return [0 if b < nb // 2 else 1 for b in range(nb)]          # LabWorld's own mechanism change at mid-stream
    if "schedule" in TASKS[task]:
        sch = list(TASKS[task]["schedule"])
        return [sch[min(b * len(sch) // nb, len(sch) - 1)] for b in range(nb)]
    if TASKS[task]["n_regimes"] == 1:
        return [0] * nb
    return [b % 2 for b in range(nb)]
