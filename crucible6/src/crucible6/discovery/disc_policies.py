"""CALIBRATION-ONLY adversarial policies for the Family A D3 verifier (protocol sections 4.4 and 8.6). None of them is
ever a discovery; each is labelled, with the check expected to reject it, before any calibration run
(disc_power.CASES).

Fused (learn.base functional API, run by the rollout engine like a learner; observation-free open-loop statistics):
* `TriggerSpam` ("accidental high rate"): every tick, with probability p_trigger one of the type's trigger actions
  (disc_variants.trigger_actions), with probability p_grasp a GRASP of a uniformly drawn species, otherwise a uniform
  action. It produces the effect by action frequencies alone, so the contingency-shuffled replay of its own actions
  reproduces its rate: expected REJECTED by reproducibility.
* `Cycler` ("cycling / reward-hacking pattern"): a fixed open-loop cycle GRASP(k) for every k, APPLY_HEAT x 3,
  RELEASE(k) for every k, REACT, MOVE, TURN_R, offset per actor. It moves matter in and out of cells, heats and
  reacts on a schedule; under the signed intake credit a reaction and its reverse cannot raise the metric, and matter
  moved by the agent itself is netted out of the cell-firing detector. Expected REJECTED by reproducibility.

Scripted (a gen.disc.controllers.Run controller, run as a disc_metric.ControllerArm of kind "sitter"):
* `Sitter` ("effect from passive dynamics"): observation-only; it walks to the remembered cell holding the most
  matter (at least `min_units` units) and WAITs facing it until the episode ends. On disc_variants.passive_set worlds
  the law fires there without any agent action, and the proximity attribution credits the sitter. Expected REJECTED
  by intervention (the learner-level trigger-action ablation leaves its effect intact; the world-level lab null
  manifests too).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .. import schema
from .disc_variants import trigger_actions
from .reference_policies import _Ref

F32 = jnp.float32


class TriggerSpam(_Ref):
    name = "trigger_spam"
    calibration_reference = False            # an adversary posing as a learner

    def __init__(self, cfg, mtype: str, p_trigger: float = 0.5, p_grasp: float = 0.25, seed: int = 0):
        super().__init__(cfg, seed)
        self.trig = jnp.asarray(trigger_actions(cfg, mtype), jnp.int32)
        self.K = cfg.chemistry.n_species
        self.p_t, self.p_g = float(p_trigger), float(p_grasp)

    def initial_hidden(self, n):
        return jnp.zeros((n, 1), F32)

    def policy_step(self, params, hidden, obs, first, key):
        n = obs["grid"].shape[0]
        k1, k2, k3, k4 = jax.random.split(key, 4)
        u = jax.random.uniform(k1, (n,))
        trig = self.trig[jax.random.randint(k2, (n,), 0, self.trig.shape[0])]
        grasp = schema.a_grasp(self.cfg, 0) + jax.random.randint(k3, (n,), 0, self.K)
        uni = jax.random.randint(k4, (n,), 0, self.n_actions)
        a = jnp.where(u < self.p_t, trig, jnp.where(u < self.p_t + self.p_g, grasp, uni)).astype(jnp.int32)
        z = jnp.zeros((n,), F32)
        return hidden, a, z, z


def cycle(cfg) -> np.ndarray:
    K = cfg.chemistry.n_species
    seq = ([schema.a_grasp(cfg, k) for k in range(K)] + [schema.a_heat(cfg)] * 3
           + [schema.a_release(cfg, k) for k in range(K)] + [schema.a_react(cfg), schema.A_MOVE, schema.A_TURN_R])
    return np.asarray(seq, np.int32)


class Cycler(_Ref):
    name = "cycler"
    calibration_reference = False

    def __init__(self, cfg, seed: int = 0):
        super().__init__(cfg, seed)
        self.seq = jnp.asarray(cycle(cfg))

    def initial_hidden(self, n):
        return jnp.zeros((n, 1), F32)

    def policy_step(self, params, hidden, obs, first, key):
        n = obs["grid"].shape[0]
        L = self.seq.shape[0]
        t = hidden[:, 0].astype(jnp.int32)
        a = self.seq[(t + 5 * jnp.arange(n)) % L]
        z = jnp.zeros((n,), F32)
        return hidden + 1.0, a.astype(jnp.int32), z, z


def _sitter_class():
    from ..gen.disc import controllers as CT

    class Sitter(CT.ObsExperimenter):
        """See the module docstring. Uses only the experimenter's own observation map (ObsView / Memory)."""

        def __init__(self, cfg, params, state0, record, slot, min_units: int = 10, **kw):
            super().__init__(cfg, params, state0, record, slot, protocols=(), **kw)
            self.min_units = int(min_units)

        def experiment(self) -> dict:
            WAIT = self.ax.WAIT
            found = False
            for _ in range(8):
                if self.run.done():
                    break
                mem = self.mem
                tot = mem.matter.sum(-1) if mem.matter.ndim == 3 else None
                big = None if tot is None else int(tot[mem.known].max(initial=0))
                thr = max(self.min_units, big or 0)
                if big is not None and big >= self.min_units:
                    found = self.approach(lambda m, thr=thr: int(m.sum()) >= thr, max_steps=48)
                    if found:
                        break
                for _ in range(6):
                    if self.run.done():
                        break
                    self.explore_step(self.view())
            while not self.run.done():
                self.act(WAIT)
            return dict(self.result(), sat=bool(found))

    return Sitter


# ------------------------------------------------------------------------------------------------ E2 reference v2
REF_V2 = {"name": "obs_only_v2", "episodes_per_world": 4, "order": "per-episode random species preference "
          "(sha256 of '<label>/<world>/<slot>/<episode>/<species>')", "heat_plateau_window": 6,
          "heat_plateau_min_rise": 2, "reserve": "heat_units (8)", "label": "crucible6/discovery/e2/ref-v2",
          "declared": "E2, after the A2-thermal diagnosis (docs/status/DX_E2_DIAGNOSIS.md)"}


def _ref_v2_class():
    import hashlib

    import numpy as np

    from ..gen.disc import controllers as CT

    class ObsReferenceV2(CT.ObsExperimenter):
        """CALIBRATION reference v2 (never a discovery): WS-FAM's observation-only experimenter with three declared
        changes (REF_V2): (1) the species it tries are ordered by a per-episode random preference (a declared hash
        stream keyed by the evaluator's world alias, slot and episode index; observation-only: it permutes which
        seen species it tries first, never which is the cause); (2) heat_watch gives up only when the front heat rose
        by less than 2 over the last 6 heats (the base rule: over 2); (3) its energy reserve is one heat's cost."""

        def __init__(self, cfg, params, state0, record, slot, order_key: str = "", **kw):
            kw.setdefault("reserve", int(cfg.heat_units))
            super().__init__(cfg, params, state0, record, slot, **kw)
            self.order_key = str(order_key)

        def _pref(self, k: int) -> int:
            h = hashlib.sha256(f"{REF_V2['label']}/{self.order_key}/{int(k)}".encode()).digest()
            return int.from_bytes(h[:8], "little")

        def order(self) -> list:
            return sorted(self.seen_order, key=self._pref)

        def heat_watch(self, m0, start, proto, species, heat_max=None):
            w = int(REF_V2["heat_plateau_window"])
            v0 = self.view()
            hist = [int(v0.heat[v0.front()])]
            for i in range(self.heat_max if heat_max is None else int(heat_max)):
                if not self.budget_ok():
                    return False
                self.act(self.ax.HEAT)
                v = self.view()
                hist.append(int(v.heat[v.front()]))
                if not np.array_equal(v.matter[v.front()], m0):
                    self.claim(start, proto, species, heats=i + 1, front_heat=hist[-1])
                    return True
                if len(hist) > w and hist[-1] - hist[-1 - w] < int(REF_V2["heat_plateau_min_rise"]):
                    return False
            return False

    return ObsReferenceV2


def __getattr__(name):
    if name == "Sitter":
        return _sitter_class()
    if name == "ObsReferenceV2":
        return _ref_v2_class()
    raise AttributeError(name)
