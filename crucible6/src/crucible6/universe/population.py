"""The learner side of a Mode B universe: the minds that drive the agent slots (docs/UNIVERSE_MODE_B.md 4, 5, 9).

    pop = Population(cfg, slots=("ppo", "ppo", "random"), seed=0, hp=PPOHParams(n_steps=64))
    a, u = pop.act(obs, first, acting_seed)          # obs = packed v5 {"grid": [A, V, V, C], "vec": [A, D]}
    report = pop.observe(reward, done, valid, obs_next, first_next)   # an UpdateReport dict every T rows, else None
    pop.replace(slot, mind_seed)                     # newcomer: a fresh mind in that slot (declared condition)
    blob = pop.save(); pop.load(blob)                # only at update boundaries (no half rollout)

LEARNER ISOLATION (contract v5 1, 2.4): this module receives only the packed v5 observation (checked with
ObservationLayout.check_packed), the episode-start flags, an opaque acting seed, and after a tick the declared reward,
`done` and the `valid` (active) mask. Its update batches carry only env.experience.LEARNER_BATCH_KEYS. It never sees
params, world state, the tick, evaluator statistics, family names or mechanism records, and it imports no world-side
or evaluator package (tests/test_universe_isolation.py checks the imports statically). The WorldConfig it receives is
used only to resolve the observation layout and the action space (as every v5 learner's `initialize(config, seed)`).

Numerics: every JAX computation of the minds runs with 32-bit defaults (`jax.enable_x64(False)`), independent of the
process-wide x64 flag that importing the batched world backend sets, so resume stays bit-identical.

Minds: every "ppo" slot is one independent group of a learn.pop.PopLearner (its own parameters, optimiser state and
RNG; the only route between learners is the world, ruling M10). "random" slots sample uniformly over the valid action
ids and symbols (env.capabilities.action_space(cfg).sample, as learners.baselines.RandomLearner). A group whose rollout
holds no valid row is NOT updated (its parameters, optimiser state and RNG are restored after the vmapped update), so a
mind never changes without experience.
"""
from __future__ import annotations

import dataclasses
import json

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from ..env.capabilities import action_space
from ..env.experience import check_learner_batch
from ..env.observation import ObservationLayout
from ..learn.pop import PopLearner, PopulationSpec, _update_fn, make_pop_act
from ..learn.ppo_rnn import PPOHParams

POP_FORMAT = "crucible6.universe.population/1"
ROW_KEYS = ("grid", "vec", "first", "action", "utter", "logp", "value", "reward", "done", "valid")


def _x32(fn):
    """Run a population method with JAX's 32-bit defaults whatever the process setting (importing the batched world
    backend turns x64 on globally): the minds' numerics, and so bit-identical resume, must not depend on which modules
    a process happened to import."""
    import functools

    @functools.wraps(fn)
    def wrapped(*a, **kw):
        with jax.enable_x64(False):
            return fn(*a, **kw)
    return wrapped


class Population:
    @_x32
    def __init__(self, cfg, slots, seed: int, hp: PPOHParams | None = None, frozen: bool = False):
        self.cfg = cfg
        self.kinds = tuple(str(k) for k in slots)
        self.A = len(self.kinds)
        if self.A != int(cfg.n_agents):
            raise ValueError(f"{self.A} slot kinds for {cfg.n_agents} agent slots")
        bad = [k for k in self.kinds if k not in ("ppo", "random")]
        if bad:
            raise ValueError(f"unknown slot kinds {bad}")
        self.seed = int(seed)
        self.hp = hp or PPOHParams()
        self.T = int(self.hp.n_steps)
        self.frozen = bool(frozen)
        self.layout = ObservationLayout(cfg)
        self.space = action_space(cfg)
        self.Bw = int(self.space.communication_bandwidth)
        self.ppo_slots = [i for i, k in enumerate(self.kinds) if k == "ppo"]
        self.rand_slots = [i for i, k in enumerate(self.kinds) if k == "random"]
        self.ppo_index = {s: j for j, s in enumerate(self.ppo_slots)}
        self.PL = None
        self.ls = None
        space, A = self.space, self.A
        # compiled once per population: acting (keys, every PPO mind, every random mind in ONE program), values and
        # the update (the same per-class vmapped step and factorised PPO update as learn.pop.make_pop_train)
        act_fn = None
        if self.ppo_slots:
            sub = dataclasses.replace(cfg, n_agents=len(self.ppo_slots))
            self.PL = PopLearner(sub, PopulationSpec("independent"), self.seed, hp=self.hp)
            self.ls = self.PL.init(n_worlds=1)
            act_fn, val_fn = make_pop_act(self.PL, 1)
            PL = self.PL
            self._jval = jax.jit(val_fn)
            self._jupd = jax.jit(lambda groups, batch: PL._update_groups(
                groups, batch, lambda net, hp_, sym, pred: _update_fn(net, hp_, sym, pred)))
        has_rand = bool(self.rand_slots)

        def act_all(groups, hidden, grid, vec, first, seed):
            k_ppo, k_rand = jax.random.split(jax.random.PRNGKey(seed))
            out = {}
            if act_fn is not None:
                ap, up, lp, v, hidden = act_fn(groups, hidden, {"grid": grid, "vec": vec}, first, k_ppo)
                out.update(ap=ap[0], up=up[0], lp=lp[0], v=v[0])
            if has_rand:
                smp = space.sample(k_rand, (A,))
                out["ra"] = smp.physical_action_id
                if smp.communication_symbols is not None:
                    out["ru"] = smp.communication_symbols
            return out, hidden
        self._jact = jax.jit(act_all)
        self.rows: list[dict] = []
        self.h0 = None
        self._pending: dict | None = None

    # ------------------------------------------------------------------ acting
    @_x32
    def act(self, obs, first, acting_seed: int):
        """Actions int32[A] and utterances int32[A, Bw] (Bw = 0: an empty [A, 0] array) for every slot."""
        self.layout.check_packed(obs)
        first = np.asarray(first, bool).reshape(self.A)
        a = np.zeros(self.A, np.int32)
        u = np.zeros((self.A, self.Bw), np.int32)
        sl = self.ppo_slots
        grid = np.asarray(obs["grid"], np.float32)[sl][None]
        vec = np.asarray(obs["vec"], np.float32)[sl][None]
        fp = first[sl][None]
        if sl and not self.frozen and not self.rows:
            self.h0 = list(self.ls["hidden"])                   # recurrent state at the start of the rollout
        # acting reads only the parameters (not optimiser state): a smaller argument tree per call
        groups = [{"params": g["params"]} for g in self.ls["groups"]] if sl else None
        hidden = self.ls["hidden"] if sl else None
        out, hid = self._jact(groups, hidden, grid, vec, fp, np.int32(int(acting_seed) & 0x7FFFFFFF))
        out = jax.device_get(out)
        if sl:
            self.ls = dict(self.ls, hidden=list(hid))
            ap, up = np.asarray(out["ap"], np.int32), np.asarray(out["up"], np.int32)
            a[sl] = ap
            if self.Bw:
                u[sl] = up
            if not self.frozen:
                self._pending = {"grid": grid[0], "vec": vec[0], "first": fp[0].copy(), "action": ap,
                                 "utter": up.reshape(len(sl), self.PL.Bw),
                                 "logp": np.asarray(out["lp"], np.float32), "value": np.asarray(out["v"], np.float32)}
        if self.rand_slots:
            a[self.rand_slots] = np.asarray(out["ra"])[self.rand_slots]
            if self.Bw:
                u[self.rand_slots] = np.asarray(out["ru"])[self.rand_slots]
        return a, u

    # ------------------------------------------------------------------ learning
    @_x32
    def observe(self, reward, done, valid, obs_next, first_next):
        """Complete the last act's row with the declared reward, done and valid; every T rows run one update of every
        trainable mind (returns its report), else None. A frozen population only keeps its recurrent state."""
        if self.frozen or not self.ppo_slots:
            return None
        if self._pending is None:
            raise RuntimeError("observe() without a preceding act()")
        sl = self.ppo_slots
        row = dict(self._pending, reward=np.asarray(reward, np.float32)[sl].copy(),
                   done=np.asarray(done, bool)[sl].copy(), valid=np.asarray(valid, bool)[sl].copy())
        self._pending = None
        self.rows.append(row)
        if len(self.rows) < self.T:
            return None
        return self._update(obs_next, first_next)

    def _update(self, obs_next, first_next) -> dict:
        sl = self.ppo_slots
        batch = {k: np.stack([r[k] for r in self.rows])[:, None] for k in ROW_KEYS}
        batch["init_hidden"] = list(self.h0)
        on = {"grid": np.asarray(obs_next["grid"], np.float32)[sl][None],
              "vec": np.asarray(obs_next["vec"], np.float32)[sl][None]}
        batch["last_value"] = self._jval(self.ls["groups"], self.ls["hidden"], on,
                                         np.asarray(first_next, bool)[sl][None])
        check_learner_batch(batch)
        consumed = np.stack([r["valid"] for r in self.rows]).sum(0).astype(np.int64)      # [n_ppo]
        old = list(self.ls["groups"])
        groups, metrics = self._jupd(old, batch)
        groups = list(groups)
        for g, slots in enumerate(self.PL.groups):
            if int(consumed[list(slots)].sum()) == 0:                 # no experience: no update (restored exactly)
                groups[g] = old[g]
        self.ls = dict(self.ls, groups=groups)
        epochs = int(self.hp.update_epochs)
        per_slot = {}
        for j, s in enumerate(sl):
            c = int(consumed[j])
            nmb = 1                                                   # one sequence per independent group (B = 1)
            per_slot[s] = {"consumed": c, "gradient_updates": epochs * nmb if c else 0,
                           "replayed": (epochs - 1) * c, "updated": bool(c)}
        rv = np.stack([r["valid"] for r in self.rows])
        rr = np.stack([r["reward"] for r in self.rows])
        self.rows = []
        self.h0 = None
        keep = {k: float(v) for k, v in metrics.items()}
        mean = {"declared_reward_mean": float(rr[rv].mean()) if rv.any() else None}
        for name in ("loss", "pg_loss", "v_loss", "entropy", "entropy_sym", "approx_kl"):
            vals = [keep[f"g{g}/{name}"] for g in range(len(self.PL.groups))
                    if f"g{g}/{name}" in keep and int(consumed[list(self.PL.groups[g])].sum())]
            mean[name] = float(np.mean(vals)) if vals else None
        return {"per_slot": per_slot, "metrics": mean}

    # ------------------------------------------------------------------ population changes (declared conditions)
    @_x32
    def replace(self, slot: int, mind_seed: int) -> int:
        """Newcomer: slot `slot` gets a fresh mind (new parameters, optimiser state and RNG from `mind_seed`; fresh
        recurrent state). Rows of the retired mind still in the rollout buffer are discarded (marked invalid);
        returns how many valid rows were discarded. Random slots hold no learnable state (returns 0)."""
        slot = int(slot)
        if self.kinds[slot] != "ppo":
            return 0
        j = self.ppo_index[slot]
        self.ls = self.PL.reinit(self.ls, [j], int(mind_seed) & 0x7FFFFFFF)
        dropped = 0
        for r in self.rows:
            dropped += int(r["valid"][j])
            r["valid"] = r["valid"].copy()
            r["valid"][j] = False
        if self.h0 is not None:                                       # the retired mind's rollout-start state
            g = int(self.PL.slot_group[j])
            self.h0 = list(self.h0)
            self.h0[g] = jnp.zeros_like(self.h0[g])
        return dropped

    # ------------------------------------------------------------------ persistence
    def header(self) -> dict:
        return {"format": POP_FORMAT, "kinds": list(self.kinds), "seed": self.seed, "hp": self.hp.to_dict(),
                "Bw": self.Bw, "n_actions": int(self.space.n_physical),
                "learner": None if self.PL is None else self.PL.header()}

    @_x32
    def save(self) -> bytes:
        """Every persistent learner variable (PopLearner parameters, optimiser states, RNGs, recurrent states).
        Only at an update boundary (no half rollout)."""
        if self.rows or self._pending is not None:
            raise RuntimeError("a population is saved only at an update boundary (empty rollout buffer)")
        pl = b"" if self.PL is None else self.PL.save(self.ls)
        return serialization.msgpack_serialize({"header": json.dumps(self.header(), sort_keys=True), "pl": pl})

    @_x32
    def load(self, data: bytes) -> None:
        payload = serialization.msgpack_restore(data)
        if json.loads(payload["header"]) != json.loads(json.dumps(self.header(), sort_keys=True)):
            raise ValueError("population checkpoint header does not match this population")
        if self.PL is not None:
            self.ls = self.PL.load(payload["pl"])
        self.rows, self.h0, self._pending = [], None, None

    @_x32
    def knowledge_bytes(self) -> bytes:
        """Deterministic bytes of everything evaluation must not change: parameters, optimiser states and training
        RNGs (not recurrent state)."""
        if self.PL is None:
            return b""
        from ..learn.base import to_numpy_tree
        return serialization.msgpack_serialize(serialization.to_state_dict(to_numpy_tree(
            {"groups": self.ls["groups"]})))

    @_x32
    def describe(self) -> dict:
        out = {"kinds": list(self.kinds), "ppo_slots": self.ppo_slots, "random_slots": self.rand_slots,
               "action_space": {"n_physical": int(self.space.n_physical), "communication_bandwidth": self.Bw,
                                "n_symbols": int(self.space.n_symbols)},
               "random": "uniform over the valid physical ids and symbols (env.capabilities.ActionSpace.sample)"}
        if self.PL is not None:
            out["ppo"] = {"learner": self.PL.name, "parameter_count": int(self.PL.param_count()),
                          "declared_priors": self.PL.declared_priors()}
        return out


__all__ = ["Population", "POP_FORMAT"]
