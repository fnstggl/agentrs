"""v5 adapters (learners.interface) for the WS-WM world-model learners: `WorldModelLearner` (learn.wm.DreamerLite,
"wm_dreamer") and `WorldModelMPCLearner` (learn.wm.DreamerMPC, "wm_mpc"); `CoreLearner`, the shared object-path
adapter over a learn.base functional core, is also used by learners.curiosity_adapter.

Object path (one batched call per environment step for all actors):
* act(observation): Observation (merged with env.observation.ObservationLayout) or packed {"grid", "vec"} with any
  leading actor axes -> env.capabilities.Action (physical ids; `communication_symbols` silent zeros where the
  configuration has a parallel channel: these learners have no symbol heads, a declared prior).
* observe(transition): an env.experience.Transition. Only `active` slots are experience; episode ends are
  terminated | truncated (the next act resets those actors' recurrent state, as reset_episode_state does).
* update(budget): once `n_steps` transitions are pending, the rollout is packed exactly as learn.train.train_python
  packs it and handed to the core's `update`. The core's per-update spend is fixed by its hyperparameters; a bound in
  the budget that it would exceed skips the update (performed=False, skipped_reason) instead of exceeding it.
Fused path: `fused_core()` returns the learn.base core (FusedCore API); its state is `self.state`.

Accounting: real transitions are counted by the harness; the learner reports what an update spent through
UpdateReport (gradient_updates, consumed / replayed / imagined transitions, training / planning FLOPs) and lifetime
totals through describe_architecture()["compute_counters"] (COMPUTE_COUNTER_KEYS), from the exact counters the core
keeps in its state (learn.wm.common). Imagined and replayed transitions are never real experience.
"""
from __future__ import annotations

import json
import zlib

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from ..env.capabilities import Action, action_space
from ..env.experience import check_learner_batch
from ..env.observation import Observation, ObservationLayout
from .interface import (CONTRACT_VERSION, Learner, UpdateBudget, UpdateReport, validate_architecture_description)

ADAPTER_VERSION = 2


def _packed(layout: ObservationLayout, observation) -> dict:
    if isinstance(observation, Observation):
        observation = layout.merge(observation)
    layout.check_packed(observation)
    return {"grid": jnp.asarray(observation["grid"], jnp.float32), "vec": jnp.asarray(observation["vec"], jnp.float32)}


def _flat(x, tail):
    x = jnp.asarray(x)
    return x.reshape((-1,) + tuple(tail)), x.shape[: x.ndim - len(tail)]


def _scoreable(out: dict) -> dict:
    """Prediction dicts in the evaluator-scoreable spaces (discovery.capability_scoring): `reward` (declared-reward
    units, the model's expected reward of the transition) and `next_observation` (packed observation units, the
    model's mean prediction; `next_observation_std` its spread over latent samples) next to the full output."""
    return dict(out, reward=out["reward_mean"], next_observation=out["obs_mean"], next_observation_std=out["obs_std"])


class CoreLearner(Learner):
    """v5 object-path adapter over a learn.base core (LearnerBase functional API + `accounting(ls)`)."""

    name = "core"
    capability_names: frozenset = frozenset()

    def __init__(self, core_factory=None, *, frozen: bool = False, **core_kwargs):
        self._factory = core_factory
        self._kw = core_kwargs
        self.frozen = bool(frozen)
        self.core = None

    def _build_core(self, config, seed: int):
        core = self.make_core(config, seed)
        if self.frozen:                       # matched untrained control: this architecture at its random init
            core.trains = False
        return core

    def _maybe_initialize(self, config, seed):
        if config is not None:
            self.initialize(config, seed)

    # ---------------------------------------------------------------- lifecycle
    def make_core(self, config, seed: int):
        return self._factory(config, seed, **self._kw)

    def initialize(self, config, seed: int) -> None:
        self.config, self.seed = config, int(seed)
        self.core = self._build_core(config, self.seed)
        self.layout = ObservationLayout(config)
        self.space = action_space(config)
        if self.layout.obs_shapes != {k: tuple(v) for k, v in self.core.obs_shapes.items()}:
            raise ValueError("core observation shapes differ from the v5 layout")
        self.state = self.core.init()
        self.key = jax.random.fold_in(jax.random.PRNGKey(self.seed), 0xAC7)
        self._first = None                    # [N] episode-start flags for the next act
        self._pending = []                    # rollout steps since the last update
        self._last = None                     # (packed obs [N, ...] of the last act, logp, value)
        self._next_obs = None
        self.meta = {"experience": None}      # the harness's lifetime-experience record (carried by checkpoints)

    @property
    def trains(self) -> bool:
        return bool(getattr(self.core, "trains", True))

    @property
    def records(self) -> bool:
        """Whether act / observe buffer experience: a training learner outside evaluation mode."""
        return self.trains and not self.evaluation_mode

    def _n(self):
        return None if self._first is None else int(self._first.shape[0])

    # ---------------------------------------------------------------- acting
    def act(self, observation) -> Action:
        obs = _packed(self.layout, observation)
        g, lead = _flat(obs["grid"], self.layout.obs_shapes["grid"])
        v, _ = _flat(obs["vec"], self.layout.obs_shapes["vec"])
        n = g.shape[0]
        if self._first is None or self._first.shape[0] != n:
            self._first = jnp.ones((n,), bool)
            self.state = dict(self.state, hidden=self.core.initial_hidden(n))
            if self.records:                      # (WS-LI) evaluation never touches the training buffer; nor a frozen core
                self._pending = []
        h_before = self.state["hidden"]
        self.key, k = jax.random.split(self.key)
        hidden, a, logp, value = self.core.policy_step(self.core.policy_params(self.state), self.state["hidden"],
                                                       {"grid": g, "vec": v}, self._first, k)
        self.state = dict(self.state, hidden=hidden)
        self._last = ({"grid": g, "vec": v}, self._first, a, logp, value, h_before)
        a = jnp.reshape(a, lead).astype(jnp.int32)
        sym = None
        if self.space.communication_bandwidth:
            sym = jnp.zeros(lead + (self.space.communication_bandwidth,), jnp.int32)
        return Action(a, sym)

    def observe(self, transition) -> None:
        if self._last is None:
            raise RuntimeError("observe() before act()")
        obs, first, a, logp, value, h_before = self._last
        n = obs["grid"].shape[0]
        active = jnp.reshape(jnp.asarray(transition.active, bool), (n,))
        done = jnp.reshape(jnp.asarray(transition.terminated, bool) | jnp.asarray(transition.truncated, bool), (n,))
        if self.evaluation_mode:
            # (WS-LI, contract v5 5.4 / D6-90 ruling 1) frozen evaluation: episode state only. The next act starts a
            # fresh episode where one ended; nothing enters the rollout buffer.
            self._first = done | ~active
            self._last = None
            return
        r = jnp.where(active, jnp.reshape(jnp.asarray(transition.declared_reward, jnp.float32), (n,)), 0.0)
        if self.records:                      # evaluation mode / non-training core: episode state only, no buffer
            acts = jnp.reshape(jnp.asarray(transition.action_t.physical_action_id
                                           if isinstance(transition.action_t, Action) else transition.action_t,
                                           jnp.int32), (n,))
            self._pending.append({"grid": obs["grid"], "vec": obs["vec"], "first": first, "action": acts,
                                  "logp": logp, "value": value, "reward": r, "done": done, "valid": active,
                                  "_h": h_before})
            nxt = _packed(self.layout, transition.observation_t_plus_1)
            self._next_obs = {"grid": _flat(nxt["grid"], self.layout.obs_shapes["grid"])[0],
                              "vec": _flat(nxt["vec"], self.layout.obs_shapes["vec"])[0]}
        # the next act starts a fresh episode for actors whose episode ended and for inactive slots (a dead slot's
        # next active step follows a world reset; FusedTrainer's raw `done` marks those slots the same way)
        self._first = done | ~active
        self._last = None

    def reset_episode_state(self, mask=None) -> None:
        if self._first is None:
            return
        n = self._first.shape[0]
        if mask is not None and int(np.size(mask)) != n:
            self._first = None        # (WS-LI) another set of actors (e.g. an evaluation env): act() starts them fresh
            return
        m = jnp.ones((n,), bool) if mask is None else jnp.reshape(jnp.asarray(mask, bool), (n,))
        self._first = self._first | m
        self.state = dict(self.state, hidden=jnp.where(m[:, None], 0.0, self.state["hidden"]))

    # ---------------------------------------------------------------- learning
    def per_update_spend(self, n_actors: int) -> dict:
        """What one core update spends (fixed by the core's hyperparameters)."""
        raise NotImplementedError

    def update(self, budget: UpdateBudget | None = None) -> UpdateReport:
        budget = budget or UpdateBudget()
        T = int(self.core.hp.n_steps)
        if not self.trains:
            return UpdateReport(performed=False, skipped_reason="non-learning core (frozen control)")
        if len(self._pending) < T:
            return UpdateReport(performed=False, skipped_reason=f"{len(self._pending)} of {T} rollout steps pending")
        spend = self.per_update_spend(self._n())
        for field, key in (("gradient_steps", "gradient_updates"), ("imagined_transitions", "imagined_transitions"),
                           ("training_flops", "training_flops"), ("planning_flops", "planning_flops")):
            bound = getattr(budget, field)
            if bound is not None and spend.get(key, 0) > bound:
                return UpdateReport(performed=False, skipped_reason=f"one update needs {key}={spend.get(key)} > "
                                                                    f"budget {bound}")
        steps, self._pending = self._pending[:T], self._pending[T:]
        batch = {k: jnp.stack([s[k] for s in steps]) for k in steps[0] if k != "_h"}
        nxt = self._pending[0] if self._pending else None
        fo = self._next_obs if nxt is None else {"grid": nxt["grid"], "vec": nxt["vec"]}
        first_next = self._first if nxt is None else nxt["first"]
        hidden_end = self.state["hidden"] if nxt is None else nxt["_h"]
        batch["init_hidden"] = steps[0]["_h"]            # the recurrent state the rollout started from
        batch["last_value"] = self.core.policy_value(self.core.policy_params(self.state), hidden_end, fo, first_next)
        batch["last_grid"], batch["last_vec"] = fo["grid"], fo["vec"]
        check_learner_batch(batch)                       # only LEARNER_BATCH_KEYS reach the core
        before = self.core.accounting(self.state)
        self.state, metrics = self.core.update(self.state, batch)
        after = self.core.accounting(self.state)
        d = {k: after[k] - before[k] for k in after if isinstance(after[k], int)}
        return UpdateReport(performed=True, gradient_updates=d["gradient_updates"],
                            consumed_transitions=d["consumed_transitions"],
                            replayed_transitions=d["replayed_transitions"],
                            imagined_transitions=d["imagined_model_transitions"],
                            training_flops=float(d["training_flops"]),
                            planning_flops=float(d["planning_flops"]), metrics=metrics)

    def knowledge_state(self) -> bytes:
        """(WS-LI, contract v5 5.4) What frozen evaluation must not change: the core state without the recurrent
        state (weights, optimiser, update RNG and count, replay buffer / extra, exact counters) and the number of
        pending rollout steps; not episode state (recurrent state, episode-start flags, action-sampling key)."""
        keys = tuple(getattr(self.core, "STATE_KEYS", ()) or self.state)
        keep = {k: self.state[k] for k in keys if k != "hidden"}
        payload = {"core": json.dumps(self.core.header(), sort_keys=True),
                   "state": serialization.to_state_dict(jax.device_get(keep)), "n_pending": len(self._pending)}
        return serialization.msgpack_serialize(payload)

    # ---------------------------------------------------------------- checkpoints
    def buffered_steps(self) -> int:
        """Real transitions observed since the last update (they travel in the checkpoint)."""
        return len(self._pending)

    def _pending_state(self) -> dict:
        st = {"n_pending": np.asarray(len(self._pending), np.int32)}
        if self._next_obs is not None:
            st["next_obs"] = {k: np.asarray(v) for k, v in self._next_obs.items()}
        for i, s in enumerate(self._pending):
            st[f"p{i:05d}"] = {k: np.asarray(v) for k, v in s.items()}
        return st

    def _adapter_state(self) -> dict:
        st = dict(self._pending_state(), key=np.asarray(self.key))
        if self._first is not None:
            st["first"] = np.asarray(self._first)
        return st

    def header(self) -> dict:
        return {"adapter": self.name, "adapter_version": ADAPTER_VERSION, "contract": CONTRACT_VERSION,
                "frozen": self.frozen, "core": self.core.header()}

    def _core_save(self, ls) -> bytes:
        return self.core.save(ls)

    def save_checkpoint(self) -> bytes:
        """Core state (weights, optimisers, update RNG, recurrent state, replay buffer and exact counters; zlib-
        compressed, deterministic), the adapter's action-sampling key, pending episode starts and pending real
        transitions, and the harness's experience meta. save -> load -> save is byte-identical."""
        payload = {"header": json.dumps(self.header(), sort_keys=True),
                   "core_zlib": zlib.compress(self._core_save(self.state), 1),
                   "adapter": serialization.to_state_dict(self._adapter_state()),
                   "meta": json.dumps(self.meta, sort_keys=True)}
        return serialization.msgpack_serialize(payload)

    def load_checkpoint(self, checkpoint: bytes) -> None:
        payload = serialization.msgpack_restore(checkpoint)
        hdr = json.loads(payload["header"])
        mine = self.header()
        for k in ("adapter", "adapter_version", "contract", "frozen"):
            if hdr.get(k) != mine[k]:
                raise ValueError(f"checkpoint {k}={hdr.get(k)!r} does not match this learner ({mine[k]!r})")
        seed = (hdr.get("core") or {}).get("seed")
        if seed is not None and int(seed) != self.seed:     # (WS-LI) adopt the checkpoint's lineage (run identity)
            self.seed = int(seed)
            self.core = self._build_core(self.config, self.seed)
        self.state = self.core.load(zlib.decompress(payload["core_zlib"]))
        st = payload["adapter"]
        self.key = jnp.asarray(st["key"], jnp.uint32)
        self._first = jnp.asarray(st["first"], bool) if "first" in st else None
        self._next_obs = ({k: jnp.asarray(v, jnp.float32) for k, v in st["next_obs"].items()}
                          if "next_obs" in st else None)
        self._pending = []
        for i in range(int(st["n_pending"])):
            s = st[f"p{i:05d}"]
            self._pending.append({k: jnp.asarray(v) for k, v in s.items()})
        self._last = None
        self.meta = json.loads(payload["meta"])

    # ---------------------------------------------------------------- declarations
    def capabilities(self) -> frozenset:
        return frozenset(self.capability_names)

    def external_memory(self) -> dict:
        return {"kind": "none", "bytes": 0}

    def training_mechanisms(self) -> list:
        return []

    def describe_architecture(self) -> dict:
        acc = self.core.accounting(self.state)
        d = {"learner": self.name, "contract_version": CONTRACT_VERSION, "declared_priors": self.core.declared_priors(),
             "parameter_count": int(self.core.param_count()), "external_memory": self.external_memory(),
             "training_mechanisms": self.training_mechanisms(),
             "compute_counters": {"gradient_updates": acc["gradient_updates"],
                                  "replayed_transitions": acc["replayed_transitions"],
                                  "imagined_transitions": acc["imagined_model_transitions"],
                                  "training_flops": acc["training_flops"], "planning_flops": acc["planning_flops"],
                                  "inference_flops": acc["inference_flops"],
                                  "consumed_transitions": acc["consumed_transitions"],
                                  "learner_counted_agent_environment_transitions":
                                      acc["agent_environment_transitions"],
                                  "flops_method": acc["flops_method"]},
             "capabilities": sorted(self.capabilities()), "trains": self.trains}
        validate_architecture_description(d)
        return d

    def fused_core(self):
        return self.core


class WorldModelLearner(CoreLearner):
    """v5 adapter of learn.wm.DreamerLite (recurrent world model + imagination actor-critic + replay)."""

    name = "wm_dreamer"
    capability_names = frozenset({"predict_future", "predict_action_effect", "plan"})

    def __init__(self, hp=None, *, config=None, seed: int = 0, frozen: bool = False, checkpoint_replay: bool = True):
        """hp: learn.wm.DreamerHParams (None: defaults). config / seed: initialise now (else call initialize).
        frozen: this architecture at its random initialisation, never updated (the matched untrained control).
        checkpoint_replay: v5 checkpoints carry the replay buffer (exact resume; default) or not (smaller; a
        learner loaded from such a checkpoint starts with an empty buffer, declared in the core header)."""
        super().__init__(frozen=frozen)
        self.hp = hp
        self.checkpoint_replay = bool(checkpoint_replay)
        self._maybe_initialize(config, seed)

    def make_core(self, config, seed: int):
        from ..learn.wm import DreamerLite
        return DreamerLite(config, seed, hp=self.hp)

    def per_update_spend(self, n_actors: int) -> dict:
        hp = self.core.hp
        u = self.core.flop_units()
        imagined = hp.train_steps * hp.imag_starts * hp.horizon
        from ..learn.wm.dreamer import compute_from_counters
        c = {k: 0 for k in ("train_rows", "imagined_model_transitions", "planning_model_steps",
                            "planning_value_evals", "policy_steps")}
        c.update(train_rows=hp.train_steps * hp.seq_batch * hp.n_steps, imagined_model_transitions=imagined)
        return {"gradient_updates": 3 * hp.train_steps, "imagined_transitions": imagined,
                "training_flops": compute_from_counters(self.core.core, c, u)["training_flops"], "planning_flops": 0}

    def _core_save(self, ls) -> bytes:
        return self.core.save(ls, include_replay=self.checkpoint_replay)

    def header(self) -> dict:
        return dict(super().header(), checkpoint_replay=self.checkpoint_replay)

    def external_memory(self) -> dict:
        hp = self.core.hp
        n = self._n() or self.core.n_actors
        return {"kind": "replay ring buffer of real rollouts (float16 observations)", "bytes":
                int(self.core.replay_bytes(n)), "capacity_rollouts": hp.replay_rollouts,
                "capacity_transitions_per_actor": hp.replay_rollouts * hp.n_steps, "n_actors": n}

    def training_mechanisms(self) -> list:
        return ["world model: reconstruction + action-conditioned reward / continuation + KL (replayed sequences)",
                "actor-critic on imagined rollouts (REINFORCE + entropy; two-hot critic with slow target)",
                "Adam per component"]

    # ---------------------------------------------------------------- optional capabilities (v5 signatures)
    def _history(self, observation_history, action_history=None):
        """observation_history: a list of observations (Observation or packed, one actor each, or [M] actors), or a
        packed dict with a leading time axis. Previous actions come from `action_history` or, when the layout has a
        previous_action field (world configurations), from the observations themselves (argmax of last_action)."""
        if isinstance(observation_history, (list, tuple)):
            obs = [_packed(self.layout, o) for o in observation_history]
            hist = {k: jnp.stack([o[k] for o in obs]) for k in ("grid", "vec")}
        else:
            hist = _packed(self.layout, observation_history)
        T = hist["grid"].shape[0]
        if action_history is None:
            spec = self.layout.fields["previous_action"]
            if not spec.present or not spec.vec_index or len(spec.vec_index) < self.core.n_actions:
                raise ValueError("this configuration has no previous_action field: pass action_history")
            la = jnp.take(hist["vec"], jnp.asarray(spec.vec_index[: self.core.n_actions]), axis=-1)
            action_history = jnp.argmax(la[1:], -1).astype(jnp.int32)
        return hist, jnp.asarray(action_history, jnp.int32).reshape((T - 1,) + hist["grid"].shape[1:-3])

    def predict_future(self, observation_history, candidate_action_sequence, horizon: int, action_history=None,
                       n_samples: int = 8, key=None):
        hist, ah = self._history(observation_history, action_history)
        cand = jnp.asarray(candidate_action_sequence, jnp.int32)[: int(horizon)]
        if cand.shape[0] < int(horizon):
            raise ValueError(f"candidate_action_sequence has {cand.shape[0]} < horizon {horizon} actions")
        if not np.all(self.space.is_valid_physical(np.asarray(cand))):
            raise ValueError("candidate actions outside the configuration's physical ids")
        return _scoreable(self.core.predict_future(self.state, hist, ah, cand, key=key, n_samples=n_samples))

    def predict_action_effect(self, observation, action, n_samples: int = 8, key=None):
        o = _packed(self.layout, observation)
        hist = {k: v[None] for k, v in o.items()}
        lead = o["grid"].shape[:-3]
        ah = jnp.zeros((0,) + lead, jnp.int32)
        a = jnp.asarray(action.physical_action_id if isinstance(action, Action) else action, jnp.int32)
        if not np.all(self.space.is_valid_physical(np.asarray(a))):
            raise ValueError("action outside the configuration's physical ids")
        out = self.core.predict_future(self.state, hist, ah, jnp.broadcast_to(a, lead)[None], key=key,
                                       n_samples=n_samples)
        out = jax.tree_util.tree_map(lambda x: x[0], out)                  # the one predicted step
        out = jax.tree_util.tree_map(lambda x: x[0], out) if not lead else out   # single actor: no actor axis
        return _scoreable(out)

    def plan(self, observation, budget: UpdateBudget | None = None, action_history=None, key=None):
        hp = self.core.hp
        u = self.core.flop_units()
        flops = hp.plan_iters * hp.plan_candidates * (hp.plan_horizon * u["plan_model_step"] + u["value"])
        if budget is not None and budget.planning_flops is not None and flops > budget.planning_flops:
            raise ValueError(f"one plan needs {flops} planning FLOPs > budget {budget.planning_flops}")
        if isinstance(observation, (list, tuple)) or (isinstance(observation, dict)
                                                      and np.ndim(observation["grid"]) == 4):
            hist, ah = self._history(observation if isinstance(observation, (list, tuple)) else observation,
                                     action_history)
        else:
            o = _packed(self.layout, observation)
            hist, ah = {k: v[None] for k, v in o.items()}, jnp.zeros((0,), jnp.int32)
        out = self.core.plan(self.state, hist, ah, key=key)
        return dict(out, planning_flops=int(flops))


class WorldModelMPCLearner(WorldModelLearner):
    """v5 adapter of learn.wm.DreamerMPC (acts by CEM planning over the learned model)."""

    name = "wm_mpc"

    def make_core(self, config, seed: int):
        from ..learn.wm import DreamerMPC
        return DreamerMPC(config, seed, hp=self.hp)

    def per_update_spend(self, n_actors: int) -> dict:
        return super().per_update_spend(n_actors)           # planning compute is spent while acting, not in update

    def training_mechanisms(self) -> list:
        return super().training_mechanisms() + ["acting: CEM planning over the learned model"]


# ---------------------------------------------------------------------------------------------- factories (WS-EXP)
def make_wm_learner(name: str, config, seed: int, hp=None):
    """A ready v5 learner for a Phase 2 arm: "wm_dreamer", "wm_dreamer_frozen" (its matched untrained control) or
    "wm_mpc"; hp: learn.wm.DreamerHParams (None: learn.wm.dreamer.PHASE2_HP). Run it with
    benchmarks.runner.FusedRunner (exact counters from core.accounting) and evaluate with FrozenEvaluator(fe_eval,
    lambda: make_wm_learner(name, config, seed, hp))."""
    from ..learn.wm.dreamer import PHASE2_HP
    hp = PHASE2_HP if hp is None else hp
    if name == "wm_dreamer":
        return WorldModelLearner(hp, config=config, seed=seed)
    if name == "wm_dreamer_frozen":
        return WorldModelLearner(hp, config=config, seed=seed, frozen=True)
    if name == "wm_mpc":
        return WorldModelMPCLearner(hp, config=config, seed=seed)
    raise ValueError(f"unknown WS-WM learner {name!r}")
