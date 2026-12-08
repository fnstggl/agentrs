"""v5 adapters over crucible6.learn.base learners, and the baseline controls (directive Part III section 21).

    L = RandomLearner(cfg, seed)      # uniform over the configuration's valid action ids (learn.random_policy)
    L = FrozenLearner(cfg, seed)      # PPO-RNN network at its random initialisation, never updated (learn.ppo_rnn)
    L = ConstantLearner(cfg, 0)       # scripted diagnostic (Track D, e.g. WAIT-only): never evidence of learning
    (RecurrentPPO is in learners.ppo_adapter)

`CoreAdapter` implements the v5 protocol (learners.interface.Learner) around a learn.base core without touching its
numerics: acting is core.act, a training update is core.update on the batch learn.train.train_python builds, the
fused path hands the core itself to benchmarks.runner (which runs learn.train.FusedTrainer / make_rollout), and
checkpoints wrap core.save bytes. The adapter's own state (action-sampling key, pending episode starts, rollout buffer
position, accounting meta) travels in the checkpoint so save -> load -> save is byte-identical.
"""
from __future__ import annotations

import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from ..env.capabilities import Action, action_space
from ..env.observation import ObservationLayout
from ..learn.base import TRACK_A_COMMON, LearnerBase
from ..learn.ppo_rnn import Frozen, PPOHParams
from ..learn.random_policy import RandomPolicy
from .interface import CONTRACT_VERSION, Learner, UpdateBudget, UpdateReport

CKPT_FORMAT = "crucible6.learner_checkpoint/v5"


def config_fingerprint(cfg) -> str:
    if hasattr(cfg, "to_json"):
        return hashlib.sha256(cfg.to_json().encode()).hexdigest()
    return hashlib.sha256(json.dumps({"obs_shapes": {k: list(v) for k, v in cfg.obs_shapes.items()},
                                      "n_actions": int(cfg.n_actions)}, sort_keys=True).encode()).hexdigest()


class CoreAdapter(Learner):
    """v5 learner over a learn.base core. Subclasses define make_core and training_mechanisms."""

    name = "core_adapter"
    version = 1                         # adapter version (run identity: benchmarks.runner.learner_version)
    training_mechanisms: tuple = ()

    def __init__(self, config=None, seed: int = 0, **core_kw):
        self._core_kw = dict(core_kw)
        self.core: LearnerBase | None = None
        self.state = None
        if config is not None:
            self.initialize(config, seed)

    # ---------------------------------------------------------------- construction
    def make_core(self, config, seed: int) -> LearnerBase:
        raise NotImplementedError

    def initialize(self, config, seed: int) -> None:
        self.config, self.seed = config, int(seed)
        self.layout = ObservationLayout(config)
        self.space = action_space(config)
        if self.space.communication_bandwidth and not self.supports_symbols:
            raise NotImplementedError(f"{self.name}: v3 parallel channel (communication_symbols, Bw="
                                      f"{self.space.communication_bandwidth}) needs a factorised learner "
                                      "(learn.pop.PopLearner; v5 adapter pending, INTERFACE_CONTRACTS_v5 9.2)")
        self.core = self.make_core(config, self.seed)
        self.state = self.core.init()
        self._act_key = jax.random.fold_in(jax.random.PRNGKey(self.seed), 0xAC7)
        self._first = None
        self._buf = None
        self.meta = {"experience": None, "counters": {"gradient_updates": 0, "replayed_transitions": 0,
                                                      "imagined_transitions": 0, "training_flops": 0.0,
                                                      "planning_flops": 0.0, "inference_flops": 0.0}}
        self._flops = {}

    supports_symbols = False

    @property
    def trains(self) -> bool:
        return bool(self.core.trains)

    def fused_core(self):
        return self.core

    # ---------------------------------------------------------------- acting
    def _packed(self, observation) -> dict:
        packed = observation if isinstance(observation, dict) else self.layout.merge(observation)
        self.layout.check_packed(packed)
        return packed

    def act(self, observation) -> Action:
        packed = self._packed(observation)
        g = jnp.asarray(packed["grid"], jnp.float32)
        lead = tuple(g.shape[: g.ndim - 3])
        n = int(np.prod(lead)) if lead else 1
        if self._first is None:
            first = None
        elif isinstance(self._first, str) or np.size(self._first) != n:   # "all" / another set of actors: all start
            first = jnp.ones((n,), bool)
        else:
            first = jnp.reshape(jnp.asarray(self._first, bool), (n,))
        record = self.trains and not self.evaluation_mode      # evaluation mode: no buffer insertion
        if record:
            self._record_obs(packed, n, first)
        self._act_key, k = jax.random.split(self._act_key)
        a, self.state = self.core.act(self.state, packed, k, first=first)
        self._first = None
        if record:
            self._buf["action"].append(jnp.reshape(a, (n,)))
            self._buf["logp"].append(self.state["last_logp"])
            self._buf["value"].append(self.state["last_value"])
        if not self.evaluation_mode:                             # evaluation compute is the harness's to account
            self._count_inference(n)
        sym = None
        if self.space.communication_bandwidth:
            self._act_key, ks = jax.random.split(self._act_key)
            sym = self.space.sample(ks, lead).communication_symbols
        return Action(a, sym)

    def _count_inference(self, n: int) -> None:
        est = self._flop_estimate(n)
        c = self.meta["counters"]
        if est is None or est.inference_per_actor_step is None or c["inference_flops"] is None:
            c["inference_flops"] = None
        else:
            c["inference_flops"] += est.inference_per_actor_step * n

    def _flop_estimate(self, n: int):
        if n not in self._flops:
            from ..benchmarks.compute_accounting import estimate_flops
            T = getattr(getattr(self.core, "hp", None), "n_steps", 1)
            self._flops[n] = estimate_flops(self.core, self.state, n, T)
        return self._flops[n]

    # ---------------------------------------------------------------- experience
    def _record_obs(self, packed, n, first):
        if self._buf is None or not self._buf["grid"]:
            hidden = self.state["hidden"]
            h0 = hidden if hidden.shape[0] == n else self.core.initial_hidden(n)
            self._buf = {k: [] for k in ("grid", "vec", "first", "action", "logp", "value", "reward", "done",
                                         "valid")}
            self._buf["h0"] = h0
        for k in ("grid", "vec"):
            self._buf[k].append(jnp.reshape(jnp.asarray(packed[k], jnp.float32), (n,) + self.layout.obs_shapes[k]))
        self._buf["first"].append(jnp.zeros((n,), bool) if first is None else first)

    def observe(self, transition) -> None:
        """Training: buffer the transition for the next update. Evaluation mode: episode-state update only; a
        learn.base core keeps no episode state besides its recurrent state (updated in act), so nothing happens."""
        if not self.trains or self.evaluation_mode:
            return
        if self._buf is None or len(self._buf["reward"]) >= len(self._buf["grid"]):
            raise RuntimeError("observe() without a preceding act()")
        n = self._buf["grid"][-1].shape[0]
        self._buf["reward"].append(jnp.reshape(jnp.asarray(transition.declared_reward, jnp.float32), (n,)))
        done = np.asarray(transition.terminated, bool) | np.asarray(transition.truncated, bool)
        self._buf["done"].append(jnp.reshape(jnp.asarray(done), (n,)))
        self._buf["valid"].append(jnp.reshape(jnp.asarray(transition.active, bool), (n,)))
        nxt = self._packed(transition.observation_t_plus_1)
        self._buf["last"] = {k: jnp.reshape(jnp.asarray(nxt[k], jnp.float32), (n,) + self.layout.obs_shapes[k])
                             for k in ("grid", "vec")}

    def reset_episode_state(self, mask=None) -> None:
        """Mark actors whose episode ended: their recurrent state is reset at the next act (learn.base `first`)."""
        if mask is None or isinstance(self._first, str):
            self._first = "all"
            return
        m = np.asarray(mask, bool).reshape(-1)
        if self._first is not None and np.size(self._first) != m.size:
            self._first = "all"               # another set of actors (e.g. an evaluation env): all start fresh
            return
        self._first = m if self._first is None else (np.asarray(self._first, bool) | m)

    def buffered_steps(self) -> int:
        return 0 if self._buf is None else len(self._buf["reward"])

    def update(self, budget: UpdateBudget | None = None) -> UpdateReport:
        if not self.trains:
            return UpdateReport(performed=False, skipped_reason=f"{self.name} does not learn")
        T = int(self.core.hp.n_steps)
        k = self.buffered_steps()
        if k < T:
            return UpdateReport(performed=False, skipped_reason=f"rollout buffer {k}/{T} steps")
        hp = self.core.hp
        grads = int(hp.update_epochs * hp.n_minibatches)
        b = self._buf
        n = b["grid"][0].shape[0]
        est = self._flop_estimate(n)
        short = None
        if budget is not None and budget.gradient_steps is not None and budget.gradient_steps < grads:
            short = f"budget of {budget.gradient_steps} gradient steps < {grads} of one PPO update"
        elif budget is not None and budget.training_flops is not None and est.training_per_update is not None \
                and budget.training_flops < est.training_per_update:
            short = "training-FLOP budget below one PPO update"
        if short is not None:                      # on-policy: the rollout cannot wait; it is discarded, not learned
            discarded = int(np.asarray(jnp.stack(b["valid"])).sum())
            self._buf = None
            return UpdateReport(performed=False, skipped_reason=short + "; rollout discarded",
                                metrics={"discarded_transitions": discarded})
        batch = {key: jnp.stack(b[key][:T]) for key in ("grid", "vec", "first", "action", "logp", "value",
                                                         "reward", "done", "valid")}
        if self._first is None:
            first_next = jnp.zeros((n,), bool)
        elif isinstance(self._first, str):
            first_next = jnp.ones((n,), bool)
        else:
            first_next = jnp.asarray(self._first, bool).reshape(n)
        batch["init_hidden"] = b["h0"]
        batch["last_value"] = self.core.policy_value(self.core.policy_params(self.state), self.state["hidden"],
                                                     b["last"], first_next)
        batch["last_grid"], batch["last_vec"] = b["last"]["grid"], b["last"]["vec"]
        self.state, metrics = self.core.update(self.state, batch)
        self._buf = None
        n_valid = int(np.asarray(batch["valid"]).sum())
        c = self.meta["counters"]
        c["gradient_updates"] += grads
        c["replayed_transitions"] += (hp.update_epochs - 1) * n_valid
        tf = est.training_per_update
        c["training_flops"] = None if (tf is None or c["training_flops"] is None) else c["training_flops"] + tf
        return UpdateReport(performed=True, gradient_updates=grads, consumed_transitions=n_valid,
                            replayed_transitions=(hp.update_epochs - 1) * n_valid, training_flops=tf,
                            planning_flops=0.0, metrics=metrics)

    def add_counters(self, **kw) -> None:
        """Fused path: the harness adds what it spent on this learner's behalf."""
        c = self.meta["counters"]
        for k, v in kw.items():
            c[k] = None if (v is None or c[k] is None) else c[k] + v

    def knowledge_state(self) -> bytes:
        """Weights, optimiser state, update RNG and update count (core STATE_KEYS without the recurrent state) and
        the number of buffered steps; not the recurrent state, pending episode starts or action-sampling key."""
        keep = {k: self.state[k] for k in (self.core.STATE_KEYS or tuple(self.state)) if k != "hidden"
                and not k.startswith("last_")}
        payload = {"core": self.core.name, "state": serialization.to_state_dict(jax.device_get(keep)),
                   "buffered_steps": self.buffered_steps()}
        return serialization.msgpack_serialize(payload)

    # ---------------------------------------------------------------- checkpoints
    def _header(self) -> dict:
        return {"format": CKPT_FORMAT, "contract": CONTRACT_VERSION, "adapter": self.name, "core": self.core.name,
                "config_sha256": config_fingerprint(self.config)}

    def save_checkpoint(self) -> bytes:
        if self.buffered_steps():
            raise RuntimeError(f"{self.name}: checkpoints are taken at update boundaries "
                               f"({self.buffered_steps()} buffered steps pending)")
        mode = 0 if self._first is None else (2 if isinstance(self._first, str) else 1)
        first = np.asarray(self._first, bool) if mode == 1 else np.zeros((0,), bool)
        payload = {"header": json.dumps(self._header(), sort_keys=True),
                   "core": self.core.save(self.state),
                   "act_key": np.asarray(jax.device_get(self._act_key)),
                   "first": first, "first_mode": np.asarray(mode, np.int32),
                   "meta": json.dumps(self.meta, sort_keys=True)}
        return serialization.msgpack_serialize(payload)

    def load_checkpoint(self, checkpoint: bytes) -> None:
        payload = serialization.msgpack_restore(checkpoint)
        header = json.loads(payload["header"])
        mine = self._header()
        for k in mine:
            if header.get(k) != mine[k]:
                raise ValueError(f"checkpoint {k}={header.get(k)!r} does not match this learner ({mine[k]!r})")
        seed = json.loads(serialization.msgpack_restore(payload["core"])["header"]).get("seed")
        if seed is not None and int(seed) != self.seed:     # adopt the checkpoint's lineage (seed of the run identity)
            self.seed = int(seed)
            self.core = self.make_core(self.config, self.seed)
        self.state = self.core.load(payload["core"])
        self._act_key = jnp.asarray(payload["act_key"])
        mode = int(payload["first_mode"])
        self._first = None if mode == 0 else ("all" if mode == 2 else np.asarray(payload["first"], bool))
        self.meta = json.loads(payload["meta"])
        self._buf = None

    # ---------------------------------------------------------------- description
    def describe_architecture(self) -> dict:
        core = self.core
        pri = core.declared_priors()
        return {"learner": self.name, "contract_version": CONTRACT_VERSION, "declared_priors": pri,
                "parameter_count": int(core.param_count()),
                "external_memory": {"kind": None, "bytes": 0,
                                    "note": "no memory beyond the per-actor recurrent state"},
                "recurrent_state": self._recurrent_state(),
                "training_mechanisms": list(self.training_mechanisms), "compute_counters": dict(self.meta["counters"]),
                "capabilities": sorted(self.capabilities()), "trains": self.trains,
                "core": {"module": type(core).__module__, "class": type(core).__name__, "hparams": core.hparams()}}

    def _recurrent_state(self) -> dict:
        h = self.core.initial_hidden(1)
        return {"per_actor_shape": list(h.shape[1:]), "reset": "zeros at episode start (reset_episode_state)"}


# ------------------------------------------------------------------------------------------------ baselines
class RandomLearner(CoreAdapter):
    """Uniform over the configuration's valid physical ids (learn.random_policy; ids 0..n_actions-1 from schema) and,
    in v3 parallel worlds, each symbol position uniform over 0..S (object path)."""
    name = "random"
    supports_symbols = True

    def make_core(self, config, seed):
        return RandomPolicy(config, seed)


class FrozenLearner(CoreAdapter):
    """learn.ppo_rnn.Frozen: the PPO-RNN network at its random initialisation (exactly RecurrentPPO's initial weights
    for the same seed and hyperparameters), never updated."""
    name = "frozen"

    def make_core(self, config, seed):
        return Frozen(config, seed, hp=self._core_kw.get("hp") or PPOHParams())


class _ConstantCore(LearnerBase):
    name = "constant"
    trains = False
    STATE_KEYS = ("hidden",)

    def __init__(self, cfg, seed, action_id: int = 0, n_actors=None):
        super().__init__(cfg, seed, n_actors)
        if not 0 <= int(action_id) < self.n_actions:
            raise ValueError(f"action id {action_id} outside [0, {self.n_actions})")
        self.action_id = int(action_id)

    def init(self):
        return {"hidden": self.initial_hidden(self.n_actors)}

    def initial_hidden(self, n):
        return jnp.zeros((n, 1), jnp.float32)

    def policy_params(self, ls):
        return {}

    def policy_step(self, params, hidden, obs, first, key):
        n = obs["grid"].shape[0]
        return hidden, jnp.full((n,), self.action_id, jnp.int32), jnp.zeros((n,), jnp.float32), \
            jnp.zeros((n,), jnp.float32)

    def policy_value(self, params, hidden, obs, first):
        return jnp.zeros((obs["grid"].shape[0],), jnp.float32)

    def hparams(self):
        return {"action_id": self.action_id}

    def declared_priors(self):
        return dict(TRACK_A_COMMON, track="D", learner=self.name, updates_weights=False,
                    algorithm=f"scripted diagnostic: always action id {self.action_id} (never evidence of learning)",
                    architecture=None, hyperparameters=self.hparams())


class ConstantLearner(CoreAdapter):
    """Scripted Track D diagnostic (e.g. the WAIT-only gating control of L1-A2): always one action id."""
    name = "constant"

    def make_core(self, config, seed):
        return _ConstantCore(config, seed, action_id=int(self._core_kw.get("action_id", 0)))
