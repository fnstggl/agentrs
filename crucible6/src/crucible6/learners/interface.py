"""v5 learner protocol (docs/INTERFACE_CONTRACTS_v5.md section 5; directive Part III sections 3-4).

    L = SomeLearner(...)                         # an adapter (learners.baselines, learners.ppo_adapter, ...)
    L.initialize(config, seed)
    action = L.act(observation)                  # batched over actors: Observation or packed {"grid","vec"} [N, ...]
    L.observe(transition)                        # env.experience.Transition (active-masked, batched)
    report = L.update(UpdateBudget(...))         # UpdateReport: what the update actually spent
    blob = L.save_checkpoint() ; L.load_checkpoint(blob)
    L.reset_episode_state(mask)                  # actors whose episode ended: episode state per the learner's policy
    L.reset_trial_state(mask)                    # actors whose k-episode same-world trial ended (default: no-op)
    L.set_evaluation_mode(True)                  # frozen evaluation: act / observe update episode state only
    L.knowledge_state() -> bytes                 # weights, optimiser, long-term memory, buffers (no episode state)
    L.knowledge_state_sha256() -> str            # its sha256 (available through FrozenView)
    d = L.describe_architecture()                # ARCHITECTURE_KEYS (priors, parameters, memory, mechanisms, compute)
    L.capabilities()                             # frozenset of OPTIONAL_CAPABILITIES the learner implements
    res = call_capability(L, "predict_future", ...)   # CapabilityResult: ok | unavailable | failed

Fused path. A learner whose acting and update are pure JAX functions exposes `fused_core()`: an object with the
functional API of crucible6.learn.base.LearnerBase (FusedCore below), which benchmarks.runner compiles into a jitted
rollout + update exactly as learn.train.FusedTrainer does today (no per-action Python). Its learner state dict lives
in `learner.state` (adapters keep it in sync). Learners without one run through the object path (one batched act /
observe / update call per environment step for all actors).

Evaluation mode (lead ruling, 2026-12-08). The declared reward is the learner's own training signal, so a learner
that takes the previous reward as an input receives it identically in training and in frozen evaluation: under
FrozenView, act() and observe() keep working, but only for episode-state updates (recurrent state, per-episode
memory, previous-reward inputs). No weight or optimiser update, no replay / buffer insertion, no long-term memory
write; the harness checks that knowledge_state() is byte-identical before and after, and evaluates a fresh learner
loaded from the checkpoint per trial, so nothing persists across evaluation trials or flows back into training.

Evaluation modes (benchmarks.runner.FrozenEvaluator; contract v5 5.4): "frozen_weights" (FrozenView; the harness
calls reset_episode_state AND reset_trial_state at every episode end, so nothing carries across episodes),
"memory_only_adaptation" (FrozenView; reset_trial_state only at trial ends, so a learner's declared cross-episode
memory may carry within a k-episode trial) and "continual_learning" (a disposable copy keeps learning). The learner's
part is the same in all three: honour evaluation mode in act / observe, keep everything evaluation must not change in
knowledge_state(), and clear cross-episode memory in reset_trial_state.

Isolation. act() receives only the v5 observation; observe() only the Transition (env.experience: o_t, a_t, o_t+1,
declared reward, terminated, truncated, active). Nothing else is ever passed: no world params, seeds, programs,
global state, evaluator info, family names, task descriptions or verifier outcomes.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple, Protocol, runtime_checkable

CONTRACT_VERSION = "crucible6.learner/v5"
OPTIONAL_CAPABILITIES = ("predict_future", "predict_action_effect", "plan", "propose_goal", "discover_skill",
                         "consolidate")
ARCHITECTURE_KEYS = ("learner", "contract_version", "declared_priors", "parameter_count", "external_memory",
                     "training_mechanisms", "compute_counters", "capabilities", "trains")
COMPUTE_COUNTER_KEYS = ("gradient_updates", "replayed_transitions", "imagined_transitions", "training_flops",
                        "planning_flops", "inference_flops")


# ------------------------------------------------------------------------------------------------ capabilities
class CapabilityUnavailable(NotImplementedError):
    """The learner does not implement this optional capability (by declaration; not a failure)."""


class CapabilityFailed(RuntimeError):
    """A DECLARED capability raised or returned an invalid result."""


class CapabilityResult(NamedTuple):
    name: str
    status: str                  # "ok" | "unavailable" | "failed"
    value: Any = None
    error: str | None = None


def call_capability(learner, name: str, *args, **kw) -> CapabilityResult:
    """Call an optional capability and classify the outcome. UNAVAILABLE: not in learner.capabilities() (nothing is
    called). FAILED: declared, but the call raised (including CapabilityUnavailable from a declared capability, which
    is an inconsistent declaration). OK: declared and returned."""
    if name not in OPTIONAL_CAPABILITIES:
        raise ValueError(f"unknown capability {name!r}; one of {OPTIONAL_CAPABILITIES}")
    if name not in learner.capabilities():
        return CapabilityResult(name, "unavailable")
    try:
        value = getattr(learner, name)(*args, **kw)
    except CapabilityUnavailable as e:
        return CapabilityResult(name, "failed", error=f"declared but raised CapabilityUnavailable: {e!r}")
    except Exception as e:  # noqa: BLE001 - the benchmark records every failure mode
        return CapabilityResult(name, "failed", error=f"{type(e).__name__}: {e}")
    return CapabilityResult(name, "ok", value)


# ------------------------------------------------------------------------------------------------ budgets, reports
@dataclass(frozen=True)
class UpdateBudget:
    """Upper bounds the harness allocates to one update() call; None = the learner's own schedule. A learner never
    exceeds a bound; it reports what it actually spent in UpdateReport."""
    gradient_steps: int | None = None
    training_flops: float | None = None
    planning_flops: float | None = None
    imagined_transitions: int | None = None
    wall_seconds: float | None = None


@dataclass
class UpdateReport:
    """What one update() spent. `consumed_transitions`: real transitions taken from the learner's buffer by this
    update (not new experience; the harness counts experience when transitions are observed)."""
    performed: bool = False
    gradient_updates: int = 0
    consumed_transitions: int = 0
    replayed_transitions: int = 0
    imagined_transitions: int = 0
    training_flops: float | None = 0.0
    planning_flops: float | None = 0.0
    metrics: dict = field(default_factory=dict)
    skipped_reason: str | None = None


# ------------------------------------------------------------------------------------------------ fused core
@runtime_checkable
class FusedCore(Protocol):
    """Functional API compiled by the fused harness (implemented by crucible6.learn.base.LearnerBase subclasses).
    Every function is pure and batched over a flat actor axis N; obs = packed {"grid": [N, V, V, C], "vec": [N, D]}."""
    trains: bool
    n_actions: int
    obs_shapes: dict

    def init(self) -> dict: ...                                              # learner state dict
    def initial_hidden(self, n: int): ...
    def policy_params(self, ls): ...
    def policy_step(self, params, hidden, obs, first, key): ...             # -> hidden, action, logp, value
    def policy_value(self, params, hidden, obs, first): ...
    def update_ex(self, params, opt_state, extra, batch, rng, axis_name=None): ...   # -> params, opt, extra, rng, m
    def init_extra(self, ls, n_actors: int): ...
    def store_extra(self, ls, extra): ...
    def save(self, ls) -> bytes: ...
    def load(self, data: bytes) -> dict: ...


# ------------------------------------------------------------------------------------------------ the protocol
class Learner(abc.ABC):
    """Architecture-independent learner (Part III section 4). Batched: one call acts for every actor."""

    name = "learner"
    contract_version = CONTRACT_VERSION

    @abc.abstractmethod
    def initialize(self, config, seed: int) -> None:
        """Fresh learner for this configuration (observation layout and action space are resolved from `config`)."""

    @abc.abstractmethod
    def act(self, observation) -> Any:
        """env.capabilities.Action for every actor of `observation` (env.observation.Observation or packed)."""

    @abc.abstractmethod
    def observe(self, transition) -> None:
        """Receive the batched Transition of the last act (only active slots are experience)."""

    @abc.abstractmethod
    def update(self, budget: UpdateBudget) -> UpdateReport:
        """Learn within `budget`; report the actual expenditure. A non-learning learner returns performed=False."""

    @abc.abstractmethod
    def save_checkpoint(self) -> bytes:
        """Every persistent learner variable (weights, optimiser, recurrent state, RNG, memory) as bytes;
        deterministic: save -> load -> save is byte-identical."""

    @abc.abstractmethod
    def load_checkpoint(self, checkpoint: bytes) -> None:
        ...

    @abc.abstractmethod
    def reset_episode_state(self, mask=None) -> None:
        """The actors in `mask` (all if None) ended an episode: reset episode-specific state (recurrent state,
        episodic memory) according to the learner's declared policy, keeping accumulated knowledge (weights,
        optimiser state, long-term memory). A learner with cross-episode memory may keep it until the trial ends."""

    def reset_trial_state(self, mask=None) -> None:
        """The actors in `mask` (all if None) ended a k-episode same-world trial (the next episode is in another
        world). Default: nothing beyond reset_episode_state, which the harness has already called for them."""

    # ---------------------------------------------------------------- evaluation mode (frozen evaluation)
    def set_evaluation_mode(self, on: bool) -> None:
        """On: act() and observe() update episode state only (recurrent state, per-episode memory, previous-reward
        inputs); no weight or optimiser update, no replay / buffer insertion, no long-term memory write. Learners
        whose observe() learns must honour it; the harness verifies it with knowledge_state()."""
        self._evaluation_mode = bool(on)

    @property
    def evaluation_mode(self) -> bool:
        return bool(getattr(self, "_evaluation_mode", False))

    def knowledge_state(self) -> bytes:
        """Deterministic bytes of everything evaluation must not change: weights, optimiser state, long-term or
        external memory, replay buffers (NOT episode state: recurrent state, per-episode memory, action-sampling
        RNG). Default: save_checkpoint(), which is only correct for learners without episode state; learners with
        episode state override it."""
        return self.save_checkpoint()

    def knowledge_state_sha256(self) -> str:
        """sha256 of knowledge_state(): what a verifier compares before and after a frozen evaluation (WS-DX)."""
        import hashlib
        return hashlib.sha256(self.knowledge_state()).hexdigest()

    @abc.abstractmethod
    def describe_architecture(self) -> dict:
        """ARCHITECTURE_KEYS: declared priors, parameter count, external memory, training mechanisms, compute
        counters (COMPUTE_COUNTER_KEYS), capabilities, trains."""

    # ---------------------------------------------------------------- optional capabilities
    def capabilities(self) -> frozenset:
        return frozenset()

    def predict_future(self, observation_history, candidate_action_sequence, horizon: int):
        raise CapabilityUnavailable("predict_future")

    def predict_action_effect(self, observation, action):
        raise CapabilityUnavailable("predict_action_effect")

    def plan(self, observation, budget: UpdateBudget | None = None):
        raise CapabilityUnavailable("plan")

    def propose_goal(self, observation):
        raise CapabilityUnavailable("propose_goal")

    def discover_skill(self, trajectories):
        raise CapabilityUnavailable("discover_skill")

    def consolidate(self, budget: UpdateBudget | None = None):
        raise CapabilityUnavailable("consolidate")

    # ---------------------------------------------------------------- fused path (optional)
    def fused_core(self) -> FusedCore | None:
        return None


def validate_architecture_description(d: dict) -> None:
    missing = [k for k in ARCHITECTURE_KEYS if k not in d]
    if missing:
        raise ValueError(f"describe_architecture() lacks {missing}")
    cc = d["compute_counters"]
    miss_cc = [k for k in COMPUTE_COUNTER_KEYS if k not in cc]
    if miss_cc:
        raise ValueError(f"compute_counters lacks {miss_cc}")
    if d["contract_version"] != CONTRACT_VERSION:
        raise ValueError(f"contract_version {d['contract_version']!r} != {CONTRACT_VERSION!r}")
    bad = set(d["capabilities"]) - set(OPTIONAL_CAPABILITIES)
    if bad:
        raise ValueError(f"unknown capabilities {sorted(bad)}")
    if not isinstance(d["parameter_count"], int) or d["parameter_count"] < 0:
        raise ValueError("parameter_count must be a non-negative int")
    mem = d["external_memory"]
    if not isinstance(mem, dict) or "kind" not in mem or "bytes" not in mem:
        raise ValueError("external_memory must be a dict with kind and bytes")


class FrozenView:
    """View of a learner for frozen-checkpoint evaluation. It switches the learner to evaluation mode, forwards
    act(), observe() (episode-state updates only: recurrent state, per-episode memory, previous-reward inputs),
    reset_episode_state() and reset_trial_state(), and blocks update, load_checkpoint, consolidate, discover_skill,
    initialize, set_evaluation_mode and attribute writes (EvaluationViolation). `close()` leaves evaluation mode.
    The harness wraps a FRESH learner loaded from the checkpoint and compares knowledge_state() before and after."""

    _BLOCKED = frozenset({"update", "load_checkpoint", "consolidate", "discover_skill", "initialize",
                          "set_evaluation_mode"})

    def __init__(self, learner):
        object.__setattr__(self, "_learner", learner)
        learner.set_evaluation_mode(True)

    def close(self) -> None:
        object.__getattribute__(self, "_learner").set_evaluation_mode(False)

    def __getattr__(self, name):
        if name in FrozenView._BLOCKED:
            def blocked(*a, **k):
                raise EvaluationViolation(f"{name}() during frozen evaluation")
            return blocked
        return getattr(object.__getattribute__(self, "_learner"), name)

    def __setattr__(self, name, value):
        raise EvaluationViolation("frozen evaluation cannot modify the learner")


class EvaluationViolation(RuntimeError):
    pass


Factory = Callable[[], Learner]
