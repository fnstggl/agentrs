"""v5 learner protocol (docs/INTERFACE_CONTRACTS_v5.md section 5; directive Part III sections 3-4).

    L = SomeLearner(...)                         # an adapter (learners.baselines, learners.ppo_adapter, ...)
    L.initialize(config, seed)
    action = L.act(observation)                  # batched over actors: Observation or packed {"grid","vec"} [N, ...]
    L.observe(transition)                        # env.experience.Transition (active-masked, batched)
    report = L.update(UpdateBudget(...))         # UpdateReport: what the update actually spent
    blob = L.save_checkpoint() ; L.load_checkpoint(blob)
    L.reset_episode_state(mask)                  # actors whose episode ended: fresh recurrent / episodic state
    d = L.describe_architecture()                # ARCHITECTURE_KEYS (priors, parameters, memory, mechanisms, compute)
    L.capabilities()                             # frozenset of OPTIONAL_CAPABILITIES the learner implements
    res = call_capability(L, "predict_future", ...)   # CapabilityResult: ok | unavailable | failed

Fused path. A learner whose acting and update are pure JAX functions exposes `fused_core()`: an object with the
functional API of crucible6.learn.base.LearnerBase (FusedCore below), which benchmarks.runner compiles into a jitted
rollout + update exactly as learn.train.FusedTrainer does today (no per-action Python). Its learner state dict lives
in `learner.state` (adapters keep it in sync). Learners without one run through the object path (one batched act /
observe / update call per environment step for all actors).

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
        """Reset episode-specific state (recurrent state, episodic memory) of the actors in `mask` (all if None),
        keeping accumulated knowledge (weights, optimiser state, long-term memory)."""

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
    """Act-only view of a learner for frozen-checkpoint evaluation: observe / update / load_checkpoint /
    consolidate raise EvaluationViolation, so evaluation can neither change weights nor feed data into memory."""

    _BLOCKED = frozenset({"observe", "update", "load_checkpoint", "consolidate", "discover_skill", "initialize"})

    def __init__(self, learner):
        object.__setattr__(self, "_learner", learner)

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
