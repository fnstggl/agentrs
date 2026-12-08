"""Learners behind the v5 interface (docs/INTERFACE_CONTRACTS_v5.md): the protocol (`interface`) and adapters.

Adapters (imported lazily so `import crucible6.learners` stays light): learners.baselines (RandomLearner,
FrozenLearner, ConstantLearner), learners.ppo_adapter (RecurrentPPO); other workstreams add cam_adapter,
world_model_adapter, curiosity_adapter.
"""
from .interface import (ARCHITECTURE_KEYS, COMPUTE_COUNTER_KEYS, CONTRACT_VERSION, OPTIONAL_CAPABILITIES,  # noqa: F401
                        CapabilityFailed, CapabilityResult, CapabilityUnavailable, EvaluationViolation, FrozenView,
                        FusedCore, Learner, UpdateBudget, UpdateReport, call_capability,
                        validate_architecture_description)


def __getattr__(name):
    if name in ("RandomLearner", "FrozenLearner", "ConstantLearner", "CoreAdapter"):
        from . import baselines
        return getattr(baselines, name)
    if name == "RecurrentPPO":
        from . import ppo_adapter
        return ppo_adapter.RecurrentPPO
    raise AttributeError(name)
