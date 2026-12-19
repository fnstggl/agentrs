"""Bayesian Mechanism Revision Engine (BMRE), stage 1 -- LLM-free.

When a learned rule is contradicted, decide WHY by keeping competing executable explanations (``hypotheses``),
scoring them by Bayesian model comparison with description-length priors and honest prospective / held-out credit
(``posterior``, ``priors``), with an explicit observation-reliability model (``observation_model``), change-point
monitors over conditional predictions (``change_point``), probes chosen by expected information gain
(``experiment_design``), a minimum-expected-loss revision policy (``revision_policy``) and a registry of immutable
mechanism versions with reactivation (``registry``). ``engine.BMRE`` ties them together; ``legacy`` adapts the
existing SWM ``consolidation.model.diagnose`` as a baseline. See INTEGRATION.md. Not wired into any learner.
"""
from .engine import BMRE, EngineConfig
from .evidence import AUDIT, EvidenceLog, Obs, Schema
from .hypotheses import CAUSES, UNKNOWN, Hypothesis
from .priors import Priors
from .registry import Registry

__all__ = ["BMRE", "EngineConfig", "AUDIT", "EvidenceLog", "Obs", "Schema", "CAUSES", "UNKNOWN", "Hypothesis",
           "Priors", "Registry"]
