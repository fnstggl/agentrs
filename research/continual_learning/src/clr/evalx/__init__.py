"""clr.evalx — independent evaluator, registry, resumable runner, §11 metrics and negative controls (EVAL-HARDEN).

Contract: PROTOCOL.md (changes in CHANGELOG.md). How to register and run an experiment: README.md.
"""
from .episodes import Capability, Episode, episode_from_stream, public_spec, stream_episode
from .evaluator import EvalConfig, EvalFailure, Evaluator, LearnerSpec
from .leakage import LeakageError, audit_episode
from .metrics import compute as compute_metrics

__all__ = ["Capability", "Episode", "EvalConfig", "EvalFailure", "Evaluator", "LeakageError", "LearnerSpec",
           "audit_episode", "compute_metrics", "episode_from_stream", "public_spec", "stream_episode"]
