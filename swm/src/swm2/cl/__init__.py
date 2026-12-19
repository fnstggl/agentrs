"""Continual library learner (ConceptARC program, 2026-12-18): experience as executable abstractions, a learned
recognition prior and episodic programs, used by model-free composition search and by the model as callable API.
See results/swm3/conceptarc/ARCHITECTURE.md."""
from .agent import DEFAULT, ContinualAgent, demo_hash
from .library import Library

__all__ = ["ContinualAgent", "Library", "DEFAULT", "demo_hash"]
