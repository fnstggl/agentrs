"""certgate — RES-G's certified gated features (``clr.components`` ExpansionLearner[certzero]) as a standalone evalx
candidate learner (IMPL-B, Phase 5). Factory: ``clr.candidates.certgate:build``. README.md documents every deviation;
READY lists factory names, supported families and the dev-seed grid."""
from .learner import CertGateLearner, build

__all__ = ["CertGateLearner", "build"]
