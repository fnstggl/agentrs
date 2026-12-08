"""clr.components — shared components for every candidate architecture (RES-G, workstream G, session 2).

  exact_sum   exact integer accumulation (bitwise order-invariant, retractable, mergeable) + canonical solve/dot
  evidence    Component B: LinearEvidence — exact local evidence mechanism (§14 interface, NIG posterior, ledger)
  registry    Component A: FeatureFamily / FeatureRegistry (immutable content-hashed families, tombstones,
              migrations, checksummed manifest), HistoryEnvelope, FullArchive, ReservoirArchive, WindowBuffer
  admission   Component A: AdmissionTransaction (§13 steps 1-7, Case 1 / Case 2, never silent zero-fill)
  solvers     solver study: exact / exact-to-tolerance / approximate solvers with labels and measured errors
  learners    evaluator-compatible learners for E-B7 (expansion variants) and the Component G probe
  sparse_memory  Component G: routed block memory, sparse co-activation memory and equal-budget baselines

Research notes: NOTES.md; progress: PROGRESS.md; proposed KB lines: KB_ENTRIES.md.
"""
from .evidence import EvidenceConflict, LinearEvidence, MergeConflict, SolverError
from .registry import (FeatureFamily, FeatureRegistry, FullArchive, HistoryEnvelope, MigrationRecord, RegistryError,
                       ReservoirArchive, WindowBuffer, affine_family, pairs_family, random_family)
from .admission import AdmissionPolicy, AdmissionResult, AdmissionTransaction

__all__ = ["AdmissionPolicy", "AdmissionResult", "AdmissionTransaction", "EvidenceConflict", "FeatureFamily",
           "FeatureRegistry", "FullArchive", "HistoryEnvelope", "LinearEvidence", "MergeConflict", "MigrationRecord",
           "RegistryError", "ReservoirArchive", "SolverError", "WindowBuffer", "affine_family", "pairs_family",
           "random_family"]
