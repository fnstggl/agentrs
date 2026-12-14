"""swm2.consolidation (SWM3): consolidation as an evidence-driven process.

Behind ``SWMConfig.consolidation_v2`` (default off). When on, the knowledge pass of L3 is ``consolidate``:

* three explicit layers -- E evidence (``EvidenceStore``, append-only, read-only here), H candidate abstractions
  (status hypothesis), A active knowledge (status confirmed) -- plus quarantine and closed versions (``model``);
* evidence accounting over distinct episodes and a Beta/Laplace ``confidence`` written to every entry;
* abstraction as hypothesis testing: cluster, generalize, search E for contradictions, specialize with explicit
  exceptions / conditions, validate on held-out episodes, promote only then (``engine``);
* contradictions decided by explicit criteria (``model.diagnose``): environment changed -> versions; confined to a
  scope or an observable condition -> narrowed / exception; unobserved per-episode condition -> conditioned on a
  probe; single outlier -> confidence only; otherwise quarantine;
* a regression gate on every replacement and withdrawal (``retention``), failing closed where no probe covers an
  entry, a run-level retention threshold, and ``rollback(run_id)`` (three-way after later writes);
* support established by the evidence layer only (a claim must HOLD in an episode; frozen ``learn=False`` episodes
  contradict but never promote), a deterministic text-vs-claim check (``textclaim``), idempotent runs with
  hysteresis between quarantine and restore, and manual restores that pin;
* a machine-readable run report with ranked learning targets, and briefings that separate settled from provisional.
"""
from .api import (AUTHOR, active_set, as_of, confidence_distribution, consolidate, layer_counts, load_report,
                  quarantined, restore_entry, rollback, system_knowledge_pass)
from .evidence import EpisodeRecord, EvidenceStore, Observation, family_of, record_from_trace
from .model import (ABS_PAYLOAD, LEVELS, MECHANISMS, NS, Claim, ConsolidationConfig, Decision, claims_of, confidence,
                    diagnose, evaluate, layer_of)
from .retention import Probe, build_probes, check
from . import textclaim

__all__ = ["ABS_PAYLOAD", "AUTHOR", "LEVELS", "MECHANISMS", "NS", "Claim", "ConsolidationConfig", "Decision",
           "EpisodeRecord", "EvidenceStore", "Observation", "Probe", "active_set", "as_of", "build_probes", "check",
           "claims_of", "confidence", "confidence_distribution", "consolidate", "diagnose", "evaluate", "family_of",
           "layer_counts", "layer_of", "load_report", "quarantined", "record_from_trace", "restore_entry",
           "rollback", "system_knowledge_pass", "textclaim"]
