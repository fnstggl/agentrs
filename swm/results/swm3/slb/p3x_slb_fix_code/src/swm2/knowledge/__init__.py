"""swm2.knowledge -- the persistent knowledge substrate of the SWM Phase II architecture.

A git-versioned directory of typed, scoped, dated, provenance-tagged entries (facts/rules, references to
world-model mechanisms and skills, worked examples, docket questions, evidence records, contradiction records),
written through atomic validated transactions and served to the acting agent as a bounded push package plus a
pull tool. See CONTRACT.md for the API contract and NOTICE for the hermit (Apache-2.0) attribution.

Quick start::

    from swm2.knowledge import Repository, Entry, Scope
    repo = Repository.init("/path/to/kr")                      # or Repository.open(...)
    with repo.transaction("learned from block 3", t=36) as tx:
        tx.add(Entry(id="r-refund-original-card", kind="rule", brief="Refunds go to the original card",
                     scope=Scope(paths=["retail/returns"], excludes=["retail/returns/exchange"]),
                     derived_from=["e17"]))
    pkg = repo.package(task="customer wants a refund", scope="retail/returns", budget_tokens=1200)
    print(pkg.text)
"""
from .consolidate import (ConsolidationReport, DuplicateGroup, MergeCandidate, compression_report, deduplicate,
                          find_near_duplicates, find_value_conflicts, merge, merge_candidates, merge_duplicate,
                          record_contradiction, resolve_contradiction, similar_pairs)
from .docket import (OVERFLOW_POLICIES, DocketItem, SettleMatch, advance, as_dicts, close_question,
                     contradiction_question, docket, open_question, promote_deferred, settleable)
from .hygiene import (POLICY_DEFAULTS, DuplicateCandidate, EpisodeIndex, WritePolicy, claim_signature,
                      identifier_tokens, outcome_claim, outcome_gate, outcome_gate_for, grading_claims,
                      negative_outcome_claim, policy_of, promotion_check, support_episodes,
                      unresolved_contradictions, widening_check, widens, write_duplicates)
from .gitstore import AUTHOR_EMAIL_DOMAIN, canonical_author, git_identity
from .repository import (HAND_EDIT_AUTHOR, CommitResult, LockError, Repository, SnapshotInfo, Transaction,
                         authorship_report, commit_author_class)
from .retrieval import BM25Index, CorpusStats, HashingEmbedder, tokenize
from .schema import (ACTIVE_STATUSES, BRIEF_MAX_CHARS, CATALOG_KINDS, KINDS, KNOWLEDGE_KINDS, STATUSES, Candidate,
                     ContradictionInfo, DriftEvent, Entry, FormatError, Question, Scope, SettleCase,
                     ValidationError, approx_tokens, norm_path, scope_relation, validate_entry)
from .serving import TOOL_SPEC, Package, WMSession, build_package, learner_index, parse_tool_call
from .view import Hit, KnowledgeView, render_entry

__all__ = [
    "Repository", "Transaction", "CommitResult", "SnapshotInfo", "LockError", "KnowledgeView", "Hit",
    "Entry", "Scope", "DriftEvent", "Question", "SettleCase", "Candidate", "ContradictionInfo",
    "KINDS", "KNOWLEDGE_KINDS", "CATALOG_KINDS", "STATUSES", "ACTIVE_STATUSES", "BRIEF_MAX_CHARS",
    "ValidationError", "FormatError", "validate_entry", "norm_path", "scope_relation", "approx_tokens",
    "build_package", "Package", "WMSession", "TOOL_SPEC", "parse_tool_call", "render_entry", "learner_index",
    "docket", "settleable", "open_question", "advance", "close_question", "DocketItem", "SettleMatch", "as_dicts",
    "promote_deferred", "OVERFLOW_POLICIES", "authorship_report", "commit_author_class", "HAND_EDIT_AUTHOR",
    "AUTHOR_EMAIL_DOMAIN", "git_identity", "canonical_author",
    "find_near_duplicates", "find_value_conflicts", "merge_candidates", "similar_pairs", "deduplicate", "merge",
    "record_contradiction", "resolve_contradiction", "compression_report", "ConsolidationReport",
    "DuplicateGroup", "MergeCandidate", "BM25Index", "CorpusStats", "HashingEmbedder", "tokenize",
    "merge_duplicate", "contradiction_question", "POLICY_DEFAULTS", "WritePolicy", "policy_of", "EpisodeIndex",
    "DuplicateCandidate", "claim_signature", "identifier_tokens", "outcome_claim", "outcome_gate", "outcome_gate_for", "grading_claims", "negative_outcome_claim",
    "promotion_check",
    "support_episodes", "unresolved_contradictions", "widening_check", "widens", "write_duplicates",
]
