"""Experience pipeline (SWM3): every finished episode is persisted before learning starts, and a durable job queue
turns it -- deterministically, without an LLM -- into a structured, parameterized experience stored in the
knowledge repository as an ``example`` entry (payload ``swm3.experience/1``).

* ``store``     atomic files under ``<root>/experience/`` (raw records, jobs, outcomes, associations, holds)
* ``extract``   eligibility, parameterization, dependency slice, signatures (rules in its docstring)
* ``pipeline``  ``ExperiencePipeline``: record / recover / drain, hygiene gate, dedup, enrichment job
* ``enrich``    prompt and validation of the optional LLM enrichment
* ``serving``   ``experiences_for(source, instruction, scope, k)``, ``render(exp, max_tokens)``, ``ExperiencePlugin``
* ``backfill``  ``python -m swm2.experience.backfill <system_root> [--dry-run]``
* ``audit``     ``audit(system_root)`` / ``python -m swm2.experience.audit <system_root>``
* ``leaks``     independent re-scan of a stored experience against its source records (gate and audit)

``SWMConfig``: ``experience_pipeline`` (default on), ``experience_enrich`` (off), ``experience_serving`` (off),
``experience_recover_orphans`` (off), ``experience_k``, ``experience_tokens``, ``experience_enrich_max_tokens``.
"""
from .extract import PAYLOAD_TYPE, SKIP_REASONS, VERSION, extract
from .pipeline import AUTHOR, HIDDEN_CONTEXT, POINTS, ExperiencePipeline, build_raw, experience_id, raw_from_trace
from .serving import ExperiencePlugin, ScoredExperience, all_experiences, experiences_for, render

__all__ = ["AUTHOR", "HIDDEN_CONTEXT", "PAYLOAD_TYPE", "POINTS", "SKIP_REASONS", "VERSION", "ExperiencePipeline",
           "ExperiencePlugin", "ScoredExperience", "all_experiences", "build_raw", "experience_id",
           "experiences_for", "extract", "raw_from_trace", "render"]
