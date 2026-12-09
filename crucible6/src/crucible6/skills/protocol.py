"""Declared constants of the skill-verification protocol (docs/SKILLS.md sections 2-5). EVALUATOR SIDE.

Every output of the instrument carries `protocol_sha256()`; a change of any value here is a protocol change with a new
version string, never a threshold moved after seeing a learner's results.
"""
from __future__ import annotations

import hashlib
import json

PREDICATES = ("grasp", "release", "react", "credit_pos", "heat_front", "front_matter", "face_matter", "moved",
              "turned")
PREDICATE_CLASS = {"grasp": "external", "release": "external", "react": "external", "credit_pos": "external",
                   "heat_front": "external", "front_matter": "external", "face_matter": "relational",
                   "moved": "locomotion", "turned": "locomotion"}
SKILL_PREDICATES = tuple(p for p in PREDICATES if PREDICATE_CLASS[p] != "locomotion")
LOCOMOTION_PREDICATES = tuple(p for p in PREDICATES if PREDICATE_CLASS[p] == "locomotion")
USEFUL_EVENT = "credit_pos"          # "contribution to subsequent discoveries": positive credited intake events

SKILL_PROTOCOL = {
    "version": "sk-verify/v1.2 (R1, 2026-12-09)",
    "changes": ["v1.1 (development calibration, before any learner result): state predicates (face_matter, moved, "
                "turned) are evaluated at the segment's own end, not after the lag (the lag let the next behaviour "
                "decide them); criterion (iv) gates on BOTH the per-segment test (the skill's consequence in its own "
                "segments disappears when its actions are suppressed, and not when matched placebo segments are) "
                "and the episode-level test (suppressing the skill removes more consequence events per "
                "agent-episode than matched placebo segments)",
                "v1.2 (lead ruling 2026-12-09, prospective; v1.1 verdicts stand): criterion (vi) compares a candidate "
                "only with the matched control's candidates of the same tier and level (explicit level l with "
                "explicit level l; a motif with the same motif)"],
    "vi_comparison": "same tier and level (explicit: same level; implicit: same motif)",
    "predicates": {p: PREDICATE_CLASS[p] for p in PREDICATES},
    "effect_lag_ticks": 2,
    "min_median_extent": 2,
    "min_segments_V": 20,
    "min_worlds_V": {"absolute": 3, "fraction": 0.2},
    "max_time_share": 0.8,
    "i_margin": 0.05,
    "i_alpha_holm": 0.05,
    "ii_min_learner_terminated_fraction": 0.5,
    "iii_min_positive_world_fraction": 0.5,
    "iv_min_attributable_share": 0.2,
    "iv_placebo": "WAIT replacements in windows of the skill's extents at random ticks outside the skill",
    "iv_tests": ["per-segment: CI95 lo of (base - suppressed) and (placebo - suppressed) per-segment consequence "
                 "rates > 0", "episode: CI95 lo of (base - suppressed) and (placebo - suppressed) consequence events "
                 "per agent-episode > 0 and attributable share >= iv_min_attributable_share"],
    "v_min_containment_fraction": 0.5,
    "bootstrap_resamples": 4000,
    "bootstrap_stream_prefix": "crucible6/skills/verify",
    "independent_unit": "world (one generated layout); episodes x agents averaged per world",
    "implicit_motif_lengths": [2, 3, 4, 5, 6],
    "implicit_max_candidates": 12,
    "implicit_screen_most_frequent": 40,
    "implicit_min_occurrences_D": 20,
    "selection": "consequence predicate chosen on D (largest CI95 lower bound of excess over placebo among external and "
                 "relational predicates); every gating test on V",
    "verified_requires": "(0), (i), (iii), (iv), (ii) explicit tier, (vi) learners; external or relational "
                         "consequence (locomotion-only: motor routine)",
}


def protocol_sha256() -> str:
    return hashlib.sha256(json.dumps(SKILL_PROTOCOL, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
