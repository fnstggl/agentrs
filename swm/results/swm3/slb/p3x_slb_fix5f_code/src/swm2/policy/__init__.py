"""SWM3 policy learning: a hidden business policy induced from score feedback (``SWMConfig.policy_learning``).

    features   decision cases from raw episodes (looked-up field values, the decision with its choice arguments)
    induce     deterministic decision-list induction with contrast from lower-score rows; ``advise``
    store      ``PolicyStore``: rows, request kinds, versions, policy-change cuts, exploration log, LLM proposals
    render     the compact decision table and the per-request line
    plugin     ``PolicyPlugin``: task start / after the identifying lookup / as soon as the condition is evaluable
    llm        one focused, structured learner call: hypotheses and names, accepted only if they fit the rows
    api        stable hand-off of settled rules (machine-evaluable predicates) for skill compilation
"""
from .features import episode_case
from .induce import advise, induce_kind
from .plugin import PolicyPlugin
from .store import DEFAULTS, PolicyStore, options

__all__ = ["DEFAULTS", "PolicyPlugin", "PolicyStore", "advise", "episode_case", "induce_kind", "options"]
