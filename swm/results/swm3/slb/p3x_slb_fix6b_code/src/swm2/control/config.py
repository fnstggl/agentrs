"""``ControlConfig``: every knob of the utilization controller in one place (``SWMConfig.control`` holds overrides).

Score of a candidate at a decision point (all terms in [0, 1] before weighting; ``swm2.control.select.score``)::

    score = w_relevance * relevance          0.75 * tf-idf cosine(query, item text) + 0.25 * structural match
                                             (share of the item's services named in the instruction or seen so far);
                                             1.0 for an item whose trigger just fired (its gating predicate is TRUE)
          + w_evidence  * evidence           0.5 * status prior (confirmed / observed 1.0, hypothesis 0.5,
                                             provisional 0.3) + 0.5 * confidence
          + w_utility   * utility            use_utility=False: the fixed prior of the item's kind (utility_prior);
                                             use_utility=True: mean - utility_z * sd of the Beta posterior of the
                                             episode outcome when the item was shown AND followed, whose prior is
                                             the kind prior with weight utility_strength (so a new item starts
                                             below the fixed prior and has to earn its place)
          - w_tokens    * tokens / budget_tokens
          - w_overhead  * 1                  flat cost of putting one more item in front of the executor
          - w_risk      * risk               0.5 * share of soft predicates that are UNKNOWN + share of evidence
                                             against + 1.0 when the item is flagged for quarantine review

An item is injected only if relevance >= min_relevance, confidence >= min_confidence, score >= min_score, no
predicate is FALSE and no gating predicate is UNKNOWN; then conflicts, redundancy, max_items, max_per_kind and the
token budgets apply (budget_tokens per decision point, task_budget_tokens over the whole task -- one-line plan step
reminders count against the task budget only). The task budget is a HARD cap on everything the controller puts in
front of the executor: the brief with its header and separators, every turn note with its header, every reminder
and every answer of the recall tool. With nothing above the floor nothing is injected (and the executor prompt is
the plain agent's)."""
from __future__ import annotations

import dataclasses
from typing import Any

KINDS = ("constraint", "procedure", "pitfall", "map_route", "fact", "prediction", "source_hint", "skill",
         "trajectory")
DEFAULT_KINDS = ("constraint", "procedure", "pitfall", "map_route", "fact", "prediction", "source_hint", "skill")


@dataclasses.dataclass
class ControlConfig:
    # ---- budgets
    max_items: int = 3             # per decision point
    max_per_kind: int = 2          # ... of which at most this many of one kind (cheap operation cards must not
                                   # crowd out the one plan or source hint that fits)
    budget_tokens: int = 400       # per decision point
    task_budget_tokens: int = 1200  # over all decision points of one task
    item_max_tokens: int = 260
    recall_tokens: int = 400       # the on-demand lookup tool's answer
    # ---- floors
    min_relevance: float = 0.12
    min_score: float = 0.50
    min_confidence: float = 0.5
    redundancy: float = 0.8        # Jaccard of two items' operation sets at which the lower-scored one is dropped
    # ---- weights
    w_relevance: float = 1.0
    w_evidence: float = 0.5
    w_utility: float = 0.5
    w_tokens: float = 0.3
    w_overhead: float = 0.1
    w_risk: float = 0.5
    # ---- utility statistics (observational; ``swm2.control.utility``)
    use_utility: bool = True       # the learned utility term (False: the neutral constant 0.5)
    learn_utility: bool = True     # update the per-item statistics after each learning episode
    use_causal_estimates: bool = False  # prefer recorded A/B ablation results over observational statistics
    # Prior expected utility by kind. Basis (live A/B on AutomationBench sales, 20-turn cap): a store rich in worked
    # examples / strategy rules gave +0.15 (CI clear of zero), a store of API-behaviour facts +0.08 (n.s.).
    utility_prior: dict[str, float] = dataclasses.field(default_factory=lambda: {
        "procedure": 0.7, "pitfall": 0.7, "constraint": 0.6, "source_hint": 0.6, "skill": 0.6, "map_route": 0.5,
        "prediction": 0.5, "trajectory": 0.5, "fact": 0.4})
    utility_strength: float = 2.0  # pseudo-observations behind the kind prior
    utility_z: float = 0.5         # the score uses posterior mean - utility_z * sd
    utility_min_n: int = 3         # followed outcomes needed before an item can be flagged
    utility_reference: float = 0.35  # reference outcome when an item has < utility_min_n ignored outcomes
    success_score: float = 1.0     # episode score counted as full success (outcomes are fractional below it)
    # ---- outcome linkage
    follow_window: int = 6         # N: actions after presentation within which a first match must occur
    plan_follow_share: float = 0.5  # share of a plan's steps the executor must execute in order
    # ---- what is served
    serve: bool = True             # False: select and log, inject nothing, offer no tool (retrieval disabled)
    lookup_tool: bool = True       # offer recall(query) when the stores hold something for the scope
    kinds: tuple[str, ...] | None = None  # None: DEFAULT_KINDS
    plan_detail: str = "slots"     # "slots" (arguments with slots and value flow) | "abstract" (operations only)
    plan_reminders: bool = True    # one-line "next step" after the executor executed a step of a shown plan
    policy_sources: bool = True    # "where the governing instructions usually live" items (swm2.control.sources)
    predictions: bool = False      # prediction items from the predictive world model (preset R3)
    map_planning: bool = False     # multi-step routes from the structural map instead of single operations (R5)
    skill_hints: bool = False      # items that point at an admitted skill tool (R5)
    decoy: bool = False            # diagnostic: replace the selection by out-of-scope items of the same length
    # ---- train / test hygiene
    # An experience one of whose source episodes ran the SAME TASK REF as the running task is always reported
    # (``same_task_source`` in the decision records, ``same_task_sources`` in the episode record). True: such
    # experiences are not served (reason ``status:same_task_source``); False: served; None (default): not served
    # on a frozen probe (a non-learning step, ``Controller(learn=False)``), served on a learning step.
    exclude_same_task_sources: bool | None = None
    # A satisfied gating predicate used to set relevance to 1.0, so entries whose only gate was "a mailbox / Drive
    # list succeeded" outranked everything and filled the task budget (74% of the injected items of the D2 live
    # run). Default False: a satisfied gate is necessary, not sufficient -- gated knowledge still needs lexical
    # relevance; pitfalls, predictions and task-local overlay facts keep the trigger behaviour.
    gate_is_relevance: bool = False
    # Task-start preamble: the head of <root>/control/principles.md (generic principles, e.g. written by
    # experiments/swm3/distill.py), whole lines up to this many tokens; 0: none. Counted in ``tokens_injected``
    # but separate from the item budgets.
    preamble_tokens: int = 0
    leak_guard: bool = True        # scan every rendered stored item against its source episodes (leakguard.py)
    max_log_candidates: int = 40   # candidates written per decision record (the rest are counted by reason)

    def __post_init__(self) -> None:
        if self.kinds is not None:
            self.kinds = tuple(self.kinds)
            bad = [k for k in self.kinds if k not in KINDS]
            if bad:
                raise ValueError(f"unknown candidate kinds {bad}; known: {', '.join(KINDS)}")
        if self.plan_detail not in ("slots", "abstract"):
            raise ValueError("plan_detail must be 'slots' or 'abstract'")

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "ControlConfig":
        d = dict(d or {})
        known = {f.name for f in dataclasses.fields(cls)}
        bad = sorted(set(d) - known)
        if bad:
            raise ValueError(f"unknown control options {bad}")
        return cls(**d)

    def active_kinds(self) -> tuple[str, ...]:
        return self.kinds if self.kinds is not None else DEFAULT_KINDS

    def weights(self) -> dict[str, float]:
        return {k: getattr(self, k) for k in ("w_relevance", "w_evidence", "w_utility", "w_tokens", "w_overhead",
                                              "w_risk")}


__all__ = ["ControlConfig", "KINDS", "DEFAULT_KINDS"]
