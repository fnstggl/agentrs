"""Staged selection at a decision point (formula and defaults: ``swm2.control.config``).

    1 generation     tf-idf relevance of every pool candidate to the query (the task instruction; the recall tool's
                     query) and structural match on services named in the instruction or seen so far
    2 filters        kind enabled, never-shown status (retired / contradicted / expired / superseded / quarantined),
                     already shown or withdrawn in this task, in conflict with (or a repetition of) something
                     ALREADY SHOWN in this task at an earlier decision point, confidence >= min_confidence
    3 applicability  every predicate against the observable state: any FALSE rejects; a gating predicate that is
                     UNKNOWN rejects (UNKNOWN is not TRUE); soft UNKNOWNs become risk
    4 score          interpretable sum (``score``); relevance < min_relevance or score < min_score rejects
    5 subset         conflicts (same claim key, different value; open contradiction records): only the
                     better-supported side stays; then best-first under max_items, max_per_kind and the token
                     budgets, dropping an item whose operations are covered by a selected one

Every candidate leaves with a reason; ``Decision.record`` is what the utilization log stores."""
from __future__ import annotations

import dataclasses
from typing import Any, Iterable

from swm2.knowledge.retrieval import tokenize
from swm2.knowledge.schema import approx_tokens

from .candidates import FALSE, STATUS_PRIOR, TRUE, UNKNOWN, Candidate, LexIndex, evaluate
from .config import ControlConfig
from .overlay import TaskState


CALL_GATES = ("failing", "violated", "last_error")  # gates about the call just made: their item is relevant NOW
RENDER_TOP = 24  # candidates rendered (and so eligible) per decision, best first by the token-free score


@dataclasses.dataclass
class Scored:
    cand: Candidate
    relevance: float = 0.0
    lexical: float = 0.0
    structural: float = 0.0
    triggered: bool = False
    applicability: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    because: list[str] = dataclasses.field(default_factory=list)   # overlay ids that decided a predicate
    components: dict[str, float] = dataclasses.field(default_factory=dict)
    utility_stats: dict[str, Any] = dataclasses.field(default_factory=dict)
    score: float | None = None
    reason: str = ""      # "" while still in the running; "selected" or the rejection reason at the end
    stage: str = "generation"
    text: str = ""
    tokens: int = 0
    position: int | None = None

    def record(self) -> dict[str, Any]:
        return {**self.cand.record(), "relevance": round(self.relevance, 4), "lexical": round(self.lexical, 4),
                "structural": round(self.structural, 4), "triggered": self.triggered,
                "applicability": self.applicability, "components": self.components,
                "utility_stats": self.utility_stats, "score": None if self.score is None else round(self.score, 4),
                "selected": self.reason == "selected", "reason": self.reason, "stage": self.stage,
                "level": ("presented" if self.reason == "selected" else
                          "retrieved" if self.score is not None else "filtered"),
                "tokens": self.tokens, "position": self.position}


@dataclasses.dataclass
class Decision:
    index: int
    trigger: str            # task_start | turn | recall
    query: str
    action_index: int
    turn: int
    scored: list[Scored]
    selected: list[Scored]
    tokens: int
    overlay_used: list[str]
    state: dict[str, Any]
    note: dict[str, Any] = dataclasses.field(default_factory=dict)  # withheld (serve off) / replaced by decoys

    def record(self, max_candidates: int = 40) -> dict[str, Any]:
        ranked = sorted(self.scored, key=lambda s: (s.reason != "selected", -(s.score if s.score is not None else -1),
                                                    -s.relevance, s.cand.id))
        reasons: dict[str, int] = {}
        for s in self.scored:
            r = s.reason.split(":")[0]
            reasons[r] = reasons.get(r, 0) + 1
        return {"type": "decision", "decision": self.index, "trigger": self.trigger, "turn": self.turn,
                "action_index": self.action_index, "query": self.query[:300], "state": self.state,
                "n_candidates": len(self.scored), "reasons": dict(sorted(reasons.items())),
                "candidates": [s.record() for s in ranked[:max_candidates]],
                "candidates_not_listed": max(0, len(ranked) - max_candidates),
                "selected": [{"id": s.cand.id, "kind": s.cand.kind, "position": s.position, "tokens": s.tokens,
                              "score": round(s.score or 0.0, 4), "why": why(s)} for s in self.selected],
                "tokens_injected": self.tokens, "overlay_used": self.overlay_used, **self.note}


def why(s: Scored) -> str:
    c = s.components
    lead = "its trigger fired" if s.triggered else f"relevance {s.relevance:.2f}"
    return (f"{lead}; evidence {c.get('evidence', 0):.2f} ({s.cand.status}, support {s.cand.support}); utility "
            f"{c.get('utility', 0):.2f}; score {s.score:.2f}")


def services_in(text: str, services: Iterable[str]) -> set[str]:
    toks = set(tokenize(text)) | {w.lower() for w in text.replace("/", " ").replace(",", " ").split()}
    return {s for s in services if s and (s.lower() in toks or any(t == s.lower() for t in toks))}


def score(s: Scored, cfg: ControlConfig, utility: Any, tokens: int) -> float:
    c = s.cand
    evidence = 0.5 * STATUS_PRIOR.get(c.status, 0.3) + 0.5 * max(0.0, min(1.0, c.confidence))
    flagged = False
    prior = float(cfg.utility_prior.get(c.kind, 0.5))
    if cfg.use_utility and utility is not None:
        uid = str(c.meta.get("utility_id") or c.id)   # a single experience's "check first" item shares its record
        util, basis = utility.utility(uid, prior=prior, strength=cfg.utility_strength, z=cfg.utility_z,
                                      causal=cfg.use_causal_estimates)
        st = utility.stats(uid)
        flagged = utility.flagged(uid)
        s.utility_stats = {**st.summary(prior, cfg.utility_strength), "basis": basis, "quarantine_review": flagged}
    else:
        util = prior
        s.utility_stats = {"basis": "fixed kind prior (use_utility off)", "prior": prior}
    soft = [a for a in s.applicability if not a["gate"]]
    unknown = sum(1 for a in soft if a["result"] == UNKNOWN) / len(soft) if soft else 0.0
    against = c.against / (c.support + c.against + 1.0)
    risk = min(1.0, 0.5 * unknown + against) + (1.0 if flagged else 0.0)
    comp = {"relevance": round(s.relevance, 4), "evidence": round(evidence, 4), "utility": round(util, 4),
            "token_cost": round(min(1.0, tokens / max(1, cfg.budget_tokens)), 4), "overhead": 1.0,
            "risk": round(risk, 4)}
    s.components = comp
    return (cfg.w_relevance * comp["relevance"] + cfg.w_evidence * comp["evidence"] + cfg.w_utility * comp["utility"]
            - cfg.w_tokens * comp["token_cost"] - cfg.w_overhead * comp["overhead"] - cfg.w_risk * comp["risk"])


def _better(a: Scored, b: Scored) -> bool:
    """Is ``a`` the better-supported side of a conflict with ``b``?"""
    ka = (a.cand.support - a.cand.against, a.cand.confidence, STATUS_PRIOR.get(a.cand.status, 0))
    kb = (b.cand.support - b.cand.against, b.cand.confidence, STATUS_PRIOR.get(b.cand.status, 0))
    return ka > kb or (ka == kb and a.cand.id < b.cand.id)


def _jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a and b else 0.0


def decide(cands: list[Candidate], lex: LexIndex | None, state: TaskState, cfg: ControlConfig, *,
           utility: Any = None, query: str = "", index: int = 0, trigger: str = "task_start", turn: int = -1,
           exclude: dict[str, str] | None = None, budget_tokens: int | None = None, imminent: Iterable[str] = (),
           known_services: Iterable[str] = (), extra: list[Candidate] | None = None,
           gate_free: bool = False, eligible: Any = None,
           shown: Iterable[Candidate] = ()) -> Decision:
    """``exclude``: id -> reason for items not eligible now (already shown, withdrawn). ``extra``: candidates outside
    the lexical index (overlay facts, predictions); they need a fired trigger or a relevance hint.
    ``gate_free``: gating predicates that are UNKNOWN do not hide an item (FALSE still does) -- NOT used by the
    controller: the recall tool goes through the same gates as every other decision point (UNKNOWN never unlocks
    an item). ``eligible(scored) -> bool``: a later decision point admits only items whose situation changed
    (reason ``no_state_change`` otherwise). ``shown``: every candidate presented earlier in this task -- an item
    with the claim key of one of them (``conflict_with_shown`` / ``redundant_with_shown``) or with an open
    contradiction record against one of them is rejected, so the two sides of a conflict are never both shown,
    also not at different decision points."""
    exclude = exclude or {}
    shown = list(shown)
    shown_claims = {c.claim[0]: c for c in reversed(shown) if c.claim}
    shown_ids = {c.id: c for c in shown}
    budget = cfg.budget_tokens if budget_tokens is None else max(0, min(cfg.budget_tokens, budget_tokens))
    kinds = set(cfg.active_kinds())
    q = query or state.instruction
    lexs = lex.scores(q) if lex is not None else {}
    named = services_in(state.instruction + " " + q, known_services) | state.services_seen
    scored: list[Scored] = []
    live: list[Scored] = []
    for c in list(cands) + list(extra or []):
        s = Scored(c)
        scored.append(s)
        if c.kind not in kinds:
            s.reason, s.stage = f"kind_disabled:{c.kind}", "filter"
            continue
        if c.never:
            s.reason, s.stage = f"status:{c.never}", "filter"
            continue
        if c.id in exclude:
            s.reason, s.stage = exclude[c.id], "filter"
            continue
        prior = shown_claims.get(c.claim[0]) if c.claim else None
        if prior is not None:
            same = prior.claim[1] == c.claim[1]
            s.reason, s.stage = f"{'redundant' if same else 'conflict'}_with_shown:{prior.id}", "filter"
            continue
        against = next((o for o in c.conflicts if o in shown_ids), None) or \
            next((o.id for o in shown if c.id in o.conflicts), None)
        if against is not None:
            s.reason, s.stage = f"conflict_with_shown:{against}", "filter"
            continue
        if c.confidence < cfg.min_confidence:
            s.reason, s.stage = "low_confidence", "filter"
            continue
        # ---- applicability
        verdict = ""
        call_gate = False
        for p in c.applies:
            res, because = evaluate(p, state, imminent)
            s.applicability.append({"pred": p.label(), "result": res, "gate": p.gate})
            if because and res != UNKNOWN:
                s.because += because
            if res == FALSE and not verdict:
                verdict = f"not_applicable:{p.label()}"
            elif res == UNKNOWN and p.gate and not gate_free and not verdict:
                verdict = f"applicability_unknown:{p.label()}"
            elif res == TRUE and p.gate:
                s.triggered = True
                call_gate = call_gate or p.name in CALL_GATES
        if verdict:
            s.reason, s.stage = verdict, "applicability"
            continue
        if eligible is not None and not eligible(s):
            s.reason, s.stage = "no_state_change", "applicability"
            continue
        # ---- relevance
        s.lexical = c.relevance_hint if c.relevance_hint is not None else lexs.get(c.id, 0.0)
        s.structural = (len(set(c.services) & named) / len(set(c.services))) if c.services else 0.0
        # a satisfied gate is NECESSARY, not sufficient: only a pitfall and a task-local overlay fact (both are about
        # the call just made) are relevant because their trigger fired -- as is any item gated on the call just made (``CALL_GATES``: a
        # promoted "this operation needs field F" fact); knowledge behind a generic gate still needs lexical
        # relevance to the task (``gate_is_relevance=True`` restores the old behaviour)
        trig = s.triggered and (cfg.gate_is_relevance or call_gate or c.kind in ("pitfall", "prediction")
                                or c.source == "overlay")
        s.relevance = 1.0 if trig else min(1.0, 0.75 * s.lexical + 0.25 * s.structural)
        if s.lexical <= 0.0 and not trig:
            s.reason, s.stage = "irrelevant", "generation"
            continue
        # the service-match term alone never carries an item over the floor: the lexical part must clear it too
        if s.relevance < cfg.min_relevance or (not trig and s.lexical < cfg.min_relevance):
            s.reason, s.stage = "below_relevance_floor", "generation"
            continue
        live.append(s)
    # ---- score. First an upper bound without the token cost (no rendering): what cannot clear the floor even for
    # free is rejected, and only the best few are rendered -- the default rendering decides the token cost.
    for s in live:
        s.score = score(s, cfg, utility, 0)
        s.stage = "score"
        if s.score < cfg.min_score:
            s.reason = "below_score_floor"
    live = sorted((s for s in live if not s.reason), key=lambda s: (-(s.score or 0.0), s.cand.id))
    for s in live[RENDER_TOP:]:
        s.reason = "outranked"
    live = live[:RENDER_TOP]
    for s in live:
        s.text = s.cand.text(cfg.item_max_tokens)
        if not s.text:  # the leak guard refused the rendering (``Candidate.text``)
            s.reason, s.stage = f"status:{s.cand.never or 'not_renderable'}", "filter"
            continue
        s.tokens = approx_tokens(s.text)
        s.score = score(s, cfg, utility, s.tokens)
        if s.score < cfg.min_score:
            s.reason = "below_score_floor"
    live = [s for s in live if not s.reason]
    # ---- conflicts: only the better-supported side stays
    by_claim: dict[str, list[Scored]] = {}
    for s in live:
        if s.cand.claim:
            by_claim.setdefault(s.cand.claim[0], []).append(s)
    for group in by_claim.values():
        best = group[0]
        for s in group[1:]:
            if _better(s, best):
                best = s
        for s in group:
            if s is not best:
                same = s.cand.claim[1] == best.cand.claim[1]
                s.reason, s.stage = f"{'redundant_with' if same else 'conflict_with'}:{best.cand.id}", "subset"
    ids = {s.cand.id: s for s in live if not s.reason}
    for s in list(ids.values()):
        for other in s.cand.conflicts:
            o = ids.get(other)
            if o is not None and not o.reason and not s.reason:
                loser, winner = (o, s) if _better(s, o) else (s, o)
                loser.reason, loser.stage = f"conflict_with:{winner.cand.id}", "subset"
    live = [s for s in live if not s.reason]
    # ---- smallest useful subset under the budgets
    live.sort(key=lambda s: (-(s.score or 0.0), s.cand.id))
    selected: list[Scored] = []
    left = budget
    for s in live:
        s.stage = "subset"
        if len(selected) >= cfg.max_items:
            s.reason = "over_item_cap"
            continue
        if sum(1 for x in selected if x.cand.kind == s.cand.kind) >= cfg.max_per_kind:
            s.reason = "over_kind_cap"
            continue
        dup = next((x for x in selected if x.cand.ops and s.cand.ops and x.cand.kind == s.cand.kind
                    and _jaccard(x.cand.ops, s.cand.ops) >= cfg.redundancy), None)
        if dup is not None:
            s.reason = f"redundant_with:{dup.cand.id}"
            continue
        if s.tokens > left:
            if left >= 40:
                s.text = s.cand.text(left)
                s.tokens = approx_tokens(s.text)
            if s.tokens > left or not s.text:
                s.reason = "over_budget"
                continue
        s.reason, s.position = "selected", len(selected)
        selected.append(s)
        left -= s.tokens
    return Decision(index, trigger, q, state.action_index, turn, scored, selected, budget - left,
                    sorted(set(u for s in scored for u in s.because)), state.summary())


__all__ = ["Decision", "Scored", "decide", "score", "services_in", "why"]
