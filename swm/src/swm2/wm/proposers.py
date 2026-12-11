"""Hypothesis proposers. The interface is one method::

    propose_hypotheses(evidence: Evidence, current_model: WorldModel) -> list[Hypothesis]

Proposers only *propose*. The world model scores every proposal against all recorded transitions and admits it only
if it is consistent with them and right on the triggering transition (``WorldModel.add_hypotheses``). So an LLM
proposer cannot inject an unsupported claim, and a weak proposer costs only rejected proposals.

* :class:`EnumerativeProposer` -- LLM-free, counterexample-guided. For a surprising transition ``x`` with observed
  value ``v`` it builds literals that are true on ``x`` and false on some *contrasts* (recorded transitions of the
  same action with a different outcome): categorical equalities, thresholds placed at the simplest number between
  ``x`` and the nearest contrast (documented constants first), presence tests, relations between numeric features,
  and identifier equalities. It emits the action-level default, the signature-level default, the best single
  literals, and greedy (FOIL-style) conjunctions that exclude all contrasts. On a ``drift_suspected`` event it
  proposes the dated split ``old rule while t <= c`` / ``new value when t > c``.
* :class:`ScriptedProposer` -- deterministic fake for tests: returns given hypotheses when a trigger matches.
* :class:`LLMProposer` -- builds an evidence-bound prompt and parses rules or programs from a completion function
  that the caller injects (``complete(prompt) -> str``). No network code lives here; tests use a fake completion.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Iterable, Protocol

from .hypothesis import Hypothesis, Lit, ProgramError, same, simplest_in
from .records import MISSING


class Proposer(Protocol):
    name: str

    def propose_hypotheses(self, evidence: Any, current_model: Any) -> list[Hypothesis]: ...


class EnumerativeProposer:
    name = "enum"

    def __init__(self, max_literals: int = 3, n_singles: int = 6, beam: int = 3, relational: bool = True,
                 temporal: bool = True, max_numeric: int = 20) -> None:
        self.max_literals = max_literals
        self.n_singles = n_singles
        self.beam = beam
        self.relational = relational
        self.temporal = temporal
        self.max_numeric = max_numeric

    # ------------------------------------------------------------------ main
    def propose_hypotheses(self, ev: Any, model: Any) -> list[Hypothesis]:
        target, x, v = ev.target, ev.view, ev.observed
        if v is None:
            return []
        out: list[Hypothesis] = []
        if ev.event is not None and ev.event.kind == "drift_suspected":
            out += self._drift_split(ev, model)
        action_lit = Lit("eq", "action", x["action"])
        cat_args = [Lit("eq", p, x[p]) for p in sorted(x) if p.startswith("args.") and not p.endswith("#len")
                    and not isinstance(x[p], (list, dict)) and model.features.kind(p, x[p]) == "cat"]
        bases = [[action_lit]] + ([[action_lit] + cat_args] if cat_args else [])
        idxs = model.store.indices(x["action"], target)
        views = model.store.queries
        outc = model.store.transitions
        for base in bases:
            out.append(self._mk(target, base, v, "default for this action signature"))
            scope = [i for i in idxs if all(l.holds(views[i].view) for l in base)]
            contrasts = [i for i in scope if not same(outc[i].outcome[target], v)]
            supports = [i for i in scope if same(outc[i].outcome[target], v)]
            if not contrasts:
                continue
            used = {l.path for l in base}
            pool = self._literals(x, [views[i].view for i in contrasts], model, used)
            scored = []
            for lit in pool:
                cc = sum(1 for i in contrasts if lit.holds(views[i].view))
                excl = len(contrasts) - cc
                if excl <= 0:
                    continue
                keep = sum(1 for i in supports if lit.holds(views[i].view))
                scored.append(((-excl, -keep, lit.dl(), lit.key()), lit, cc))
            scored.sort(key=lambda s: s[0])
            for _, lit, _ in scored[: self.n_singles]:
                out.append(self._mk(target, base + [lit], v, "single condition separating this case"))
            for _, lit0, cc0 in scored[: self.beam]:
                conj = [lit0]
                left = [i for i in contrasts if lit0.holds(views[i].view)]
                while left and len(conj) < self.max_literals:
                    best = None
                    for _, lit, _ in scored:
                        if lit in conj or lit.path in {c.path for c in conj}:
                            continue
                        rem = [i for i in left if lit.holds(views[i].view)]
                        if len(rem) == len(left):
                            continue
                        keep = sum(1 for i in supports if all(c.holds(views[i].view) for c in conj)
                                   and lit.holds(views[i].view))
                        key = (len(rem), -keep, lit.dl(), lit.key())
                        if best is None or key < best[0]:
                            best = (key, lit, rem)
                    if best is None:
                        break
                    conj.append(best[1])
                    left = best[2]
                if len(conj) > 1:
                    out.append(self._mk(target, base + conj, v, "conjunction excluding the contrasting cases"))
        out.append(Hypothesis(target=target, lits=(), pred={"const": v}, proposer="enum",
                              rationale="default across all actions (transfer to unseen actions)"))
        out += self._copy_hyps(target, x, v, action_lit)
        uniq: dict[str, Hypothesis] = {}
        for h in out:
            uniq.setdefault(h.id, h)
        return list(uniq.values())

    @staticmethod
    def _mk(target: str, lits: list[Lit], v: Any, why: str) -> Hypothesis:
        return Hypothesis(target=target, lits=tuple(lits), pred={"const": v}, proposer="enum", rationale=why)

    # ------------------------------------------------------------------ literal pool
    def _literals(self, x: dict[str, Any], contrasts: list[dict[str, Any]], model: Any,
                  used: set[str]) -> list[Lit]:
        lits: list[Lit] = []
        consts = sorted(model.constants)
        numeric: list[str] = []
        for p in sorted(x):
            if p in used or p == "action":
                continue
            val = x[p]
            if isinstance(val, (list, dict)):
                continue
            kind = model.features.kind(p, val)
            if p == "t" and not self.temporal:
                continue
            if kind == "cat":
                lits.append(Lit("eq", p, val))
                others = {json.dumps(c.get(p), default=str) for c in contrasts if p in c}
                if len(others) == 1:  # a single contrasting value: "not that value" generalises better
                    ov = next(c[p] for c in contrasts if p in c)
                    if not same(ov, val):
                        lits.append(Lit("ne", p, ov))
            elif kind == "num" and isinstance(val, (int, float)) and not isinstance(val, bool):
                numeric.append(p)
                above = [c[p] for c in contrasts if _num(c.get(p)) and c[p] > val]
                below = [c[p] for c in contrasts if _num(c.get(p)) and c[p] < val]
                if above:
                    for cth in _gap_thresholds(val, min(above), consts):
                        lits.append(Lit("le", p, cth))
                if below:
                    for cth in _gap_thresholds(max(below), val, consts):
                        lits.append(Lit("gt", p, cth))
        present_in_contrasts = {p for c in contrasts for p in c}
        for p in sorted(present_in_contrasts - set(x)):
            if p.startswith("args.") or p in used:
                continue
            lits.append(Lit("hasnt", p))
        for p in sorted(set(x) - used):
            if p == "action" or p.startswith("args."):
                continue
            if any(p not in c for c in contrasts):
                lits.append(Lit("has", p))
        if self.relational:
            freq = [p for p in model.features.frequent_numeric(self.max_numeric) if p in numeric and p != "t"]
            for a_i, a in enumerate(freq):
                for b in freq[a_i + 1:]:
                    if a.endswith("#day") != b.endswith("#day"):
                        continue
                    va, vb = x[a], x[b]
                    lits.append(Lit("lep" if va <= vb else "gtp", a, b))
            ids = [p for p in sorted(x) if model.features.kind(p, x[p]) == "id" and not isinstance(x[p], (list, dict))]
            arg_ids = [p for p in ids if p.startswith("args.")]
            for a in arg_ids:
                for b in ids:
                    if b.startswith("args.") or b.startswith("arg."):
                        continue
                    lits.append(Lit("eqp" if same(x[a], x[b]) else "nep", a, b))
        return lits

    def _copy_hyps(self, target: str, x: dict[str, Any], v: Any, action_lit: Lit) -> list[Hypothesis]:
        if isinstance(v, bool) or not isinstance(v, (str, int, float)):
            return []
        if isinstance(v, str) and not re.search(r"\d", v):
            return []
        if isinstance(v, (int, float)) and float(v).is_integer() and abs(v) <= 2:
            return []  # small counts/flags coincide with outcomes by chance; copying them is not a mechanism
        out = []
        for p in sorted(x):
            if p in ("t", "action") or isinstance(x[p], bool):
                continue
            if same(x[p], v):
                out.append(Hypothesis(target=target, lits=(action_lit,), pred={"copy": p}, proposer="enum",
                                      rationale=f"outcome equals {p}"))
        return out[:3]

    def _drift_split(self, ev: Any, model: Any) -> list[Hypothesis]:
        out = []
        for hid in ev.event.hypothesis_ids:
            h = model.hyps.get(hid)
            st = model.stats.get(hid)
            if h is None or h.kind != "rule" or st is None or st.last_right_t is None or st.first_wrong_t is None:
                continue
            c = simplest_in(st.last_right_t, st.first_wrong_t)
            if c is None:
                continue
            base = [l for l in h.lits if not l.temporal]
            out.append(Hypothesis(target=h.target, lits=tuple(base + [Lit("gt", "t", c)]), pred={"const": ev.observed},
                                  proposer="enum", parents=(hid,), rationale=f"drift: changed after t={c}"))
            out.append(Hypothesis(target=h.target, lits=tuple(base + [Lit("le", "t", c)]), pred=dict(h.pred),
                                  proposer="enum", parents=(hid,), rationale=f"dated: held until t={c}"))
        return out


def _gap_thresholds(lo: float, hi: float, consts: list[float]) -> list[float]:
    """Competing cut points for a boundary known only to lie in [lo, hi): the simplest number in the gap, the
    simplest in each half, and the tight cut at ``lo`` (the boundary sits right at the last case on this side).
    Keeping rival thresholds alive is what lets experiment selection bisect the gap."""
    out: list[float] = []
    mid = (lo + hi) / 2
    for a, b in ((lo, hi), (lo, mid), (mid, hi)):
        c = simplest_in(a, b, consts)
        if c is not None and lo <= c < hi and c not in out:
            out.append(c)
    if lo not in out:
        out.append(lo)
    return out


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class ScriptedProposer:
    """Deterministic fake (tests): ``script(evidence, model) -> list[Hypothesis]`` or a fixed list."""

    def __init__(self, script: Callable[[Any, Any], list[Hypothesis]] | list[Hypothesis], name: str = "scripted"):
        self.script = script
        self.name = name
        self.calls = 0

    def propose_hypotheses(self, evidence: Any, current_model: Any) -> list[Hypothesis]:
        self.calls += 1
        if callable(self.script):
            return list(self.script(evidence, current_model))
        return list(self.script)


LLM_PROMPT = """You propose FALSIFIABLE hypotheses about how a software environment behaves.
Target to explain: `{target}` (an outcome field of action `{action}`).

SURPRISING OBSERVATION (transition {tid}, t={t}):
  features before the action: {features}
  observed {target} = {observed}{predicted}

CONTRASTING RECORDED CASES (same action, different {target}):
{contrasts}

SUPPORTING RECORDED CASES (same action, same {target}):
{supports}

CURRENT LIVE HYPOTHESES for {target} (id | evidence | rule):
{live}

Rules:
- Use ONLY the features shown. Do not use prior knowledge about similar software unless the cases support it.
- Each hypothesis must predict {target} for every case it applies to; it will be checked mechanically against ALL
  recorded cases and discarded if inconsistent.
- Prefer general mechanisms (thresholds, categories, relations between fields, time of change) over case lists.
Return JSON: {{"hypotheses": [
  {{"when": [["eq","action","{action}"], ["gt","case.amount",500]], "then": <value>, "why": "..."}},
  {{"program": "def applies(state, action, args):\\n    return ...\\ndef predict(state, action, args):\\n    return ...",
    "why": "..."}}
]}}
Literal ops: eq, ne, le, gt (feature vs constant), eqp, nep, lep, gtp (feature vs feature), has, hasnt.
At most {k} hypotheses."""


class LLMProposer:
    """LLM-backed proposer. ``complete(prompt) -> str`` is injected (e.g. a closure over ``swm.llm.LLMClient``
    with a ``p2dev_`` run id and a run cap). Parsing failures and invalid programs are dropped and counted."""

    name = "llm"

    def __init__(self, complete: Callable[[str], str], k: int = 4, n_contrasts: int = 6, n_supports: int = 4,
                 max_features: int = 60) -> None:
        self.complete = complete
        self.k = k
        self.n_contrasts = n_contrasts
        self.n_supports = n_supports
        self.max_features = max_features
        self.calls = 0
        self.parse_failures = 0
        self.invalid = 0
        self.last_prompt = ""

    def build_prompt(self, ev: Any, model: Any) -> str:
        def feats(view: dict[str, Any]) -> str:
            items = [(k, v) for k, v in sorted(view.items()) if not isinstance(v, (list, dict))]
            return json.dumps(dict(items[: self.max_features]), default=str)

        st = model.store
        con = ev.contrasts()[-self.n_contrasts:]
        sup = [i for i in ev.supports() if i != ev.index][-self.n_supports:]
        fmt = lambda i: f"  [{st.transitions[i].id}] {ev.target}={json.dumps(st.transitions[i].outcome[ev.target], default=str)} | {feats(st.queries[i].view)}"  # noqa: E731
        live = [h for h in model.live(ev.target, ev.transition.action) if model.stats[h.id].n > 0]
        live.sort(key=lambda h: (-model.stats[h.id].c, h.id))
        pred = ""
        if ev.event is not None and ev.event.predicted is not None:
            pred = f" (the model predicted {json.dumps(ev.event.predicted, default=str)})"
        return LLM_PROMPT.format(
            target=ev.target, action=ev.transition.action, tid=ev.transition.id, t=ev.transition.t,
            features=feats(ev.view), observed=json.dumps(ev.observed, default=str), predicted=pred,
            contrasts="\n".join(fmt(i) for i in con) or "  (none)",
            supports="\n".join(fmt(i) for i in sup) or "  (none)",
            live=model.render(live[:10]) or "  (none)", k=self.k)

    def propose_hypotheses(self, ev: Any, model: Any) -> list[Hypothesis]:
        prompt = self.build_prompt(ev, model)
        self.last_prompt = prompt
        self.calls += 1
        raw = self.complete(prompt)
        return self.parse(raw, ev.target)

    def parse(self, raw: str, target: str) -> list[Hypothesis]:
        m = re.search(r"\{.*\}", raw or "", re.S)
        try:
            data = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            data = None
        if not isinstance(data, dict):
            self.parse_failures += 1
            return []
        out = []
        for item in (data.get("hypotheses") or [])[: self.k]:
            try:
                if "program" in item:
                    out.append(Hypothesis(target=target, kind="program", code=str(item["program"]), proposer="llm",
                                          rationale=str(item.get("why", ""))[:300],
                                          scope_actions=tuple(item.get("actions", ()))))
                else:
                    lits = tuple(Lit.from_list(x) for x in item.get("when", []))
                    then = item.get("then", MISSING)
                    if then is MISSING:
                        raise ValueError("missing then")
                    out.append(Hypothesis(target=target, lits=lits, pred={"const": then}, proposer="llm",
                                          rationale=str(item.get("why", ""))[:300]))
            except (ProgramError, ValueError, TypeError, KeyError):
                self.invalid += 1
        return out


def make_proposers(names: Iterable[str] = ("enum",)) -> list[Any]:
    reg = {"enum": EnumerativeProposer}
    return [reg[n]() for n in names]
