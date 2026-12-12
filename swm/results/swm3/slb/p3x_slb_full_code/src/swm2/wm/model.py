"""The predictive world model: observe -> score -> surprise -> propose -> revise; predict with abstention;
experiment selection; retrieval; persistence.

Scoring is mechanical and total: every hypothesis is evaluated on every recorded transition in its scope, and its
evidence is two bitsets (``A`` = applied, ``C`` = applied and correct). Nothing an LLM says about a hypothesis is
taken on trust; a proposal is admitted only if it is consistent with the recorded transitions.

Prediction for one target at a query ``q`` (see ``P2_predictive_wm.md`` §3.4):

1. ``H_q`` = live hypotheses that apply to ``q`` and have evidence (``n >= min_support``).
2. **Exceptions override defaults.** ``h1`` is overridden at ``q`` if some ``h2`` in ``H_q`` predicts a different
   value, ``h2``'s evidence is a subset of ``h1``'s (``A2 ⊆ A1``: ``h2`` is a specialisation of ``h1`` on the data),
   ``h2`` is (nearly) consistent (``acc >= override_acc``) and right more often than ``h1`` *on h2's own cases*.
   One counterexample is enough to carve out an exception (one-shot revision) as long as the exception is not
   contradicted; open-future time conditions (``t > c``) need ``temporal_min_support`` cases.
3. The best survivor per predicted value (by ``log_weight``: a log Bayes factor against the frequency baseline
   minus ``lam * DL``) joins a sleeping-experts mixture together with the always-awake frequency baseline
   (log-weight 0; a hierarchical Pitman-Yor estimate, ``baseline.py``: (target, action) backing off to the
   target over all actions, with an explicit ``"<new>"`` mass for never-seen values). Each hypothesis is a noisy
   expert: "my value with probability acc; otherwise the value is distributed as the baseline says, given that
   it is not mine". ``acc`` is a Laplace accuracy in which evidence older than ``recent_window`` steps counts
   ``old_weight`` (drift adaptation); cross-action hypotheses use their local record on the queried action,
   shrunk towards their global one. The Bayes factor is computed for exactly this expert (see ``log_weight``).
4. ``confidence = P(best value)``; below ``abstain_below`` the model abstains (the tentative value is still
   returned for counterfactual use, flagged ``abstained``). With no data at all the distribution is
   ``{"<new>": 1}`` (no value, abstained).
"""
from __future__ import annotations

import dataclasses
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

from .baseline import NEW, HPYBaseline
from .features import is_read_action
from .hypothesis import Hypothesis, same
from .programs import ProgramSandbox, query_dict
from .records import (MISSING, Prediction, Query, SurpriseEvent, TargetPrediction, Transition, bits, unkey,
                      vkey)
from .store import FeatureStats, TransitionStore, iter_bits_desc, open_text

LIVE = ("candidate", "live", "supported")


class ReadClassifier:
    """Which action keys are reads (no state change). The environment adapter supplies it (``WorldModel(...,
    is_read=adapter.is_read)``); the default is the action-name prefix rule ``features.is_read_action``, which suits
    SLB-style tool names but calls every AppWorld ``app.api`` key a write. Shared, not copied, when a model is
    deep-copied (an adapter's bound method must not drag a copy of the adapter along)."""

    def __init__(self, fn: Callable[[str], bool] | None = None) -> None:
        if isinstance(fn, ReadClassifier):
            fn = fn.fn
        self.fn = fn or is_read_action

    def __call__(self, action: str) -> bool:
        return bool(self.fn(action))

    def __deepcopy__(self, memo: dict) -> "ReadClassifier":
        return self

PROPOSAL_LOG_KEEP = 200  # proposal logs kept in a saved model (counts are kept in full)


def _exists(path: Path) -> bool:
    return path.exists() or Path(str(path) + ".gz").exists()


@dataclasses.dataclass
class WMConfig:
    min_support: int = 1
    abstain_below: float = 0.5
    lam: float = 1.0
    temporal_min_support: int = 3
    override_acc: float = 0.9
    recent_window: int = 300
    old_weight: float = 0.5
    refute_min_wrong: int = 2
    refute_acc: float = 0.5
    supported_n: int = 3
    supported_acc: float = 0.8
    accept_acc: float = 0.75
    max_new_per_event: int = 12
    max_per_bucket: int = 400
    max_compare: int = 160
    drift_min_support: int = 4
    drift_streak: int = 2
    propose_on_uncertain: bool = True
    propose_on_contradiction: bool = True  # a correct prediction that still refuted a credible rule: refine it
    max_reexplain: int = 2  # per observation: support cases of newly refuted rules handed back to the proposers
    unseen_mass: float = 0.02  # unused since the hierarchical baseline (kept so saved configs still load)
    base_discount: float = 0.5  # Pitman-Yor discount of the frequency baseline (baseline.py); fixed, not fitted
    base_theta: float = 0.5  # Pitman-Yor concentration of the frequency baseline
    doc_actions: tuple[str, ...] = ("read_docs",)


@dataclasses.dataclass
class Stats:
    A: int = 0
    C: int = 0
    n: int = 0
    c: int = 0
    streak_wrong: int = 0
    first_wrong_t: float | None = None
    last_right_t: float | None = None
    c_before_streak: int = 0
    errors: int = 0  # program evaluation errors (exception, time or memory limit) on cases in scope
    # Baseline side of the Bayes factor (``WorldModel.log_weight``), accumulated case by case in arrival order:
    # log B_i(v) on a right case; log B_i(y) - log R_i(y) on a wrong one (B_i: baseline when case i arrived,
    # v: the hypothesis' value, y: what happened, R_i: the hypothesis' error model at that time)
    lb: float = 0.0
    wv: dict = dataclasses.field(default_factory=dict)  # error model: value key -> times it occurred when wrong

    @property
    def w(self) -> int:
        return self.n - self.c

    @property
    def acc(self) -> float:
        return (self.c + 1) / (self.n + 2)

    def add(self, i: int, correct: bool, t: float | None, base_lp: float = 0.0, wrong_vk: str | None = None) -> None:
        self.A |= 1 << i
        self.n += 1
        self.lb += base_lp
        if not correct and wrong_vk is not None:
            self.wv[wrong_vk] = self.wv.get(wrong_vk, 0) + 1
        if correct:
            self.C |= 1 << i
            self.c += 1
            self.streak_wrong = 0
            self.first_wrong_t = None
            self.last_right_t = t
        else:
            if self.streak_wrong == 0:
                self.first_wrong_t = t
                self.c_before_streak = self.c
            self.streak_wrong += 1

    def to_dict(self, store: TransitionStore) -> dict[str, Any]:
        return {"n": self.n, "correct": self.c, "wrong": self.w, "acc": round(self.acc, 4),
                "coverage_ids": store.ids(self.A, 3), "support_ids": store.ids(self.C, 5),
                "counterexample_ids": store.ids(self.A & ~self.C, 5)}


@dataclasses.dataclass
class ObservationReport:
    transition_id: str
    index: int
    prediction: Prediction
    events: list[SurpriseEvent]
    new_hypotheses: list[str]
    status_changes: list[tuple[str, str, str]]  # (hid, old, new)


@dataclasses.dataclass
class ExperimentScore:
    query: Query
    target: str
    eig_bits: float
    outcome_dist: dict[str, float]
    refutes: dict[str, list[str]]  # outcome value -> hypotheses it would contradict
    n_applicable: int
    cost: float = 0.0

    @property
    def score(self) -> float:
        return self.eig_bits - self.cost

    def to_dict(self) -> dict[str, Any]:
        return {"query": self.query.to_dict(), "target": self.target, "eig_bits": round(self.eig_bits, 4),
                "outcome_dist": self.outcome_dist, "refutes": self.refutes, "n_applicable": self.n_applicable,
                "cost": self.cost}


@dataclasses.dataclass
class Evidence:
    """What a proposer gets: the triggering transition and event, plus read access to the model and store."""

    target: str
    index: int
    transition: Transition
    event: SurpriseEvent | None
    model: "WorldModel"

    @property
    def view(self) -> dict[str, Any]:
        return self.model.store.queries[self.index].view

    @property
    def observed(self) -> Any:
        return self.transition.outcome.get(self.target)

    def contrasts(self, action: str | None = None) -> list[int]:
        a = self.transition.action if action is None else action
        return [i for i in self.model.store.indices(a, self.target)
                if not same(self.model.store.transitions[i].outcome[self.target], self.observed)]

    def supports(self, action: str | None = None) -> list[int]:
        a = self.transition.action if action is None else action
        return [i for i in self.model.store.indices(a, self.target)
                if same(self.model.store.transitions[i].outcome[self.target], self.observed)]


class Calibration:
    """Running log-loss, Brier and reliability bins per (target, action), from pre-observation predictions."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}

    def update(self, target: str, action: str, tp: TargetPrediction | None, observed: Any) -> None:
        r = self.rows.setdefault((target, action), {"n": 0, "covered": 0, "correct_covered": 0, "logloss": 0.0,
                                                    "brier": 0.0, "bins": [[0, 0, 0.0] for _ in range(10)]})
        r["n"] += 1
        p_obs = tp.p(observed) if tp is not None else 1e-3
        r["logloss"] += -math.log(max(p_obs, 1e-6))
        p_top = tp.confidence if tp is not None and tp.has_value else 0.0
        hit = bool(tp is not None and tp.has_value and same(tp.value, observed))
        r["brier"] += (p_top - (1.0 if hit else 0.0)) ** 2
        b = r["bins"][min(9, int(p_top * 10))]
        b[0] += 1
        b[1] += int(hit)
        b[2] += p_top
        if tp is not None and tp.has_value and not tp.abstained:
            r["covered"] += 1
            r["correct_covered"] += int(hit)

    def state(self) -> list[list[Any]]:
        """The raw running sums (what ``load`` restores; the summary alone could not be continued)."""
        return [[target, action, r] for (target, action), r in sorted(self.rows.items())]

    @classmethod
    def from_state(cls, rows: Iterable[Iterable[Any]]) -> "Calibration":
        c = cls()
        for target, action, r in rows:
            c.rows[(str(target), str(action))] = {
                "n": int(r["n"]), "covered": int(r["covered"]), "correct_covered": int(r["correct_covered"]),
                "logloss": float(r["logloss"]), "brier": float(r["brier"]),
                "bins": [[int(b[0]), int(b[1]), float(b[2])] for b in r["bins"]]}
        return c

    def summary(self) -> dict[str, Any]:
        out = {}
        for (target, action), r in sorted(self.rows.items()):
            n = r["n"]
            ece = sum(abs(b[1] - b[2]) for b in r["bins"]) / max(1, n)
            out[f"{target}|{action}"] = {
                "n": n, "coverage": r["covered"] / n if n else 0.0,
                "acc_covered": r["correct_covered"] / r["covered"] if r["covered"] else None,
                "logloss": r["logloss"] / n if n else None, "brier": r["brier"] / n if n else None, "ece": ece}
        return out


class WorldModel:
    def __init__(self, proposers: Iterable[Any] | None = None, config: WMConfig | None = None, *,
                 programs: ProgramSandbox | None = None, is_read: Callable[[str], bool] | None = None) -> None:
        """``programs``: the sandbox that evaluates program hypotheses (one is created on first use; programs never
        run in this process). ``is_read``: the environment's read-vs-write classifier for action keys (default:
        the name-prefix rule)."""
        from .proposers import EnumerativeProposer  # local import: proposers import model types

        self.cfg = config or WMConfig()
        self.store = TransitionStore()
        self.hyps: dict[str, Hypothesis] = {}
        self.stats: dict[str, Stats] = {}
        self.index: dict[tuple[str, str], list[str]] = defaultdict(list)  # (target, action|"*") -> hids
        self.events: list[SurpriseEvent] = []
        self.listeners: list[Callable[[SurpriseEvent], None]] = []
        self.features = FeatureStats()
        self.calib = Calibration()
        self.proposers = list(proposers) if proposers is not None else [EnumerativeProposer()]
        self.constants: set[float] = set()
        self.proposal_log: list[dict[str, Any]] = []
        self.proposal_counts = {"calls": 0, "proposed": 0, "accepted": 0}  # over the model's life (survive save/load)
        self.baseline = HPYBaseline(self.cfg.base_discount, self.cfg.base_theta)
        self._event_n = 0
        self.programs = programs
        self._prog_cache: dict[str, dict[int, tuple]] = {}  # program id -> stored index -> sandbox result
        self.program_counts = {"evaluated_on_records": 0, "rejected_for_errors": 0, "retired_for_errors": 0}
        self.is_read = ReadClassifier(is_read)

    # ============================================================== hypotheses
    def _bucket(self, h: Hypothesis) -> list[tuple[str, str]]:
        if h.kind == "program" and len(h.scope_actions) > 1:
            return [(h.target, a) for a in h.scope_actions]
        return [(h.target, h.action or "*")]

    def _candidates(self, target: str, action: str) -> list[str]:
        return self.index.get((target, action), []) + self.index.get((target, "*"), [])

    def _eval(self, h: Hypothesis, i: int) -> tuple[bool, bool, Any]:
        """-> (applies, correct, predicted value) of hypothesis h on stored transition i."""
        q = self.store.queries[i]
        if h.kind == "program":
            r = self._prog_result(h, i)
            if r is None or r[0] != "v":
                return False, False, MISSING
            pv = r[1]
            return True, same(pv, self.store.transitions[i].outcome.get(h.target)), pv
        if not h.applies(q):
            return False, False, MISSING
        pv = h.predict(q)
        if pv is MISSING:
            return False, False, MISSING
        return True, same(pv, self.store.transitions[i].outcome.get(h.target)), pv

    # ============================================================== program hypotheses (sandboxed)
    def _sandbox(self) -> ProgramSandbox:
        if self.programs is None:
            self.programs = ProgramSandbox()
        return self.programs

    def close(self) -> None:
        """Stop the program sandbox's worker process, if one was started (it is also stopped when the model is
        garbage-collected)."""
        if self.programs is not None:
            self.programs.close()

    @staticmethod
    def _prog_in_scope(h: Hypothesis, action: str) -> bool:
        return not h.scope_actions or action in h.scope_actions

    def _prog_result(self, h: Hypothesis, i: int) -> tuple | None:
        """Sandbox result of program h on stored transition i (cached; None when out of its action scope)."""
        if not self._prog_in_scope(h, self.store.transitions[i].action):
            return None
        r = self._prog_cache.get(h.id, {}).get(i)
        if r is None:
            self._prefetch([(h, [i])], fresh=False)
            r = self._prog_cache.get(h.id, {}).get(i, ("e", "not evaluated"))
        return r

    def _prog_error(self, h: Hypothesis, i: int) -> str | None:
        r = self._prog_cache.get(h.id, {}).get(i) if h.kind == "program" else None
        return str(r[1]) if r is not None and r[0] == "e" else None

    def _prefetch(self, jobs: Iterable[tuple[Hypothesis, Iterable[int]]], fresh: bool) -> None:
        """Evaluate program hypotheses on stored transitions in one sandbox pass and cache the results.
        ``jobs``: (program, stored indices it is to be scored on). Queries go to the worker one at a time in the
        order the outcomes arrived (lock-step), each with only the programs that need it, so one process serves a
        whole proposal batch and a program is never shown a transition before an earlier one. ``fresh``: a worker
        of its own (admission, reload) rather than the persistent one (live scoring)."""
        per: dict[tuple[int, int], list[str]] = {}
        progs: dict[str, str] = {}
        at = self.baseline.at
        for h, idxs in jobs:
            cache = self._prog_cache.setdefault(h.id, {})
            for i in idxs:
                if i in cache or not self._prog_in_scope(h, self.store.transitions[i].action):
                    continue
                ids = per.setdefault((at.get((i, h.target), 1 << 62), i), [])
                if h.id not in ids:
                    ids.append(h.id)
                    progs[h.id] = h.code
        if not per:
            return
        keys = sorted(per)
        res = self._sandbox().evaluate(progs, ((per[k], query_dict(self.store.queries[k[1]])) for k in keys),
                                       fresh=fresh)
        for k, r in zip(keys, res):
            for hid, x in r.items():
                self._prog_cache[hid][k[1]] = x
                self.program_counts["evaluated_on_records"] += 1

    def evaluate_programs(self, q: Query, hyps: Iterable[Hypothesis]) -> dict[str, tuple]:
        """Evaluate program hypotheses on one (possibly hypothetical) query in the persistent sandbox worker:
        ``{id: ("v", value) | ("s",) | ("e", reason)}`` (``("s",)``: silent, or out of the program's action scope)."""
        hs = [h for h in hyps if h.kind == "program"]
        out = {h.id: ("s",) for h in hs if not self._prog_in_scope(h, q.action)}
        run = [h for h in hs if h.id not in out]
        if run:
            out.update(self._sandbox().evaluate({h.id: h.code for h in run}, [([h.id for h in run],
                                                                               query_dict(q))])[0])
        return out

    def evaluate_program(self, h: Hypothesis, q: Query) -> tuple:
        return self.evaluate_programs(q, [h])[h.id]

    def _case_lp(self, st: Stats, i: int, target: str, action: str, pv: Any, correct: bool,
                 vk: str | None = None) -> tuple[float, str | None]:
        """Baseline side of a hypothesis' Bayes factor on case i (see ``log_weight``): ``log B_i(v)`` if it was
        right; ``log B_i(y) - log R_i(y)`` if it was wrong, where ``B_i`` is the baseline when case i's outcome
        arrived, ``v`` the hypothesis' value, ``y`` the observed one and ``R_i`` the hypothesis' error model before
        this case. Returns (term, observed value key when wrong)."""
        vk = vkey(pv) if vk is None else vk
        s = self.baseline.at.get((i, target))
        if correct:
            return math.log(max(self.baseline.p(target, action, vk, s), 1e-300)), None
        y = self.baseline.vk_at.get((i, target))
        if y is None:
            y = vkey(self.store.transitions[i].outcome.get(target))
        by = self.baseline.p(target, action, y, s)
        bv = self.baseline.p(target, action, vk, s) if self.baseline.seen(target, vk, s) else 0.0
        r = self._err_p(st, y, by / max(1.0 - bv, 1e-12))
        return math.log(max(by, 1e-300)) - math.log(max(r, 1e-300)), y

    def _err_p(self, st: Stats, y: str, bc: float) -> float:
        """Error model of a hypothesis: P(outcome = y | the hypothesis is wrong), a Pitman-Yor estimate over the
        values seen on its own wrong cases, backing off to ``bc`` = the baseline given "not the hypothesis' value"
        (with no wrong case yet this is exactly ``bc``)."""
        w = st.n - st.c
        if not w:
            return bc
        d, th = self.cfg.base_discount, self.cfg.base_theta
        k = len(st.wv)
        own = st.wv.get(y, 0)
        return ((own - d if own else 0.0) + (th + d * k) * bc) / (w + th)

    def _arrival_sorted(self, idxs: Iterable[int], target: str) -> list[int]:
        at = self.baseline.at
        return sorted(idxs, key=lambda i: (at.get((i, target), 1 << 62), i))

    def _scope_order(self, h: Hypothesis, upto: int | None = None) -> list[int]:
        """Recorded cases in h's scope, in the order their outcomes arrived (with ``upto``: only those that
        arrived before arrival number ``upto``)."""
        a = h.action
        idxs = self.store.indices(a, h.target) if a is not None else self.store.indices(None, h.target)
        if h.kind == "program" and h.scope_actions and a is None:
            idxs = [i for act in h.scope_actions for i in self.store.indices(act, h.target)]
        order = self._arrival_sorted(idxs, h.target)
        if upto is not None:
            at = self.baseline.at
            order = [i for i in order if at.get((i, h.target), 1 << 62) < upto]
        return order

    def _score_full(self, h: Hypothesis, upto: int | None = None) -> Stats:
        """Score h on every recorded case in its scope, in the order the outcomes arrived (so a hypothesis scored
        after the fact, or re-scored on load, ends with exactly the statistics it would have had live). With
        ``upto``, only outcomes that arrived before arrival number ``upto`` count (a retired hypothesis). A program
        is evaluated in a fresh sandbox worker; cases on which it errs are counted in ``Stats.errors``."""
        st = Stats()
        order = self._scope_order(h, upto)
        if h.kind == "program":
            self._prefetch([(h, order)], fresh=True)
        for i in order:
            ap, ok, pv = self._eval(h, i)
            if ap:
                tr = self.store.transitions[i]
                st.add(i, ok, tr.t, *self._case_lp(st, i, h.target, tr.action, pv, ok, h.const_vk))
            elif h.kind == "program" and self._prog_error(h, i) is not None:
                st.errors += 1
        return st

    def test_hypothesis(self, h: Hypothesis) -> dict[str, Any]:
        """Score a hypothesis against ALL recorded transitions without adding it."""
        st = self._score_full(h)
        n_scope = len(self.store.indices(h.action, h.target)) if h.action else len(self.store.indices(None, h.target))
        return {"id": h.id, "text": h.text(), "coverage": st.n / n_scope if n_scope else 0.0,
                "n_scope": n_scope, **st.to_dict(self.store)}

    def add_hypotheses(self, hyps: Iterable[Hypothesis], *, proposer: str = "external", trigger: int | None = None,
                       max_new: int | None = None, parents: tuple[str, ...] = ()) -> list[str]:
        """Mechanical admission: score each proposal on every recorded transition in its scope; keep it only if it
        is consistent (``acc_raw >= accept_acc``) and, when proposed for a trigger transition, right on it."""
        log = {"proposer": proposer, "trigger": self.store.transitions[trigger].id if trigger is not None else None,
               "proposed": 0, "duplicate": 0, "rejected": [], "accepted": []}
        scored: list[tuple[tuple, Hypothesis, Stats]] = []
        seen: set[str] = set()
        hyps = list(hyps)
        progs = {h.id: h for h in hyps if h.kind == "program" and h.id not in self.hyps}
        if progs:  # one fresh sandbox worker scores the whole batch, lock-step in arrival order
            self._prefetch([(h, self._scope_order(h)) for h in progs.values()], fresh=True)
        for h in hyps:
            log["proposed"] += 1
            if h.id in self.hyps or h.id in seen:
                log["duplicate"] += 1
                continue
            seen.add(h.id)
            st = self._score_full(h)
            if st.errors:  # crashed, timed out, ran out of memory, or the sandbox is unavailable: invalid
                first = next((str(x[1]) for x in self._prog_cache.get(h.id, {}).values() if x[0] == "e"), "")
                log["rejected"].append((h.id, f"program evaluation errors on {st.errors} recorded case(s): "
                                              f"{first}"[:300]))
                self.program_counts["rejected_for_errors"] += 1
                continue
            if trigger is not None and not (st.C >> trigger) & 1:
                log["rejected"].append((h.id, "wrong or silent on the triggering transition"))
                continue
            if st.n > 0 and st.c / st.n < self.cfg.accept_acc:
                log["rejected"].append((h.id, f"inconsistent with records ({st.c}/{st.n})"))
                continue
            scored.append(((-(st.c / st.n if st.n else 0.0), -st.n, h.dl(), h.id), h, st))
        scored.sort(key=lambda x: x[0])
        cap = self.cfg.max_new_per_event if max_new is None else max_new
        out = []
        for _, h, st in scored[:cap]:
            h.created_n = len(self.store)
            h.created_t = self.store.transitions[-1].t if len(self.store) else None
            if parents and not h.parents:
                h.parents = parents
            h.proposer = h.proposer or proposer
            self.hyps[h.id] = h
            self.stats[h.id] = st
            for b in self._bucket(h):
                self.index[b].append(h.id)
            self._update_status(h.id)
            out.append(h.id)
            log["accepted"].append(h.id)
        for _, h, _ in scored[cap:]:
            log["rejected"].append((h.id, "over per-event cap"))
        for hid in progs:
            if hid not in self.hyps:
                self._prog_cache.pop(hid, None)
        self.proposal_log.append(log)
        self.proposal_counts["calls"] += 1
        self.proposal_counts["proposed"] += log["proposed"]
        self.proposal_counts["accepted"] += len(log["accepted"])
        for b in {b for hid in out for b in self._bucket(self.hyps[hid])}:
            self._enforce_cap(b)
        return out

    def _update_status(self, hid: str) -> tuple[str, str] | None:
        h, st = self.hyps[hid], self.stats[hid]
        if h.status == "retired":
            return None
        old = h.status
        if st.n == 0:
            new = "candidate"
        elif st.w >= self.cfg.refute_min_wrong and st.acc < self.cfg.refute_acc:
            new = "refuted"
        elif st.n >= self.cfg.supported_n and st.acc >= self.cfg.supported_acc:
            new = "supported"
        else:
            new = "live"
        h.status = new
        return (old, new) if old != new else None

    def retire(self, hid: str, reason: str) -> None:
        h = self.hyps[hid]
        h.status = "retired"
        h.retired_reason = reason
        h.retired_at = self.baseline.seq  # it has been scored on every outcome that arrived so far, no more
        for b in self._bucket(h):
            if hid in self.index[b]:
                self.index[b].remove(hid)
        self._prog_cache.pop(hid, None)

    def _enforce_cap(self, bucket: tuple[str, str]) -> None:
        ids = self.index.get(bucket, [])
        excess = len(ids) - self.cfg.max_per_bucket
        if excess <= 0:
            return
        ranked = sorted(ids, key=lambda h: (self.hyps[h].status != "refuted", self.stats[h].acc * math.log1p(
            self.stats[h].n), -self.hyps[h].dl(), h))
        for hid in ranked[:excess]:
            self.retire(hid, "pool cap: lowest evidence-weighted accuracy")

    # ============================================================== prediction
    def _acc_eff(self, st: Stats, recent: int, scope: int | None = None) -> float:
        """Laplace accuracy with evidence older than ``recent_window`` down-weighted. With ``scope`` (a bitset,
        e.g. the queried action's transitions) a cross-action hypothesis is judged by its local record, shrunk
        towards its global accuracy (empirical-Bayes prior of weight 2)."""
        g = self.cfg.old_weight

        def eff(A: int, C: int) -> tuple[float, float]:
            cr, nr = (C & recent).bit_count(), (A & recent).bit_count()
            return (C.bit_count() - cr) * g + cr, (A.bit_count() - nr) * g + nr

        c, n = eff(st.A, st.C)
        acc = (c + 1) / (n + 2)
        if scope is None:
            return acc
        cl, nl = eff(st.A & scope, st.C & scope)  # local record, shrunk towards the global one (prior weight 2)
        return (cl + 2 * acc) / (nl + 2)

    def log_weight(self, hid: str) -> float:
        """Log Bayes factor of "this hypothesis on its own cases, the frequency baseline elsewhere" against the
        baseline alone, minus the description-length prior, computed for exactly the expert the mixture uses:
        "my value v with probability a (``a ~ Beta(1, 1)``); otherwise y with probability R(y)", where the error
        model R is a Pitman-Yor estimate over the values seen on this hypothesis' own wrong cases, backing off to
        the baseline given "not v" (``_err_p``). Case by case, in arrival order, the expert's probability of the
        outcome over the baseline's is ``a / B_i(v)`` when right and ``(1 - a) R_i(y) / B_i(y)`` when wrong.
        Integrating ``a`` out:

            log BF = log Beta(c + 1, w + 1) - sum_right log B_i(v) - sum_wrong [log B_i(y) - log R_i(y)] - lam * DL

        (``Stats.lb`` holds the two sums). A hypothesis earns weight only by predicting its cases better than the
        baseline did: a rule restating a confident majority gains nothing, a one-case exception the baseline found
        surprising gains a lot, and a hypothesis whose failures are themselves predictable (always the same other
        value) is not punished for them as if they were arbitrary. The earlier form charged a wrong case a uniform
        ``1/(K-1)`` while the predictive spread the error mass uniformly with a fixed ``unseen_mass``; the two
        disagreed, and the predictive was over-confident where new outcome classes appear (P2 wave 3)."""
        st, h = self.stats[hid], self.hyps[hid]
        ml = math.lgamma(st.c + 1) + math.lgamma(st.w + 1) - math.lgamma(st.n + 2)
        return ml - st.lb - self.cfg.lam * h.dl()

    def _weight(self, hid: str, recent: int) -> float:  # noqa: ARG002 -- kept for API symmetry
        return math.exp(min(60.0, self.log_weight(hid)))

    def _base_logp(self, target: str, action: str, value: Any) -> float:
        """Current frequency baseline log-probability of ``value`` for (target, action)."""
        return math.log(max(self.baseline.p(target, action, vkey(value)), 1e-300))

    def _err_dist(self, st: Stats, bdist: dict[str, float], k: str) -> dict[str, float]:
        """The error model of an expert with value ``k`` as a distribution over the other values (``_err_p``)."""
        norm = max(1.0 - bdist.get(k, 0.0), 1e-12)
        keys = [v for v in bdist if v != k] + [v for v in st.wv if v != k and v not in bdist]
        r = {v: self._err_p(st, v, bdist.get(v, bdist.get(NEW, 0.0) if v not in bdist else 0.0) / norm)
             for v in keys}
        z = sum(r.values())
        return {v: p / z for v, p in r.items()} if z > 0 else {NEW: 1.0}

    def _spread(self, dist: dict[str, float], bdist: dict[str, float], k: str, mass: float, st: Stats) -> None:
        """Add ``mass`` (an expert's "I am wrong" probability) to ``dist`` as its error model distributes it."""
        if mass <= 0:
            return
        for v, p in self._err_dist(st, bdist, k).items():
            dist[v] += mass * p

    def _min_override(self, h: Hypothesis) -> int:
        return self.cfg.temporal_min_support if h.open_future else 1

    def predict(self, q: Query, targets: Iterable[str] | None = None) -> Prediction:
        if targets is None:
            targets = sorted(self.store.targets_by_action.get(q.action, {}).keys())
        return Prediction(action=q.action, args=q.args, t=q.t,
                          targets={t: self._predict_target(q, t) for t in targets})

    def _applicable(self, q: Query, target: str, include_untested: bool = False) -> list[tuple[str, Any]]:
        cands = []
        for hid in self._candidates(target, q.action):
            h = self.hyps[hid]
            if h.status not in LIVE:
                continue
            if not include_untested and self.stats[hid].n < self.cfg.min_support:
                continue
            cands.append(h)
        progs = [h for h in cands if h.kind == "program"]
        pres = self.evaluate_programs(q, progs) if progs else {}  # one sandbox round trip for all of them
        out = []
        for h in cands:
            if h.kind == "program":
                r = pres.get(h.id, ("s",))
                if r[0] == "v":
                    out.append((h.id, r[1]))
                continue
            if not h.applies(q):
                continue
            pv = h.predict(q)
            if pv is MISSING:
                continue
            out.append((h.id, pv))
        return out

    def _survivors(self, app: list[tuple[str, Any]], recent: int) -> tuple[list[tuple[str, Any]], dict[str, str]]:
        if len(app) > self.cfg.max_compare:
            app = sorted(app, key=lambda x: (-self._weight(x[0], recent), x[0]))[: self.cfg.max_compare]
        keys = [vkey(pv) for _, pv in app]
        overridden: dict[str, str] = {}
        for a, (h1, _) in enumerate(app):
            s1 = self.stats[h1]
            for b, (h2, _) in enumerate(app):
                if a == b or keys[a] == keys[b]:
                    continue
                s2 = self.stats[h2]
                if s2.n < self._min_override(self.hyps[h2]):
                    continue
                if s2.c < self.cfg.override_acc * s2.n:  # the winner must itself be (nearly) consistent
                    continue
                shared = s1.A & s2.A  # head to head on the cases both applied to (all of h2's if it specialises h1)
                if shared and (s2.C & shared).bit_count() - (s1.C & shared).bit_count() >= 1:
                    overridden[h1] = h2
                    break
        return [x for x in app if x[0] not in overridden], overridden

    def _predict_target(self, q: Query, target: str) -> TargetPrediction:
        tp = TargetPrediction(target=target)
        app_all = self._applicable(q, target, include_untested=True)
        app = [x for x in app_all if self.stats[x[0]].n >= self.cfg.min_support]
        tp.n_applicable = len(app)
        bdist = self.baseline.dist(target, q.action)  # value key -> p, every value seen for target, plus "<new>"
        if not app and len(bdist) <= 1:
            tp.dist = {NEW: 1.0}  # nothing seen for this target: whatever happens is new
            tp.reason = "no applicable hypothesis" if not app_all else "only untested hypotheses apply"
            tp.alternatives = [{"id": h, "value": pv, "n": 0, "text": self.hyps[h].text()} for h, pv in app_all[:5]]
            return tp
        recent = self.store.recent_mask(self.cfg.recent_window)
        surv, overridden = self._survivors(app, recent) if app else ([], {})
        best: dict[str, tuple[float, str, Any]] = {}
        support: dict[str, list[tuple[float, str]]] = defaultdict(list)
        acc_of: dict[str, float] = {}
        for hid, pv in surv:
            k = vkey(pv)
            lw = self.log_weight(hid)
            support[k].append((lw, hid))
            local = self.store.action_bits.get(q.action) if self.hyps[hid].action is None else None
            acc_of[hid] = self._acc_eff(self.stats[hid], recent, local)
            cur = best.get(k)  # representative of a value: the most reliable hypothesis, then the best supported
            if cur is None or (acc_of[hid], lw, hid) > (acc_of[cur[1]], cur[0], cur[1]):
                best[k] = (lw, hid, pv)
        # sleeping-experts mixture: the best surviving hypothesis per value, plus the always-awake frequency
        # baseline with log-weight 0 (the reference every log_weight is measured against)
        m = max([0.0] + [lw for lw, _, _ in best.values()])
        wts = {k: math.exp(lw - m) for k, (lw, _, _) in best.items()}
        wb = math.exp(-m)
        z = sum(wts.values()) + wb
        dist: dict[str, float] = defaultdict(float)
        for k, (_lw, hid, _pv) in best.items():
            pi = wts[k] / z
            acc = acc_of[hid]
            dist[k] += pi * acc
            self._spread(dist, bdist, k, pi * (1 - acc), self.stats[hid])
        for k, pb in bdist.items():
            dist[k] += (wb / z) * pb
        cands = [k for k in dist if k != NEW and dist[k] > 0]
        if not cands:
            tp.dist = {NEW: 1.0}
            tp.reason = "no value seen for this target"
            return tp
        top_k = max(cands, key=lambda k: (dist[k], k in best, k))
        tp.has_value = True
        tp.dist = {k: r for k, r in ((k, round(v, 6)) for k, v in sorted(dist.items(), key=lambda kv: (-kv[1], kv[0])))
                   if r > 0 or k == NEW}
        tp.confidence = dist[top_k]
        tp.abstained = tp.confidence < self.cfg.abstain_below
        if top_k in best:
            _lw, hid, pv = best[top_k]
            tp.value = pv
            tp.hypothesis_ids = [h for _, h in sorted(support[top_k], key=lambda x: (-x[0], x[1]))[:5]]
            tp.evidence_ids = self.store.ids(self.stats[hid].C, 5)
            tp.source = "program" if self.hyps[hid].kind == "program" else "rules"
        else:
            tp.value = unkey(top_k)
            tp.source = "prior"
        if tp.abstained:
            tp.reason = "competing hypotheses disagree" if len(best) > 1 else "weak evidence"
        alts = []
        for k, (lw2, h2, pv2) in sorted(best.items(), key=lambda kv: -kv[1][0]):
            if k == top_k:
                continue
            s2 = self.stats[h2]
            alts.append({"id": h2, "value": pv2, "weight": round(wts[k] / z, 4), "n": s2.n, "correct": s2.c,
                         "text": self.hyps[h2].text()})
        for h1, h2 in list(overridden.items())[:3]:
            alts.append({"id": h1, "overridden_by": h2, "text": self.hyps[h1].text()})
        tp.alternatives = alts
        return tp

    # ============================================================== observation
    def subscribe(self, fn: Callable[[SurpriseEvent], None]) -> None:
        self.listeners.append(fn)

    def _emit(self, ev: SurpriseEvent) -> None:
        self.events.append(ev)
        for fn in self.listeners:
            fn(ev)

    def _new_event(self, kind: str, tr: Transition, target: str, **kw: Any) -> SurpriseEvent:
        self._event_n += 1
        return SurpriseEvent(id=f"S{self._event_n:05d}", kind=kind, transition_id=tr.id, target=target,
                             action=tr.action, t=tr.t, **kw)

    def _score_new(self, i: int, targets: Iterable[str]
                   ) -> tuple[list[tuple[str, str, str]], list[str], dict[str, list[str]]]:
        """Update evidence of every hypothesis in scope of transition i. Returns status changes, drift ids and,
        per target, the credible hypotheses (consistent so far: >= 2 cases, acc >= accept_acc) it contradicted."""
        tr = self.store.transitions[i]
        changes, drifting = [], []
        contradicted: dict[str, list[str]] = defaultdict(list)
        progs = [self.hyps[hid] for target in targets for hid in self._candidates(target, tr.action)
                 if self.hyps[hid].kind == "program"]
        if progs:  # every program in scope, one sandbox round trip
            self._prefetch([(h, [i]) for h in progs], fresh=False)
        erring: list[tuple[str, str]] = []
        for target in targets:
            for hid in self._candidates(target, tr.action):
                h = self.hyps[hid]
                ap, ok, pv = self._eval(h, i)
                if not ap:
                    err = self._prog_error(h, i)
                    if err is not None:
                        self.stats[hid].errors += 1
                        erring.append((hid, err))
                    continue
                st = self.stats[hid]
                if not ok and st.n >= 2 and st.c >= self.cfg.accept_acc * st.n:
                    contradicted[target].append(hid)
                st.add(i, ok, tr.t, *self._case_lp(st, i, target, tr.action, pv, ok, h.const_vk))
                ch = self._update_status(hid)
                if ch:
                    changes.append((hid, *ch))
                if (not ok and st.streak_wrong == self.cfg.drift_streak
                        and st.c_before_streak >= self.cfg.drift_min_support
                        and st.c_before_streak / max(1, st.n - st.streak_wrong) >= 0.85):
                    drifting.append(hid)
        for hid, err in erring:  # a program that crashes or exceeds its limits on a real case is invalid
            old = self.hyps[hid].status
            self.retire(hid, f"program evaluation error: {err}"[:300])
            self.program_counts["retired_for_errors"] += 1
            changes.append((hid, old, "retired"))
        return changes, drifting, contradicted

    def observe(self, tr: Transition, prediction: Prediction | None = None, propose: bool = True) -> ObservationReport:
        """Record a transition. The pre-observation prediction (made here if not given) is compared with the
        outcome; discrepancies become surprise events; proposers are run on them; evidence of every hypothesis in
        scope is updated. Hypotheses out of scope are untouched."""
        targets = [k for k, v in tr.outcome.items() if v is not None]
        pred = prediction if prediction is not None else self.predict(tr.query(), targets)
        if tr.action in self.cfg.doc_actions and tr.obs:
            self._harvest_constants(tr.obs)
        i = self.store.add(tr)
        for k in targets:
            self.baseline.add(i, k, tr.action, vkey(tr.outcome[k]))
        self.features.update(self.store.queries[i].view)
        return self._process(i, targets, pred, propose)

    def amend(self, transition_id: str, fields: dict[str, Any], prediction: Prediction | None = None,
              propose: bool = True) -> ObservationReport:
        """Late outcome fields for a recorded transition (episode reward, deferred effects)."""
        i = self.store.by_id[transition_id]
        tr = self.store.transitions[i]
        fresh = [k for k, v in fields.items() if v is not None and k not in tr.outcome]
        pred = prediction if prediction is not None else self.predict(tr.query(), fresh)
        self.store.set_outcome(i, {k: fields[k] for k in fresh})
        for k in fresh:
            self.baseline.add(i, k, tr.action, vkey(fields[k]))
        return self._process(i, fresh, pred, propose)

    def _process(self, i: int, targets: list[str], pred: Prediction, propose: bool) -> ObservationReport:
        tr = self.store.transitions[i]
        changes, drifting, contradicted = self._score_new(i, targets)
        events: list[SurpriseEvent] = []
        new_ids: list[str] = []
        for target in targets:
            obs = tr.outcome[target]
            tp = pred.targets.get(target)
            self.calib.update(target, tr.action, tp, obs)
            ev = None
            if tp is None or not tp.has_value:
                ev = self._new_event("novel", tr, target, observed=obs, details={"reason": tp.reason if tp else ""})
            elif not same(tp.value, obs):
                p = tp.p(obs)
                ev = self._new_event("mispredicted", tr, target, observed=obs, predicted=tp.value, p_observed=p,
                                     score=bits(p), hypothesis_ids=list(tp.hypothesis_ids),
                                     details={"confidence": tp.confidence, "abstained": tp.abstained})
            trigger = (ev is not None or (tp.abstained and self.cfg.propose_on_uncertain)
                       or (bool(contradicted.get(target)) and self.cfg.propose_on_contradiction))
            if propose and trigger:
                ids = self._run_proposers(i, target, ev)
                if ev is not None:
                    ev.new_hypothesis_ids = ids
                new_ids += ids
            if ev is not None:
                events.append(ev)
        # Counterexample-guided refinement of the *other side*: a refuted rule, or a credible rule this case
        # contradicted, leaves the cases it explained in need of a sharper explanation, so its latest support
        # case goes back to the proposers (bounded by max_reexplain per observation).
        done: set[tuple[int, str]] = set()

        def reexplain(hid: str, ev: SurpriseEvent | None) -> list[str]:
            h = self.hyps[hid]
            sup = [j for j in iter_bits_desc(self.stats[hid].C) if j != i][:1]
            if not (propose and sup) or len(done) >= self.cfg.max_reexplain or (sup[0], h.target) in done:
                return []
            done.add((sup[0], h.target))
            if ev is not None:
                ev.details["reexplained"] = self.store.transitions[sup[0]].id
            return self._run_proposers(sup[0], h.target, ev)

        for hid, old, new in changes:
            if new == "refuted":
                h = self.hyps[hid]
                ev = self._new_event("hypothesis_refuted", tr, h.target, hypothesis_ids=[hid],
                                     observed=tr.outcome.get(h.target), details={"was": old})
                ev.new_hypothesis_ids = reexplain(hid, ev)
                new_ids += ev.new_hypothesis_ids
                events.append(ev)
        if self.cfg.propose_on_contradiction:
            for target, hids in contradicted.items():
                for hid in sorted(hids, key=lambda h: (-self.stats[h].c, h))[:1]:
                    new_ids += reexplain(hid, None)
        for hid in drifting:
            h, st = self.hyps[hid], self.stats[hid]
            ev = self._new_event("drift_suspected", tr, h.target, hypothesis_ids=[hid], observed=tr.outcome[h.target],
                                 details={"first_wrong_t": st.first_wrong_t, "last_right_t": st.last_right_t,
                                          "support_before": st.c_before_streak})
            if propose:
                ev.new_hypothesis_ids = self._run_proposers(i, h.target, ev)
                new_ids += ev.new_hypothesis_ids
            events.append(ev)
        for ev in events:
            self._emit(ev)
        return ObservationReport(transition_id=tr.id, index=i, prediction=pred, events=events,
                                 new_hypotheses=new_ids, status_changes=changes)

    def _run_proposers(self, i: int, target: str, ev: SurpriseEvent | None) -> list[str]:
        evidence = Evidence(target=target, index=i, transition=self.store.transitions[i], event=ev, model=self)
        out: list[str] = []
        for p in self.proposers:
            hyps = p.propose_hypotheses(evidence, self)
            parents = tuple(ev.hypothesis_ids) if ev is not None else ()
            out += self.add_hypotheses(hyps, proposer=getattr(p, "name", type(p).__name__), trigger=i,
                                       parents=parents)
        return out

    def _harvest_constants(self, text: str) -> None:
        import re
        for m in re.finditer(r"(?<![\w.])\$?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\w])", text):
            try:
                self.constants.add(float((m.group(1) + (m.group(2) or "")).replace(",", "")))
            except ValueError:
                pass

    # ============================================================== experiments
    def experiment_scores(self, queries: Iterable[Query], target: str,
                          cost: Callable[[Query], float] | None = None) -> list[ExperimentScore]:
        """Rank candidate queries by expected information gain about which hypothesis is right (BALD):
        ``EIG(q) = H(sum_e pi_e P_e) - sum_e pi_e H(P_e)`` over the experts that apply at ``q`` -- every live
        hypothesis (posterior weight ``exp(log_weight)``; untested ones their prior ``exp(-lam DL)``; overridden
        ones x0.25) and the frequency baseline. A hypothesis is a noisy expert ("my value with probability acc"),
        so experts that are already known to be unreliable contribute little, and re-asking a settled question
        scores low. Minus ``cost(q)`` if given."""
        out = []
        recent = self.store.recent_mask(self.cfg.recent_window)
        for q in queries:
            app = self._applicable(q, target, include_untested=True)
            if not app:
                out.append(ExperimentScore(q, target, 0.0, {}, {}, 0, cost(q) if cost else 0.0))
                continue
            tested = [x for x in app if self.stats[x[0]].n >= self.cfg.min_support]
            _, overridden = self._survivors(tested, recent) if tested else ([], {})
            named = {k: pb for k, pb in self.baseline.dist(target, q.action).items() if k != NEW}
            values = sorted(set(named) | {vkey(pv) for _, pv in app})
            experts: list[tuple[float, dict[str, float]]] = []
            by_val: dict[str, list[str]] = defaultdict(list)
            lws = []
            for hid, pv in app:
                st = self.stats[hid]
                lw = self.log_weight(hid) if st.n else -self.cfg.lam * self.hyps[hid].dl()
                if hid in overridden:
                    lw += math.log(0.25)
                lws.append(lw)
            m = max(lws + [0.0])
            for (hid, pv), lw in zip(app, lws):
                k = vkey(pv)
                by_val[k].append(hid)
                local = self.store.action_bits.get(q.action) if self.hyps[hid].action is None else None
                acc = self._acc_eff(self.stats[hid], recent, local)
                others = [v for v in values if v != k]
                pe = {k: acc if others else 1.0}
                err = self._err_dist(self.stats[hid], named, k)
                zo = sum(err.get(o, 0.0) for o in others)
                for o in others:  # "if not mine, as my error model says"
                    pe[o] = (1 - acc) * (err.get(o, 0.0) / zo if zo > 0 else 1.0 / len(others))
                experts.append((math.exp(lw - m), pe))
            zb = sum(named.values())
            if zb > 0:
                experts.append((math.exp(-m), {v: named.get(v, 0.0) / zb for v in values}))
            z = sum(w for w, _ in experts) or 1.0
            mix: dict[str, float] = defaultdict(float)
            cond = 0.0
            for w, pe in experts:
                for v, p in pe.items():
                    mix[v] += w / z * p
                cond += w / z * -sum(p * math.log2(p) for p in pe.values() if p > 0)
            eig = max(0.0, -sum(p * math.log2(p) for p in mix.values() if p > 0) - cond)
            refutes = {k: sorted(h for k2, hs in by_val.items() if k2 != k for h in hs)[:20] for k in by_val}
            out.append(ExperimentScore(q, target, eig, {k: round(v, 4) for k, v in mix.items()}, refutes, len(app),
                                       cost(q) if cost else 0.0))
        out.sort(key=lambda e: (-e.score, json.dumps(e.query.to_dict(), sort_keys=True, default=str)))
        return out

    def candidate_actions(self, base: Query, target: str, actions: Iterable[str] | None = None) -> list[Query]:
        """Alternative actions for the same situation: every action signature (action + categorical args) seen
        with ``target``; id arguments are taken from ``base`` where the names match."""
        sigs: dict[str, Transition] = {}
        for i in iter_bits_desc(self.store.target_bits.get(target, 0)):
            tr = self.store.transitions[i]
            if actions is not None and tr.action not in actions:
                continue
            cat = {k: v for k, v in (tr.args or {}).items()
                   if self.features.kind(f"args.{k}", v) == "cat" and not isinstance(v, (list, dict))}
            key = json.dumps([tr.action, cat], sort_keys=True, default=str)
            if key not in sigs:
                sigs[key] = tr
        out = []
        for key, tr in sorted(sigs.items()):
            action, cat = json.loads(key)
            args = {k: v for k, v in base.args.items() if k in (tr.args or {})}
            args.update(cat)
            out.append(Query(pre=dict(base.pre), action=action, args=args, t=base.t))
        return out

    def propose_probes(self, base: Query, target: str, controllable: Iterable[str] | None = None,
                       k: int = 5) -> list[ExperimentScore]:
        """Counterfactual inputs that discriminate the competing hypotheses at ``base``: flip one literal of an
        applicable hypothesis on a controllable feature (just across a threshold, or to another seen value)."""
        ctrl = set(controllable) if controllable is not None else None
        variants: dict[str, Query] = {}
        app = self._applicable(base, target, include_untested=True)
        hyp_ids = [h for h, _ in app] + [a["id"] for a in self._predict_target(base, target).alternatives
                                          if "id" in a]
        for hid in dict.fromkeys(hyp_ids):
            for lit in self.hyps[hid].lits:
                if lit.is_scope or lit.op.endswith("p") or lit.op in ("has", "hasnt"):
                    continue
                path = lit.path
                if (ctrl is not None and path not in ctrl) or path == "t":
                    continue
                vals: list[Any] = []
                if lit.op in ("le", "gt"):
                    eps = max(1e-6, abs(lit.value) * 0.01) if isinstance(lit.value, (int, float)) else 1
                    vals = [lit.value + eps, lit.value]
                else:
                    vals = [v for v in self.features.values(path) if not same(v, lit.value)][:4] + [lit.value]
                for v in vals:
                    pre, args = dict(base.pre), dict(base.args)
                    if path.startswith("args."):
                        args[path[5:]] = v
                    else:
                        pre[path] = v
                    q = Query(pre=pre, action=base.action, args=args, t=base.t)
                    variants.setdefault(json.dumps(q.to_dict(), sort_keys=True, default=str), q)
        return self.experiment_scores(variants.values(), target)[:k]

    # ============================================================== views, retrieval, rendering
    def live(self, target: str | None = None, action: str | None = None) -> list[Hypothesis]:
        out = []
        for hid, h in self.hyps.items():
            if h.status not in LIVE:
                continue
            if target is not None and h.target != target:
                continue
            if action is not None and h.action not in (action, None):
                continue
            out.append(h)
        return out

    def retrieve(self, query: Query | None = None, *, target: str | None = None, action: str | None = None,
                 keys: Iterable[str] = (), k: int = 10) -> list[Hypothesis]:
        """Retrieval: with a query, the applicable live hypotheses ranked by weight; otherwise hypotheses whose
        retrieval keys overlap ``keys`` (and match target/action), ranked by overlap then evidence."""
        recent = self.store.recent_mask(self.cfg.recent_window)
        if query is not None:
            targets = [target] if target else sorted(self.store.targets_by_action.get(query.action, {}))
            hits = {hid for t in targets for hid, _ in self._applicable(query, t)}
            return sorted((self.hyps[h] for h in hits), key=lambda h: (-self._weight(h.id, recent), h.id))[:k]
        want = set(keys)
        cands = self.live(target, action)
        scored = [(len(want & h.keys()) if want else 0, self._weight(h.id, recent), h) for h in cands]
        scored = [s for s in scored if s[0] > 0 or not want]
        scored.sort(key=lambda s: (-s[0], -s[1], s[2].id))
        return [s[2] for s in scored[:k]]

    def render(self, hyps: Iterable[Hypothesis], max_lines: int = 20) -> str:
        lines = []
        for h in list(hyps)[:max_lines]:
            st = self.stats[h.id]
            lo, hi = h.valid_interval()
            when = "" if lo is None and hi is None else f" valid t∈({lo if lo is not None else '-∞'}, " \
                                                         f"{hi if hi is not None else '+∞'}]"
            ex = ",".join(self.store.ids(st.C, 2))
            lines.append(f"{h.id} [{h.status}; {st.c}/{st.n} correct{when}; e.g. {ex}] {h.text()}")
        return "\n".join(lines)

    def schema(self, action: str) -> dict[str, Any]:
        """Action schema view assembled from evidence and live hypotheses (arguments, data dependencies,
        error preconditions, return shapes, effects, feedback rules)."""
        idxs = self.store.indices(action)
        args: dict[str, Counter] = defaultdict(Counter)
        deps: dict[str, Counter] = defaultdict(Counter)
        for i in idxs:
            tr = self.store.transitions[i]
            for k, v in (tr.args or {}).items():
                args[k][self.features.kind(f"args.{k}", v)] += 1
                if isinstance(v, (str, int, float)) and not isinstance(v, bool):
                    for p, pv in tr.pre.items():
                        if not p.startswith("arg.") and same(pv, v):
                            deps[k][p] += 1
        def hyps_for(pred: Callable[[str], bool]) -> list[str]:
            hs = [h for h in self.live(action=action) if pred(h.target) and self.stats[h.id].n > 0]
            hs.sort(key=lambda h: (-self.stats[h.id].c, h.dl(), h.id))
            return [f"{h.text()}  [{self.stats[h.id].c}/{self.stats[h.id].n}]" for h in hs[:8]]
        return {
            "action": action, "n_observed": len(idxs),
            "args": {k: dict(v) for k, v in args.items()},
            "dependencies": {k: v.most_common(3) for k, v in deps.items()},
            "status": {unkey(k): c for k, c in self.store.values.get(("status", action), {}).items()},
            "errors": hyps_for(lambda t: t == "status"),
            "returns": hyps_for(lambda t: t == "shape"),
            "effects": hyps_for(lambda t: t.startswith("effect:")),
            "feedback": hyps_for(lambda t: t == "reward"),
        }

    def summary(self) -> dict[str, Any]:
        status = Counter(h.status for h in self.hyps.values())
        return {"transitions": len(self.store), "hypotheses": len(self.hyps), "status": dict(status),
                "events": dict(Counter(e.kind for e in self.events)),
                "proposals": dict(self.proposal_counts),
                **({"programs": {**self.program_counts, "sandbox": dict(self.programs.counters),
                                 "sandbox_unavailable": self.programs.unavailable}} if self.programs else {})}

    # ============================================================== persistence
    def to_dict(self) -> dict[str, Any]:
        return {"format": "swm2.wm/1", "config": dataclasses.asdict(self.cfg),
                "transitions": [t.to_dict() for t in self.store.transitions],
                "hypotheses": [h.to_dict() for h in self.hyps.values()],
                "events": [e.to_dict() for e in self.events], "constants": sorted(self.constants)}

    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.store.dump_jsonl(d / "transitions.jsonl")
        hyps = []
        for h in self.hyps.values():
            hd = h.to_dict()
            hd["stats"] = self.stats[h.id].to_dict(self.store)
            hyps.append(hd)
        (d / "hypotheses.json").write_text(json.dumps(hyps, indent=1, default=str))
        with (d / "events.jsonl").open("w") as f:
            for e in self.events:
                f.write(json.dumps(e.to_dict(), default=str) + "\n")
        meta = {"format": "swm2.wm/2", "config": dataclasses.asdict(self.cfg), "constants": sorted(self.constants),
                "summary": self.summary(), "calibration": self.calib.summary(),
                "proposal_counts": self.proposal_counts}
        (d / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        # arrival order of outcome fields (the baseline, and so every Bayes factor, depends on it)
        (d / "arrivals.json").write_text(json.dumps(self.baseline.order()))
        # running calibration sums: restored on load, so calibration continues exactly where it stopped
        (d / "calibration.json").write_text(json.dumps(self.calib.state(), default=str))
        with (d / "proposals.jsonl").open("w") as f:  # the most recent proposal logs (audit), not the full history
            for log in self.proposal_log[-PROPOSAL_LOG_KEEP:]:
                f.write(json.dumps(log, default=str) + "\n")
        return d

    @classmethod
    def load(cls, directory: str | Path, proposers: Iterable[Any] | None = None, *,
             programs: ProgramSandbox | None = None, is_read: Callable[[str], bool] | None = None) -> "WorldModel":
        """Rebuild from disk and RE-SCORE every hypothesis mechanically; stored stats are checked, not trusted.
        A rule whose re-scored record differs from the stored one is an error; a program (evaluated in a fresh
        sandbox worker) that no longer reproduces its record is retired instead."""
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        cfg = WMConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in meta["config"].items()})
        wm = cls(proposers=proposers, config=cfg, programs=programs, is_read=is_read)
        wm.constants = set(meta.get("constants", []))
        for tr in TransitionStore.load_jsonl(d / "transitions.jsonl"):
            i = wm.store.add(tr)
            wm.features.update(wm.store.queries[i].view)
        stored_order = None
        if _exists(d / "arrivals.json"):
            with open_text(d / "arrivals.json") as f:
                stored_order = json.load(f)
        outcomes = [tr.outcome for tr in wm.store.transitions]
        for i, t in HPYBaseline.replay_order(stored_order, len(wm.store), outcomes):
            wm.baseline.add(i, t, wm.store.transitions[i].action, vkey(outcomes[i][t]))
        with open_text(d / "hypotheses.json") as f:
            hyp_dicts = json.load(f)
        loaded = [(hd, Hypothesis.from_dict(hd)) for hd in hyp_dicts]

        def upto(h: Hypothesis) -> int | None:
            # a retired hypothesis stopped being scored when it was retired: re-score it up to that point (models
            # saved before ``retired_at`` was recorded re-score it on everything and skip the check)
            return h.retired_at if h.status == "retired" else None

        progs = [(h, wm._scope_order(h, upto(h))) for _, h in loaded if h.kind == "program"]
        if progs:  # all stored programs re-scored by one fresh sandbox worker
            wm._prefetch(progs, fresh=True)
        for hd, h in loaded:
            retired = h.status == "retired"
            st = wm._score_full(h, upto=upto(h))
            stored = hd.get("stats", {})
            check = not retired or h.retired_at is not None
            if stored and check and (stored.get("n"), stored.get("correct")) != (st.n, st.c):
                msg = f"re-scoring {h.id} gave {st.c}/{st.n}, stored {stored.get('correct')}/{stored.get('n')}"
                if h.kind != "program":
                    raise ValueError(msg)
                if not retired:  # not reproducible (sandbox unavailable, a limit hit): not trusted
                    h.status, h.retired_reason, h.retired_at = "retired", f"not reproducible on reload: {msg}", \
                        wm.baseline.seq
            if h.kind == "program" and h.status == "retired":
                wm._prog_cache.pop(h.id, None)
            wm.hyps[h.id] = h
            wm.stats[h.id] = st
            if h.status != "retired":
                for b in wm._bucket(h):
                    wm.index[b].append(h.id)
        if (d / "events.jsonl").exists() or (d / "events.jsonl.gz").exists():
            with open_text(d / "events.jsonl") as f:
                for line in f:
                    if line.strip():
                        wm.events.append(SurpriseEvent.from_dict(json.loads(line)))
        wm._event_n = len(wm.events)
        if _exists(d / "calibration.json"):
            with open_text(d / "calibration.json") as f:
                wm.calib = Calibration.from_state(json.load(f))
        if _exists(d / "proposals.jsonl"):
            with open_text(d / "proposals.jsonl") as f:
                wm.proposal_log = [json.loads(line) for line in f if line.strip()]
        wm.proposal_counts = dict(meta.get("proposal_counts") or {
            "calls": len(wm.proposal_log), "proposed": sum(p.get("proposed", 0) for p in wm.proposal_log),
            "accepted": sum(len(p.get("accepted", ())) for p in wm.proposal_log)})
        return wm
