"""cam_live.feedback.hub — one object that connects stored decisions to the consequence ledger, the measurement
obligations, the learned consequence value and its authority (directive sections 4-11, 17).

The hub is driven by its owner (the integrated agent, or an experiment driver) with plain calls:

    on_result(rec)                 an executed decision: its declared consequence questions become obligations,
                                   the artifact it created is registered with its origin
    on_outcome(rec, q, o, now)     an answer to one of those questions (or a re-measurement): a ledger reading
    due(now)                       re-measurement questions the owner should have measured (authorized paths only)
    step(records, now)             prospective notes (value at ``note_after_s``), verified targets -> value-model
                                   samples and authority evidence
    credit_fn(rec)                 the provisional goal value of a pending decision for ``reward.inner`` (None while
                                   the value has no authority, or for a decision whose verified progress is final)
    journal()                      records for the decision / learning journal (section 17)

It never decides what to measure beyond what the environment declared, never measures anything itself and never
touches verified outcomes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..contracts import ExperienceRecord, OutcomeObservation, OutcomeQuery, OutcomeStatus
from ..reward.inner import verified_progress
from ..reward.windows import independence_key
from .authority import AuthorityConfig, ConsequenceAuthority
from .ledger import OBSERVED, REMOVED, UNAVAILABLE, ConsequenceLedger, Origin, Reading
from .metrics import (CUMULATIVE, PROV_PLATFORM, PROV_RESULT, PROV_VERIFIER, SCOPE_ARTIFACT, MetricDescriptor,
                      MetricRegistry, split_metric)
from .obligations import ObligationBook, ObligationConfig
from .page_metrics import PageView, canonical_url, extract, match, page_id, site_key
from .value import ConsequenceValue, Sample, ValueConfig

LABEL = "consequence"
WATCH = "browser_watch"           # category of a scheduled browser observation question
WATCH_PREFIX = "watch."


@dataclass
class HubConfig:
    #: categories of an environment-declared question that mark it as a consequence of CAM's action worth following
    #: (anything not goal-relevant qualifies unless ``consequence_categories`` is set)
    consequence_categories: Tuple[str, ...] = ()
    platform_categories: Tuple[str, ...] = ("platform",)
    train_value: bool = True
    use_value: bool = True             # the learned value (else ``fixed_weights``)
    fixed_weights: Optional[Dict[str, float]] = None   # research arm: hand-set weight per metric key (symlog deltas)
    fixed_scale: float = 1.0
    baseline_fn: Optional[Callable[[ExperienceRecord], Optional[float]]] = None
    max_pending_notes: int = 4096
    #: "decision": targets are the per-decision verified progress the environment attributes (each decision its own
    #: outcome); "interval": the objective's verifier measures only a level (e.g. a member count), so each interval
    #: between two signed level readings is one target - the level change against every attributable consequence
    #: observed in it (return decomposition); a decision is never credited with the change that followed it, and no
    #: per-decision authority evidence is formed (the value informs nothing until interval evidence is defined)
    targets: str = "decision"


class FeedbackHub:
    def __init__(self, *, registry: Optional[MetricRegistry] = None, ledger: Optional[ConsequenceLedger] = None,
                 obligations: Optional[ObligationBook] = None, value: Optional[ConsequenceValue] = None,
                 authority: Optional[ConsequenceAuthority] = None, cfg: Optional[HubConfig] = None,
                 value_cfg: Optional[ValueConfig] = None, authority_cfg: Optional[AuthorityConfig] = None,
                 obligation_cfg: Optional[ObligationConfig] = None, embed: Any = None):
        self.cfg = cfg or HubConfig()
        self.registry = registry or MetricRegistry()
        self.ledger = ledger or ConsequenceLedger(self.registry)
        self.obligations = obligations or ObligationBook(obligation_cfg or ObligationConfig(enabled=True))
        self.value = value or ConsequenceValue(self.registry, value_cfg or ValueConfig(enabled=True), embed=embed)
        n_controls = len(self.value.placebos) + 1
        self.authority = authority or ConsequenceAuthority(n_controls, authority_cfg or AuthorityConfig(enabled=True))
        self.q_owner: Dict[str, Tuple[str, str, str]] = {}     # query id -> (exp_id, artifact, shared metric)
        self.exp_meta: Dict[str, Dict[str, Any]] = {}          # exp_id -> {goal, ts, objective, segment, group}
        self.noted: Dict[str, Dict[str, Any]] = {}             # exp_id -> the prospective note
        self.trained: set = set()
        self.levels: Dict[str, Tuple[float, float]] = {}          # objective -> (latest signed level, its time)
        self.pages: Dict[str, Dict[str, Any]] = {}                 # page id -> persistent page reference (§19)
        self.journal_rows: List[Dict[str, Any]] = []
        self.counters: Dict[str, int] = {"readings": 0, "events": 0, "duplicates": 0, "notes": 0, "targets": 0,
                                         "refits": 0, "credit_calls": 0, "credit_given": 0}

    # ------------------------------------------------------------------------------------------- records
    def _is_consequence(self, q: OutcomeQuery) -> bool:
        if q.goal_relevant:
            return False
        if self.cfg.consequence_categories:
            return any(c in self.cfg.consequence_categories for c in q.categories)
        return True

    def on_result(self, rec: ExperienceRecord, *, segment: int = 0, now: Optional[float] = None,
                  versions: Optional[Mapping[str, str]] = None, strategy: str = "", procedure: str = "") -> int:
        """Register what an executed decision will have consequences on. Returns the number of obligations opened."""
        d = rec.decision
        t0 = float(rec.result.ended if rec.result is not None and rec.result.ended else d.ts)
        self.exp_meta[rec.exp_id] = {"goal": rec.goal_text, "ts": t0, "objective": rec.objective_id,
                                     "segment": int(segment), "group": independence_key(rec),
                                     "decision_id": d.decision_id}
        if rec.result is None:
            return 0
        origin = Origin(decision_id=d.decision_id, exp_id=rec.exp_id, action_id=d.chosen.action_id,
                        objective_id=rec.objective_id, operation=d.chosen.operation, ts=t0,
                        strategy=strategy, procedure=procedure, versions=dict(versions or {}))
        n = 0
        for q in rec.result.expected_outcomes:
            if not self._is_consequence(q):
                continue
            shared, inst = split_metric(q.metric, [d.chosen.action_id])
            artifact = inst or d.chosen.action_id
            platform = any(c in self.cfg.platform_categories for c in q.categories)
            verified = "verifiable" in q.categories
            prov = PROV_VERIFIER if verified else (PROV_PLATFORM if platform else PROV_RESULT)
            self.registry.register(MetricDescriptor(
                key=shared, meaning=q.description, unit="count" if q.kind == "count" else "", kind=q.kind,
                semantics=CUMULATIVE if q.kind == "count" else "level", scope=SCOPE_ARTIFACT,
                source=d.chosen.operation, provenance=prov, reliability={PROV_VERIFIER: 0.98, PROV_PLATFORM: 0.9}
                .get(prov, 0.85), verified=verified), t0)
            base = {shared: 0.0} if q.kind == "count" else None
            self.ledger.register_artifact(artifact, origin, baselines=base)
            self.q_owner[q.query_id] = (rec.exp_id, artifact, shared)
            ob = self.obligations.open(q, artifact=f"{artifact}#{shared}", origin=origin.to_dict(),
                                       now=float(now if now is not None else t0))
            if ob is not None:
                ob.template["metric_shared"] = shared
                ob.template["artifact"] = artifact
                ob.template["exp_id"] = rec.exp_id
                n += 1
        return n

    def due(self, now: float) -> List[OutcomeQuery]:
        qs = self.obligations.due(now)
        for q in qs:
            ob = self.obligations.items.get(self.obligations.by_query.get(q.query_id, ""))
            if ob is not None:
                self.q_owner[q.query_id] = (ob.template.get("exp_id", ""), ob.template.get("artifact", ""),
                                            ob.template.get("metric_shared", q.metric))
        return qs

    def on_outcome(self, q: OutcomeQuery, o: OutcomeObservation, now: float) -> Optional[Any]:
        """An answer to a consequence question (the environment's own or a re-measurement). Unknown questions are
        ignored (they are not consequences this hub follows)."""
        own = self.q_owner.get(q.query_id)
        if own is None or str(q.metric).startswith(WATCH_PREFIX):
            return None                       # a page observation's readings arrive through ``on_page``
        exp_id, artifact, shared = own
        self.counters["readings"] += 1
        status = {OutcomeStatus.OBSERVED: OBSERVED}.get(o.status, UNAVAILABLE)
        if o.status == OutcomeStatus.OBSERVED and str(o.source).endswith(":removed"):
            status = REMOVED
        r = Reading(metric=shared, value=o.value if status == OBSERVED else None, observed_at=float(o.observed_at or now),
                    artifact=artifact, status=status, uncertainty=float(o.uncertainty or 0.0), source=o.source)
        ev = self.ledger.admit(r)
        if q.query_id in self.obligations.by_query:
            self.obligations.answered(q.query_id, o.value if status == OBSERVED else None, now,
                                      status="removed" if status == REMOVED else
                                      ("observed" if status == OBSERVED else "unavailable"))
        if ev is None:
            self.counters["duplicates"] += 1
            return None
        self.counters["events"] += 1
        self.value.note_event(ev)
        self.journal_rows.append({"type": "consequence_reading", "label": "observed", "exp_id": exp_id,
                                  "metric": ev.metric, "kind": ev.kind, "value": ev.value, "delta": ev.delta,
                                  "horizon_s": ev.horizon_s, "provenance": ev.provenance,
                                  "reliability": round(ev.reliability, 4), "verified": ev.verified,
                                  "observed_at": ev.observed_at, "event": ev.eid})
        return ev

    # ------------------------------------------------------------------------------------------- web pages (§19)
    def watch_page(self, url: str, *, origin: Origin, now: float, view: Optional[PageView] = None,
                   scope: str = SCOPE_ARTIFACT, session: str = "research:watch", reason: str = "") -> Optional[str]:
        """Keep a persistent reference to a page: CAM's own artifact (``scope="artifact"``: what the page showed when
        the reference was made is the baseline, so later changes are the artifact's consequences) or an account /
        dashboard page (``scope="account"``: changes are recorded, no decision is credited with them). It is then
        observed on a schedule (an obligation of category ``browser_watch``) without any decision by the learner.
        Returns the page id (None for a non-web URL)."""
        if not str(url).startswith(("http://", "https://")):
            return None
        pid = page_id(url)
        if pid in self.pages:
            return pid
        canon, site = canonical_url(url), site_key(url)
        found = extract(view) if view is not None else []
        locs, base = [], {}
        for pm in found:
            key = self._page_metric(site, pm, canon)
            locs.append({**pm.locator, "metric": key})
            if scope == SCOPE_ARTIFACT:
                base[key] = pm.value
        if scope != SCOPE_ARTIFACT:
            origin = Origin(objective_id=origin.objective_id, ts=origin.ts, operation=origin.operation)
        self.ledger.register_artifact(pid, origin, baselines=base, scope=scope, kind="web_page")
        self.pages[pid] = {"url": canon, "session": session, "scope": scope, "site": site, "locators": locs,
                           "created": float(now), "reason": str(reason)[:200], "reads": 0, "missing": 0}
        q = OutcomeQuery(query_id=f"q_{pid}_0", metric=f"{WATCH_PREFIX}{pid}", kind="real", horizon_s=0.0,
                         issued_at=float(now), categories=[WATCH], description=f"scheduled observation of {canon}")
        self.obligations.open(q, artifact=pid, origin=origin.to_dict(), now=float(now),
                              first_due=float(now) + self.obligations.cfg.min_interval_s)
        self.journal_rows.append({"type": "consequence_watch", "label": "reference", "page": pid, "url": canon,
                                  "scope": scope, "metrics": [l["metric"] for l in locs], "reason": str(reason)[:200]})
        return pid

    def _page_metric(self, site: str, pm: Any, url: str) -> str:
        key = f"web.{site}.{pm.key}"
        self.registry.register(MetricDescriptor(
            key=key, meaning=f"{pm.label} shown on a {site.replace('_', '.')} page" +
            (f" (section {pm.context})" if pm.context else ""), unit=pm.unit, kind="real", semantics="level",
            scope=SCOPE_ARTIFACT, source=site, provenance="observation", reliability=round(0.9 * pm.confidence, 3)),
            self.ledger._now())
        return key

    def watch_target(self, query_id: str) -> Optional[Dict[str, str]]:
        """What the runtime should observe for a due ``browser_watch`` question (None: not a page of this hub)."""
        ob = self.obligations.items.get(self.obligations.by_query.get(query_id, ""))
        page = self.pages.get(ob.artifact) if ob is not None else None
        return None if page is None else {"url": page["url"], "session": page["session"], "page": ob.artifact}

    def on_page(self, query_id: str, obs: Any, now: float) -> Dict[str, Any]:
        """A scheduled observation of a watched page arrived: each remembered measurement found again becomes a
        reading (a change since the last one), a vanished one is missing (never 0), new ones are added, a page the
        site answers 404 / 410 for is removed. Returns a short summary (also for the learner's context)."""
        ob = self.obligations.items.get(self.obligations.by_query.get(query_id, ""))
        pid = ob.artifact if ob is not None else ""
        page = self.pages.get(pid)
        if page is None:
            return {"page": pid, "known": False}
        view = PageView.from_observation(obs)
        page["reads"] += 1
        out: Dict[str, Any] = {"page": pid, "url": page["url"], "http_status": view.http_status, "changes": [],
                               "missing": [], "new": []}
        if view.http_status in (404, 410):
            self.ledger.admit(Reading(metric=page["locators"][0]["metric"] if page["locators"] else
                                      f"web.{page['site']}.page", value=None, observed_at=float(now), artifact=pid,
                                      status=REMOVED, source="browser"))
            self.obligations.answered(query_id, None, now, status="removed")
            out["removed"] = True
            self.journal_rows.append({"type": "consequence_reading", "label": "observed", "page": pid,
                                      "kind": "removed", "http_status": view.http_status})
            return out
        found = extract(view)
        hits = match(page["locators"], found)
        used = {id(h) for h in hits if h is not None}
        fp = 0.0
        for loc, pm in zip(page["locators"], hits):
            if pm is None:
                out["missing"].append(loc["metric"])
                continue
            ev = self.ledger.admit(Reading(metric=loc["metric"], value=pm.value, observed_at=float(now), artifact=pid,
                                           source="browser", uncertainty=0.0))
            fp += pm.value
            if ev is not None:
                self.counters["events"] += 1
                self.value.note_event(ev)
                if ev.delta:
                    out["changes"].append((loc["metric"], pm.value, ev.delta))
        for pm in found:                              # measurements the page shows now that were not there before
            if id(pm) in used or len(page["locators"]) >= 64:
                continue
            key = self._page_metric(page["site"], pm, page["url"])
            page["locators"].append({**pm.locator, "metric": key})
            self.ledger.admit(Reading(metric=key, value=pm.value, observed_at=float(now), artifact=pid,
                                      source="browser"))
            out["new"].append((key, pm.value))
        page["missing"] = len(out["missing"])
        self.counters["readings"] += 1
        self.obligations.answered(query_id, fp if hits else None, now,
                                  status="observed" if any(h is not None for h in hits) or not hits else "unavailable")
        self.journal_rows.append({"type": "consequence_reading", "label": "observed", "page": pid,
                                  "url": page["url"], "http_status": view.http_status,
                                  "changes": [[m, v, d] for m, v, d in out["changes"]], "missing": out["missing"],
                                  "new": [[m, v] for m, v in out["new"]]})
        return out

    def page_text(self, summary: Mapping[str, Any]) -> str:
        """One factual line for the learner's context about a scheduled page observation (no advice)."""
        if not summary.get("known", True):
            return ""
        if summary.get("removed"):
            return f"scheduled observation: {summary.get('url')} is gone (HTTP {summary.get('http_status')})"
        parts = [f"{m.split('.')[-1]} {v:g} ({d:+g})" for m, v, d in summary.get("changes", [])[:8]]
        miss = [m.split(".")[-1] for m in summary.get("missing", [])[:4]]
        txt = f"scheduled observation of {summary.get('url')}: " + (", ".join(parts) if parts else "no change")
        if miss:
            txt += "; no longer shown: " + ", ".join(miss)
        return txt

    def on_level(self, objective_id: str, goal: str, value: float, at: float) -> Optional[Dict[str, Any]]:
        """A signed reading of the objective's level metric (``targets="interval"``): the interval since the previous
        reading becomes one value-model sample. Returns the sample's summary (None for the first reading, a reading
        not later than the previous one, or ``targets="decision"``)."""
        if self.cfg.targets != "interval" or not math.isfinite(float(value)):
            return None
        prev = self.levels.get(objective_id)
        if prev is not None and float(at) <= prev[1]:
            return None
        self.levels[objective_id] = (float(value), float(at))
        if prev is None:
            return None
        v0, t0 = prev
        evs = [e for e in self.ledger.for_objective(objective_id)
               if t0 < e.observed_at <= float(at) and e.origin.get("exp_id")]
        tup = [t for t in (self.value.event_tuple(e, self.registry) for e in evs) if t is not None]
        est = self.value._values(list(self.value.members), goal, tup, kind="interval", dt_s=float(at) - t0) \
            if tup else None
        pred = float(est.mean()) if est is not None and len(est) else 0.0
        y = float(value) - v0
        refit = False
        if self.cfg.train_value and self.cfg.use_value:
            refit = self.value.add_sample(Sample(goal, tup, y, kind="interval", dt_s=float(at) - t0,
                                                 key=f"{objective_id}@{float(at)!r}"))
            self.counters["targets"] += 1
            self.counters["refits"] += int(refit)
        row = {"type": "consequence_interval", "label": "verified", "objective": objective_id, "from": t0,
               "to": float(at), "level_change": y, "n_events": len(tup), "estimate_before_fit": pred,
               "error": y - pred, "value_version": self.value.version, "refit": refit}
        self.journal_rows.append(row)
        return row

    def on_verified(self, vo: Any, now: float, *, checked: bool) -> int:
        """The verifier's signed secondary measures of the objective (retention, participation, consented feedback,
        operating cost, ...) as verified readings of the objective (scope ``objective``, no decision origin: no single
        decision caused them, so they enter no decision's value). Only a signature that checked (``checked``)."""
        if not checked or vo is None:
            return 0
        art = f"objective:{vo.objective_id}"
        n = 0
        for q in list(getattr(vo, "secondary", None) or []):
            try:
                v = float(q.value)
            except (TypeError, ValueError):
                continue
            key = "verified.secondary." + ".".join(p for p in str(q.name).split(".") if p)
            self.registry.register(MetricDescriptor(
                key=key, meaning=f"{q.name} of the objective, measured by the independent verifier", unit=q.unit,
                semantics="level", scope="objective", source="verifier", provenance=PROV_VERIFIER, reliability=0.98,
                verified=True), now)
            if art not in self.ledger.artifacts:
                self.ledger.register_artifact(art, Origin(objective_id=str(vo.objective_id),
                                                          ts=float(vo.evaluated_at)), scope="objective")
            ev = self.ledger.admit(Reading(metric=key, value=v, observed_at=float(vo.evaluated_at), artifact=art,
                                           source="verifier", dedup_key=f"{art}|{key}|{float(vo.evaluated_at)!r}"))
            if ev is not None:
                n += 1
                self.journal_rows.append({"type": "consequence_reading", "label": "verified", "metric": key,
                                          "kind": ev.kind, "value": ev.value, "delta": ev.delta,
                                          "provenance": "verifier", "observed_at": ev.observed_at,
                                          "event": ev.eid})
        return n

    # ------------------------------------------------------------------------------------------- values
    def _events(self, exp_id: str, until: Optional[float] = None) -> List[Any]:
        evs = self.ledger.for_exp(exp_id)
        return [e for e in evs if until is None or e.observed_at <= until]

    def estimate(self, exp_id: str, goal: str, until: Optional[float] = None) -> Dict[str, Any]:
        evs = self._events(exp_id, until)
        if self.cfg.use_value:
            return self.value.value(goal, evs)
        w = self.cfg.fixed_weights or {}
        tot = 0.0
        for e in evs:
            if e.delta is not None:
                tot += w.get(e.metric, 0.0) * math.copysign(math.log1p(abs(e.delta)), e.delta)
        tot *= self.cfg.fixed_scale
        return {"mean": tot, "std": 0.0, "provisional": tot, "n_events": len(evs), "placebo": [],
                "fixed_proxy": tot, "version": 0, "trained": False, "label": "fixed"}

    def credit_fn(self, rec: ExperienceRecord) -> Optional[Tuple[float, str, bool]]:
        """``reward.inner.PolicyImprovementLoss.credit_fn``: (provisional goal value, label, return_like=False) for a
        pending decision while the value has authority; None otherwise (the row keeps its other goal source)."""
        self.counters["credit_calls"] += 1
        if verified_progress(rec) is not None or self.cfg.targets == "interval":
            return None
        a = self.authority.authority
        if a <= 0 or rec.exp_id not in self.exp_meta:
            return None
        est = self.estimate(rec.exp_id, self.exp_meta[rec.exp_id]["goal"])
        if est["n_events"] == 0:
            return None
        base = self.cfg.baseline_fn(rec) if self.cfg.baseline_fn is not None else None
        v = a * float(est["provisional"]) + (1.0 - a) * float(base or 0.0)
        if not math.isfinite(v):
            return None
        self.counters["credit_given"] += 1
        return v, LABEL, False

    # ------------------------------------------------------------------------------------------- learning
    def step(self, records: Iterable[ExperienceRecord], now: float) -> Dict[str, Any]:
        """Prospective notes and verified targets for the given (recent and pending) decisions."""
        notes, resolved, refits, decisions = 0, 0, 0, []
        note_after = float(self.authority.cfg.note_after_s)
        for rec in records:
            meta = self.exp_meta.get(rec.exp_id)
            if meta is None:
                continue
            y = verified_progress(rec)
            if self.cfg.targets == "interval":
                continue                                 # no per-decision targets or notes (see HubConfig.targets)
            if y is None and rec.exp_id not in self.noted and now - meta["ts"] >= note_after \
                    and len(self.noted) < self.cfg.max_pending_notes:
                est = self.estimate(rec.exp_id, meta["goal"], until=now)
                base = self.cfg.baseline_fn(rec) if self.cfg.baseline_fn is not None else None
                note = {"learned": float(est["provisional"]), "baseline": float(base or 0.0),
                        "controls": list(est["placebo"]), "version": f"v{est['version']}", "at": now,
                        "n_events": est["n_events"], "std": est["std"]}
                self.noted[rec.exp_id] = note
                # evidence only from the decisions the value would be used for (``credit_fn`` gives nothing to a
                # decision without observed consequences): the selection reads nothing but what was observed before
                # the verified outcome, so the prospective test stays valid, and the comparison is about ordering
                # decisions *by their consequences* (not "something happened" vs "nothing happened", which every
                # monotone function of engagement counts gets right)
                if self.cfg.use_value and note["n_events"] > 0 and len(note["controls"]) == self.authority.n_controls:
                    self.authority.note(rec.exp_id, segment=meta["segment"], group=meta["group"],
                                        learned=note["learned"], baseline=note["baseline"],
                                        controls=note["controls"], version=note["version"], ts=now)
                notes += 1
                self.counters["notes"] += 1
                self.journal_rows.append({"type": "consequence_value", "exp_id": rec.exp_id, "at": now,
                                          "label": est["label"], "estimate": note["learned"], "std": note["std"],
                                          "baseline": note["baseline"], "n_events": note["n_events"],
                                          "model_version": note["version"], "authority": self.authority.authority})
            if y is not None and rec.exp_id not in self.trained:
                self.trained.add(rec.exp_id)
                resolved += 1
                if rec.exp_id in self.noted:
                    d = self.authority.resolve(rec.exp_id, float(y), now)
                    if d is not None:
                        decisions.append(d)
                        if d["action"] != "hold":
                            self.journal_rows.append({"type": "consequence_authority", "label": "evidence", **d,
                                                      "value_version": self.value.version})
                    self.journal_rows.append({"type": "consequence_outcome", "exp_id": rec.exp_id, "at": now,
                                              "verified_progress": float(y),
                                              "estimate": self.noted[rec.exp_id]["learned"],
                                              "error": float(y) - self.noted[rec.exp_id]["learned"]})
                if self.cfg.train_value and self.cfg.use_value:
                    tup_note = [t for t in (self.value.event_tuple(e, self.registry)
                                            for e in self._events(rec.exp_id, until=self.noted.get(rec.exp_id, {})
                                                                  .get("at"))) if t is not None]
                    tup_all = [t for t in (self.value.event_tuple(e, self.registry)
                                           for e in self._events(rec.exp_id)) if t is not None]
                    self.counters["targets"] += 1
                    if rec.exp_id in self.noted and tup_note != tup_all:
                        self.value.add_sample(Sample(meta["goal"], tup_note, float(y), key=rec.exp_id + "@note",
                                                     weight=0.5))
                    if self.value.add_sample(Sample(meta["goal"], tup_all, float(y), key=rec.exp_id + "@final")):
                        refits += 1
                        self.counters["refits"] += 1
                        fit = self.value.fit_log[-1] if self.value.fit_log else {}
                        self.journal_rows.append({"type": "consequence_value_update", "label": "learning",
                                                  "applied": True, **fit})
        return {"notes": notes, "resolved": resolved, "refits": refits, "authority": self.authority.authority,
                "decisions": decisions}

    def journal(self, clear: bool = True) -> List[Dict[str, Any]]:
        out = list(self.journal_rows)
        if clear:
            self.journal_rows = []
        return out

    def new_objective(self) -> None:
        """A new objective of the same lifetime: the learned value (what consequences were worth under which goals)
        is kept, its authority is not. A consequence can be worth something else for another goal, so the value
        earns weight for the new objective on new prospective evidence (the history of decisions is kept)."""
        old = self.authority
        self.authority = ConsequenceAuthority(old.n_controls, old.cfg)
        self.authority.history = list(old.history) + [{"action": "reset", "reason": "new_objective",
                                                        "authority": 0.0}]
        self.authority.n_revoked = old.n_revoked

    # ------------------------------------------------------------------------------------------- persistence
    def state_dict(self) -> Dict[str, Any]:
        keep = list(self.exp_meta)[-8192:]
        return {"version": 1, "registry": self.registry.state_dict(), "ledger": self.ledger.state_dict(),
                "obligations": self.obligations.state_dict(), "value": self.value.state_dict(),
                "authority": self.authority.state_dict(),
                "q_owner": {k: list(v) for k, v in list(self.q_owner.items())[-20_000:]},
                "exp_meta": {k: self.exp_meta[k] for k in keep},
                "noted": {k: v for k, v in self.noted.items() if k in self.exp_meta},
                "trained": sorted(self.trained)[-20_000:], "counters": dict(self.counters),
                "levels": {k: list(v) for k, v in self.levels.items()},
                "pages": dict(self.pages)}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self.registry.load_state_dict(d["registry"])
        self.ledger.load_state_dict(d["ledger"])
        self.obligations.load_state_dict(d["obligations"])
        self.value.load_state_dict(d["value"])
        self.authority.load_state_dict(d["authority"])
        self.q_owner = {k: tuple(v) for k, v in (d.get("q_owner") or {}).items()}
        self.exp_meta = dict(d.get("exp_meta") or {})
        self.noted = dict(d.get("noted") or {})
        self.trained = set(d.get("trained") or [])
        self.levels = {k: (float(v[0]), float(v[1])) for k, v in (d.get("levels") or {}).items()}
        self.pages = {k: dict(v) for k, v in (d.get("pages") or {}).items()}
        self.counters.update({k: int(v) for k, v in (d.get("counters") or {}).items()})

    def summary(self) -> Dict[str, Any]:
        return {"counters": dict(self.counters), "ledger": self.ledger.summary(),
                "obligations": dict(self.obligations.counters), "value_version": self.value.version,
                "authority": self.authority.summary()}
