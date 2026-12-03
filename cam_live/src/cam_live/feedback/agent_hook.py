"""cam_live.feedback.agent_hook — the integrated agent's side of the feedback hub (configuration section ``feedback``,
off by default; docs/RF.md).

    feedback:
      enabled: false            # follow consequences: ledger + obligations (+ value learning, journal records)
      use_value: false          # the learned value may enter policy updates (only with authority from evidence)
      meta_provisional: false   # R_psi's pooled meta-gradient also learns from the authorised value (needs use_value)
      note_after_s: 7200        # when a decision's consequences are scored prospectively
      obligation_horizon_s: 1209600

What it does in the agent (every call is guarded by ``agent.feedback is not None``):

* ``on_result(rec)`` after a decision is stored: the environment's consequence questions become obligations.
* ``due(now)`` (runtime step 4, ``LiveRuntime`` origin ``obligation``): re-measurement questions, measured by the
  verifier when the environment marked them verifiable, else by the environment adapter — never by a new path.
* ``on_outcomes(outs)`` in ``reconcile``: answers become ledger readings; an answered re-measurement is appended to the
  originating record as a question (horizon = time since the action) with its answer, so the world model trains on
  the consequence at every horizon it was measured, while nothing about the record becomes pending again.
* ``step()`` in ``internal_rewards``: prospective notes, verified targets, value refits, authority evidence; returns
  the journal rows the runtime logs (section 17: observed readings with provenance, estimates and their errors,
  authority decisions, model versions — labelled observed / estimate / verified).
* ``credit_fn`` chained in front of the agent's own credit: only with ``use_value`` and authority > 0.
* ``on_level`` from ``_verified_level``: in an objective whose environment does not attribute outcomes to decisions
  (the live membership objective), the hub's targets are intervals between signed level readings
  (``HubConfig.targets="interval"``), never the change after one decision.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..contracts import ExperienceRecord, OutcomeObservation, OutcomeQuery, OutcomeStatus
from .authority import AuthorityConfig
from .hub import WATCH_PREFIX, FeedbackHub, HubConfig
from .ledger import Origin
from .obligations import ObligationConfig
from .value import ValueConfig

OBLIGATION_ORIGIN = "obligation"


class AgentFeedback:
    def __init__(self, agent: Any, section: Mapping[str, Any]):
        self.agent = agent
        self.section = dict(section or {})
        sec = self.section
        embed = self._embedder(agent)
        self.use_value = bool(sec.get("use_value", False))
        self.hub = FeedbackHub(
            cfg=HubConfig(use_value=True, train_value=bool(sec.get("train_value", True))),
            value_cfg=ValueConfig(enabled=True, seed=int(getattr(agent.cfg, "seed", 0) or 0)),
            authority_cfg=AuthorityConfig(enabled=True, note_after_s=float(sec.get("note_after_s", 7200.0))),
            obligation_cfg=ObligationConfig(enabled=True,
                                            horizon_s=float(sec.get("obligation_horizon_s", 14 * 86400.0))),
            embed=embed)
        self.attached = 0
        if self.use_value and bool(sec.get("meta_provisional", False)):
            # R_psi's pooled outer utility may use the value of matured, unverified decisions (only with authority)
            agent.meta.provisional_utility = lambda r: (self.hub.credit_fn(r) or (None,))[0]

    @staticmethod
    def _embedder(agent: Any) -> Optional[Callable[[Sequence[str]], Any]]:
        """The shared network's semantic text encoder (goal encoder) when available, detached, cached."""
        model = getattr(agent, "model", None)
        enc = getattr(model, "encode_goals", None)
        if not callable(enc):
            return None
        import torch
        cache: Dict[str, Any] = {}

        def embed(texts: Sequence[str]) -> Any:
            miss = [t for t in texts if t not in cache]
            if miss:
                with torch.no_grad():
                    e = enc(list(miss)).detach().float().cpu()
                for t, v in zip(miss, e):
                    cache[t] = v
            return torch.stack([cache[t] for t in texts]) if texts else torch.zeros(0, 1)
        return embed

    # ------------------------------------------------------------------------------------------- agent calls
    def segment(self) -> int:
        return int(getattr(getattr(self.agent, "meta", None), "_life", 0) or 0)

    def on_result(self, exp_id: str) -> int:
        rec = self.agent.store.get(exp_id)
        if rec is None:
            return 0
        vers = {"model": str(getattr(self.agent.model, "version", "") or ""),
                "reward": str(getattr(getattr(self.agent.meta, "reward", None), "version", "") or "")}
        now = float(self.agent.clock.now())
        n = self.hub.on_result(rec, segment=self.segment(), now=now, versions=vers)
        self._watch_from(rec, now, vers)
        return n

    def _watch_from(self, rec: ExperienceRecord, now: float, vers: Mapping[str, str]) -> Optional[str]:
        """§19: persistent page references - a page CAM chose to follow (``internal.watch``) or a page it published
        (``publish.submit`` to a site: the result names the page's address)."""
        if rec.result is None or str(rec.result.status) != "ok":
            return None
        a, d = rec.decision.chosen, rec.decision
        url, scope, reason = "", "artifact", ""
        if a.operation == "internal.watch":
            url = str(a.arguments.get("url", ""))
            scope = "account" if a.arguments.get("kind") == "account" else "artifact"
            reason = str(a.arguments.get("reason", ""))
        elif a.operation == "publish.submit":
            for o in rec.result.observations:
                where = (o.data or {}).get("where") or {}
                cand = str(where.get("url") or "") if isinstance(where, Mapping) else ""
                if cand.startswith(("http://", "https://")):
                    url, reason = cand, "published by CAM"
                    break
        if not url:
            return None
        origin = Origin(decision_id=d.decision_id, exp_id=rec.exp_id, action_id=a.action_id,
                        objective_id=rec.objective_id, operation=a.operation,
                        ts=float(rec.result.ended or d.ts), versions=dict(vers))
        return self.hub.watch_page(url, origin=origin, now=now, scope=scope, reason=reason)

    def watch_target(self, query_id: str) -> Optional[Dict[str, str]]:
        return self.hub.watch_target(query_id)

    def page(self, query_id: str, obs: Any) -> Dict[str, Any]:
        summary = self.hub.on_page(query_id, obs, float(self.agent.clock.now()))
        return {"summary": summary, "text": self.hub.page_text(summary)}

    def due(self) -> List[OutcomeQuery]:
        return self.hub.due(float(self.agent.clock.now()))

    def on_outcomes(self, outs: Sequence[OutcomeObservation]) -> int:
        n = 0
        now = float(self.agent.clock.now())
        for o in outs:
            own = self.hub.q_owner.get(o.query_id)
            if own is None:
                continue
            q = self.agent.store.query(o.query_id) if hasattr(self.agent.store, "query") else None
            ob_id = self.hub.obligations.by_query.get(o.query_id)
            ob = self.hub.obligations.items.get(ob_id) if ob_id else None
            if q is None and ob is not None:
                t = ob.template
                q = OutcomeQuery(query_id=o.query_id, metric=ob.metric, kind=t.get("kind", "real"),
                                 description=t.get("description", ""), categories=list(t.get("categories", [])))
            if q is None:
                continue
            ev = self.hub.on_outcome(q, o, now)
            n += int(ev is not None)
            if ob is not None and o.status == OutcomeStatus.OBSERVED and o.value is not None \
                    and not str(q.metric).startswith(WATCH_PREFIX):
                self._attach(own[0], q, o)
        return n

    def on_level(self, value: float, at: float) -> None:
        """A signed reading of the objective's level metric (the agent's ``_verified_level``)."""
        t = getattr(self.agent, "task", None)
        if t is None:
            return
        attributing = t.objective_id in (getattr(self.agent, "attributing", None) or set())
        self.hub.cfg.targets = "decision" if attributing else "interval"
        self.hub.on_level(t.objective_id, self.agent._goal_text() if hasattr(self.agent, "_goal_text")
                          else t.objective, float(value), float(at))

    def on_verified(self, vo: Any, checked: bool) -> int:
        return self.hub.on_verified(vo, float(self.agent.clock.now()), checked=checked)

    def _attach(self, exp_id: str, q: OutcomeQuery, o: OutcomeObservation) -> None:
        """An answered re-measurement joins its record as a question asked from the action's end with the horizon
        at which it was answered (appending a question and its answer is the store's permitted change)."""
        rec = self.agent.store.get(exp_id)
        if rec is None or rec.result is None:
            return
        t0 = float(rec.result.ended or rec.decision.ts)
        if not o.observed_at or o.observed_at < t0:
            return
        qa = dataclasses.replace(q, issued_at=t0, horizon_s=float(o.observed_at) - t0,
                                 decision_id=rec.decision.decision_id, goal_relevant=False)
        if any(x.query_id == qa.query_id for x in rec.queries):
            return
        rec.queries = list(rec.queries) + [qa]
        rec.outcomes = list(rec.outcomes) + [dataclasses.replace(o, verified=bool(o.verified))]
        try:
            self.agent.store.update(rec)
            self.attached += 1
        except Exception:  # noqa: BLE001 — a record that refuses the change keeps its history; the ledger has it
            pass

    def step(self, records: Optional[Sequence[ExperienceRecord]] = None) -> Dict[str, Any]:
        if records is None:
            ids = list(self.hub.exp_meta)[-512:]
            many = getattr(self.agent.store, "get_many", None)
            records = [r for r in (many(ids) if many is not None else [self.agent.store.get(i) for i in ids])
                       if r is not None]
        out = self.hub.step(records, float(self.agent.clock.now()))
        out["journal"] = self.hub.journal()
        out["authority"] = self.hub.authority.authority
        out["use_value"] = self.use_value
        out["attached_remeasurements"] = self.attached
        return out

    def chain(self, own: Callable[[ExperienceRecord], Optional[Tuple[float, str, bool]]]
              ) -> Callable[[ExperienceRecord], Optional[Tuple[float, str, bool]]]:
        """The agent's own credit first (RUDDER / COCOA / simple, evidence-selected); the consequence value only for
        a row without it, and only when ``use_value`` is on and the value has authority."""
        def fn(rec: ExperienceRecord) -> Optional[Tuple[float, str, bool]]:
            c = own(rec)
            if c is not None or not self.use_value:
                return c
            return self.hub.credit_fn(rec)
        return fn

    def status(self) -> Dict[str, Any]:
        return {**self.hub.summary(), "use_value": self.use_value, "attached_remeasurements": self.attached}

    def state_dict(self) -> Dict[str, Any]:
        return {"hub": self.hub.state_dict(), "attached": self.attached}

    def load_state_dict(self, d: Optional[Mapping[str, Any]]) -> bool:
        if not d:
            return False
        self.hub.load_state_dict(d["hub"])
        self.attached = int(d.get("attached", 0))
        return True
