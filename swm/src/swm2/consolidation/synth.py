"""Controlled synthetic experience streams (tests and the benchmark): a knowledge repository plus per-episode trace
files in the layout ``SWMv2.run_task`` writes, so the same loader (``EvidenceStore.from_system``) reads them.

    s = Stream(tmp_path)
    ev = s.episode([("get_shop/orders", "ok")], scope="shop/eu", score=1.0, instruction="list the orders")
    s.entry("f-orders", "Listing orders works", evidence=[f"{ev}:0"], claim=("get_shop/orders", "ok"))
    report = s.run()
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from swm2.knowledge.repository import Repository
from swm2.knowledge.schema import Entry, Scope

from .api import consolidate
from .evidence import EvidenceStore
from .model import ConsolidationConfig


class Stream:
    def __init__(self, root: str | Path, env: str = "syn", repo_config: Mapping[str, Any] | None = None):
        self.root = Path(root)
        self.env = env
        (self.root / "episodes").mkdir(parents=True, exist_ok=True)
        kdir = self.root / "knowledge"
        self.repo = Repository.open(kdir) if (kdir / "repo.json").exists() else \
            Repository.init(kdir, config=dict(repo_config) if repo_config else None)
        self.n = len(list((self.root / "episodes").glob("ep*.json")))
        self.t = self.n
        self._pending: list[Entry] = []

    # ------------------------------------------------------------------------------------------ evidence
    def episode(self, steps: Sequence[Any], *, scope: str = "shop", score: float = 1.0, instruction: str = "",
                served: Sequence[str] = (), features: Mapping[str, Any] | None = None, t: int | None = None,
                learn: bool | None = None) -> str:
        """Append one episode to E. ``steps``: (key, outcome) or (key, outcome, args) or (key, outcome, args,
        step features). ``learn``: False marks a frozen probe episode, True a learning one, None leaves the flag
        out of the trace (a legacy trace). Returns its evidence id; step i has evidence id ``<id>:<i>``."""
        self.n += 1
        if t is None:
            t = self.t
        self.t = t + 1
        epid = f"ep{self.n:04d}"
        ev = f"{self.env}:{epid}"
        rows = []
        for i, s in enumerate(steps):
            key, outcome = s[0], s[1]
            args = s[2] if len(s) > 2 and s[2] else {}
            rows.append({"step": i, "id": f"{ev}:{i}", "key": key, "action": key, "args": args,
                         "ok": not str(outcome).startswith("err"), "status": outcome,
                         **({"features": s[3]} if len(s) > 3 and s[3] else {})})
        trace = {"episode": epid, "evidence_id": ev, "t": t, "scope": scope, "instruction": instruction,
                 "feedback": {"score": score, "success": score >= 1.0, "id": f"{ev}:feedback"},
                 "knowledge": {"package": {"catalog_ids": list(served)}, "pulls": []},
                 "features": dict(features or {}), "wm": {"steps": rows}}
        if learn is not None:
            trace["learn"] = bool(learn)
        (self.root / "episodes" / f"{epid}.json").write_text(json.dumps(trace, sort_keys=True))
        self._pending.append(Entry(
            id=f"e-{epid}", kind="episode", status="confirmed", scope=Scope(paths=[scope] if scope else []),
            brief=f"Episode {epid}: {instruction[:120] or 'synthetic'} -> score={score:.2f}", first_seen_t=t,
            derived_from=[f"{ev}:feedback", ev], payload_type="swm2.episode/1",
            payload={"evidence_id": ev, "feedback": {"score": score}}, meta={"score": score, "reward": score, "t": t}))
        return ev

    # ------------------------------------------------------------------------------------------ knowledge
    def entry(self, id: str, brief: str, *, kind: str = "fact", scope: str | Scope = "shop", status: str = "hypothesis",
              evidence: Sequence[str] = (), against: Sequence[str] = (), claim: Any = None, t: int | None = None,
              **fields: Any) -> Entry:
        meta = dict(fields.pop("meta", {}) or {})
        if claim is not None:
            meta["claim"] = {"key": claim[0], "outcome": claim[1]} if isinstance(claim, (tuple, list)) else claim
        e = Entry(id=id, kind=kind, brief=brief, status=status,
                  scope=scope if isinstance(scope, Scope) else Scope(paths=[scope] if scope else []),
                  evidence_for=list(evidence), evidence_against=list(against), derived_from=list(evidence),
                  first_seen_t=self.t if t is None else t, meta=meta, **fields)
        self._pending.append(e)
        return e

    def flush(self, message: str = "synthetic stream") -> None:
        if not self._pending:
            return
        saved = self.repo.config.get("write_policy")
        self.repo.config["write_policy"] = "off"  # fixtures, not learner writes (cf. swm2.core.fixtures)
        try:
            with self.repo.transaction(message, t=self.t, author="fixture:stream") as tx:
                for e in self._pending:
                    tx.put(e)
        finally:
            if saved is None:
                self.repo.config.pop("write_policy", None)
            else:
                self.repo.config["write_policy"] = saved
        self._pending = []

    # ------------------------------------------------------------------------------------------ consolidation
    def evidence(self) -> EvidenceStore:
        return EvidenceStore.from_system(self.root)

    def run(self, cfg: ConsolidationConfig | None = None, **kw: Any) -> dict[str, Any]:
        self.flush()
        return consolidate(self.repo, self.evidence(), t=self.t, cfg=cfg,
                           report_dir=self.root / "consolidation", **kw)

    def get(self, entry_id: str) -> Entry:
        return self.repo.view.get(entry_id)
