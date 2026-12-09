"""Persistent symbolic world model (SWM) store.

Three parts, following the NeoCognition description (map / business knowledge / programmatic skills), each
item carrying provenance so every change is inspectable:

* ``MapEntry``   -- what one environment action (tool / UI control) does: argument formats, return shape,
                    observed effects, error modes with causes, preconditions, data-flow dependencies.
* ``Rule``       -- a typed piece of knowledge (policy, fact, convention, judging criterion, causal
                    hypothesis, exception) with scope, evidence for/against, confidence and status.
* ``Skill``      -- an executable procedure (Python source in a restricted dialect, see ``skills.py``)
                    with signature, pre/postconditions, run statistics and status.

All mutations go through :meth:`SWM.apply` which records an entry in ``changelog`` (what changed, when, from
which episode, why, with the before/after value), bumps ``version`` and never deletes history: retired
items keep their record with ``status='retired'`` and a ``superseded_by`` pointer.
"""
from __future__ import annotations

import copy
import dataclasses
import datetime as _dt
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

RULE_KINDS = ("policy", "fact", "convention", "judging", "causal", "exception", "procedure")
RULE_STATUS = ("hypothesis", "supported", "refuted", "retired")
SKILL_STATUS = ("candidate", "validated", "deprecated")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


@dataclasses.dataclass
class MapEntry:
    action: str
    summary: str = ""
    args: dict[str, str] = dataclasses.field(default_factory=dict)  # arg -> observed format / valid values
    returns: str = ""
    effects: list[str] = dataclasses.field(default_factory=list)
    errors: list[dict[str, str]] = dataclasses.field(default_factory=list)  # {pattern, cause, fix}
    preconditions: list[str] = dataclasses.field(default_factory=list)
    depends_on: list[str] = dataclasses.field(default_factory=list)  # e.g. "get_order.order_id -> order_id"
    n_calls: int = 0
    n_errors: int = 0
    evidence: list[str] = dataclasses.field(default_factory=list)
    updated: str = dataclasses.field(default_factory=_now)


@dataclasses.dataclass
class Rule:
    id: str
    kind: str
    statement: str
    when: str = ""  # scope / condition in words (or a predicate expression)
    then: str = ""  # required action / consequence
    tags: list[str] = dataclasses.field(default_factory=list)
    evidence_for: list[str] = dataclasses.field(default_factory=list)
    evidence_against: list[str] = dataclasses.field(default_factory=list)
    confidence: float = 0.5
    status: str = "hypothesis"
    version: int = 1
    created: str = dataclasses.field(default_factory=_now)
    updated: str = dataclasses.field(default_factory=_now)
    supersedes: list[str] = dataclasses.field(default_factory=list)
    superseded_by: str | None = None
    source_model: str = ""
    domain: str = ""  # scope for multi-domain / retention experiments ("" = global)
    valid_from: str = ""  # environment time the rule is known to hold from (for changing mechanisms)

    def text(self) -> str:
        parts = [self.statement]
        if self.when:
            parts.append(f"WHEN {self.when}")
        if self.then:
            parts.append(f"THEN {self.then}")
        return " | ".join(parts)


@dataclasses.dataclass
class Skill:
    name: str
    signature: str
    doc: str
    code: str
    params: dict[str, str] = dataclasses.field(default_factory=dict)  # param -> description/type
    preconditions: list[str] = dataclasses.field(default_factory=list)
    postconditions: list[str] = dataclasses.field(default_factory=list)
    uses: list[str] = dataclasses.field(default_factory=list)  # actions / skills called
    status: str = "candidate"
    n_runs: int = 0
    n_ok: int = 0
    n_fail: int = 0
    last_error: str = ""
    version: int = 1
    created_from: list[str] = dataclasses.field(default_factory=list)
    created: str = dataclasses.field(default_factory=_now)
    updated: str = dataclasses.field(default_factory=_now)
    source_model: str = ""
    domain: str = ""


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(s: str) -> list[str]:
    return _TOKEN_RE.findall(s.lower())


def approx_tokens(s: str) -> int:
    return max(1, len(s) // 4)


class SWM:
    """In-memory SWM with JSON persistence, versioned changes and lexical retrieval."""

    def __init__(self) -> None:
        self.map: dict[str, MapEntry] = {}
        self.rules: dict[str, Rule] = {}
        self.skills: dict[str, Skill] = {}
        self.version = 0
        self.episodes_seen: list[str] = []
        self.changelog: list[dict[str, Any]] = []
        self.meta: dict[str, Any] = {"builders": {}}
        self._rule_counter = 0

    # ------------------------------------------------------------------ mutation
    def apply(self, op: str, kind: str, item_id: str, new: Any, *, episode: str, reason: str, model: str = "") -> None:
        """op in {add, update, retire}; kind in {map, rule, skill}."""
        table = {"map": self.map, "rule": self.rules, "skill": self.skills}[kind]
        before = dataclasses.asdict(table[item_id]) if item_id in table else None
        if op == "retire":
            if item_id not in table:
                return
            obj = table[item_id]
            if kind == "rule":
                obj.status = "retired"
            elif kind == "skill":
                obj.status = "deprecated"
            obj.updated = _now()
        else:
            new.updated = _now()
            table[item_id] = new
        self.version += 1
        after = dataclasses.asdict(table[item_id]) if item_id in table else None
        self.changelog.append(
            {
                "v": self.version,
                "ts": _now(),
                "episode": episode,
                "op": op,
                "kind": kind,
                "id": item_id,
                "reason": reason,
                "model": model,
                "before": before,
                "after": after,
            }
        )
        if model:
            self.meta["builders"][model] = self.meta["builders"].get(model, 0) + 1

    def new_rule_id(self) -> str:
        self._rule_counter += 1
        while f"R{self._rule_counter:04d}" in self.rules:
            self._rule_counter += 1
        return f"R{self._rule_counter:04d}"

    # ------------------------------------------------------------------ queries
    def active_rules(self, domain: str | None = None) -> list[Rule]:
        out = [r for r in self.rules.values() if r.status not in ("retired", "refuted")]
        if domain is not None:
            out = [r for r in out if r.domain in ("", domain)]
        return out

    def active_skills(self, domain: str | None = None) -> list[Skill]:
        out = [s for s in self.skills.values() if s.status != "deprecated"]
        if domain is not None:
            out = [s for s in out if s.domain in ("", domain)]
        return out

    def retrieve_rules(self, query: str, k: int = 12, domain: str | None = None) -> list[Rule]:
        """BM25 over rule text + tags; ties broken by confidence. Global rules with no tags are always
        candidates. Deterministic and LLM-free so retrieval cost is ~0."""
        rules = self.active_rules(domain)
        if len(rules) <= k:
            return sorted(rules, key=lambda r: (-r.confidence, r.id))
        docs = [tokenize(r.text() + " " + " ".join(r.tags)) for r in rules]
        q = tokenize(query)
        n = len(docs)
        avgdl = sum(len(d) for d in docs) / max(1, n)
        df = Counter(t for d in docs for t in set(d))
        scores = []
        for r, d in zip(rules, docs):
            tf = Counter(d)
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(d) / avgdl))
            scores.append((s + 0.5 * r.confidence, r))
        scores.sort(key=lambda x: (-x[0], x[1].id))
        return [r for _, r in scores[:k]]

    # ------------------------------------------------------------------ size / compression metrics
    def size_stats(self) -> dict[str, Any]:
        rules = self.active_rules()
        skills = self.active_skills()
        return {
            "version": self.version,
            "episodes": len(self.episodes_seen),
            "map_entries": len(self.map),
            "rules_active": len(rules),
            "rules_total": len(self.rules),
            "rules_supported": sum(r.status == "supported" for r in rules),
            "skills_active": len(skills),
            "skills_validated": sum(s.status == "validated" for s in skills),
            "skills_total": len(self.skills),
            "map_tokens": sum(approx_tokens(json.dumps(dataclasses.asdict(m))) for m in self.map.values()),
            "rule_tokens": sum(approx_tokens(r.text()) for r in rules),
            "skill_tokens": sum(approx_tokens(s.code) for s in skills),
            "changes": len(self.changelog),
        }

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "episodes_seen": self.episodes_seen,
            "meta": self.meta,
            "rule_counter": self._rule_counter,
            "map": {k: dataclasses.asdict(v) for k, v in self.map.items()},
            "rules": {k: dataclasses.asdict(v) for k, v in self.rules.items()},
            "skills": {k: dataclasses.asdict(v) for k, v in self.skills.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SWM":
        s = cls()
        s.version = d.get("version", 0)
        s.episodes_seen = list(d.get("episodes_seen", []))
        s.meta = d.get("meta", {"builders": {}})
        s._rule_counter = d.get("rule_counter", 0)
        s.map = {k: MapEntry(**v) for k, v in d.get("map", {}).items()}
        s.rules = {k: Rule(**v) for k, v in d.get("rules", {}).items()}
        s.skills = {k: Skill(**v) for k, v in d.get("skills", {}).items()}
        return s

    def save(self, directory: Path, snapshot: bool = True) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "swm.json").write_text(json.dumps(self.to_dict(), indent=1))
        with (directory / "changelog.jsonl").open("a") as f:
            for c in self.changelog:
                f.write(json.dumps(c) + "\n")
        self.changelog = []  # flushed
        if snapshot:
            snap = directory / "snapshots"
            snap.mkdir(exist_ok=True)
            (snap / f"swm_v{self.version:05d}_ep{len(self.episodes_seen):04d}.json").write_text(
                json.dumps(self.to_dict())
            )
        return directory / "swm.json"

    @classmethod
    def load(cls, directory: Path) -> "SWM":
        return cls.from_dict(json.loads((Path(directory) / "swm.json").read_text()))

    def copy(self) -> "SWM":
        c = SWM.from_dict(copy.deepcopy(self.to_dict()))
        return c
