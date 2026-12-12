"""Layer E: the append-only evidence a consolidation run reads and never writes.

E is what the system observed: one ``EpisodeRecord`` per finished episode (tick, scope, instruction, score, the entry
ids that were served to the executor) holding its ``Observation`` s (one per environment action: action key,
arguments, outcome class). It is loaded from the per-episode trace files ``<root>/episodes/ep*.json`` that
``SWMv2.run_task`` writes (``EvidenceStore.from_system``), or built from plain dicts (``from_records``).

``EvidenceStore`` has no mutating method and consolidation holds no file handle on the trace files: nothing in this
package can rewrite evidence. ``source_digest`` hashes the trace files so a caller can check that.

Observable conditions (``features``) of an observation, the only things a rule may be conditioned on:
  * ``scope``              the episode's scope path (handled as a path: sub-scopes are candidate conditions);
  * ``arg.<name>``         a scalar argument of the action (short strings, numbers, booleans);
  * ``state:<family>``     derived per episode: ``<outcome>`` when *every* action of that key family in the episode
                           ended with the same error outcome (``err...``) and at least two different action keys
                           of the family were tried (one failing action alone says nothing about its family) -- a
                           family-wide failure, e.g. an unavailable service; else ``ok``;
  * ``outcome:<key>``      derived per episode: the outcome classes that action key showed in the episode (a probe);
  * anything the trace lists under ``features`` (episode level) or a step's ``features`` (step level).
The episode id is never a condition (it has one episode per value and would "explain" anything).

Learning vs frozen episodes. An episode run with ``learn=False`` (a frozen probe: the system was measured, not
taught) is evidence of what the environment does, so it may CONTRADICT an entry, lower its confidence and put it in
quarantine -- but it may never PROMOTE one (a probe run must not change what the system believes it has learned).
``EpisodeRecord.learn`` carries the flag; ``EvidenceStore.may_promote(episode)`` is the one question the engine
asks. The flag is read from the trace (``"learn"``), else from the experience pipeline's raw record of the episode
(``<root>/experience/raw/*.json``, which marks ``learn: false``); a legacy trace with neither is ASSUMED to be a
learning episode and counted in ``learn_summary()["assumed"]`` (reported by every run).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from swm2.knowledge.schema import Scope, is_within, norm_path

FAMILY_PREFIX = "fam:"
_SCALAR_MAX = 40


def family_of(key: str) -> str:
    """Key family: the service part of ``<method>_<service>/<route>`` (``get_slack/api/x`` -> ``slack``); a key
    without that shape is its own family."""
    head = str(key).split("/", 1)[0]
    return head.split("_", 1)[1] if "_" in head and "/" in str(key) else head


def key_matches(pattern: str, key: str) -> bool:
    """``pattern``: an exact action key, ``fam:<family>``, or a template with ``{x}`` segments."""
    if pattern.startswith(FAMILY_PREFIX):
        return family_of(key) == pattern[len(FAMILY_PREFIX):]
    if "{" in pattern:
        rx = "^" + re.sub(r"\\\{[^/]*?\\\}", "[^/]+", re.escape(pattern)) + "$"
        return re.match(rx, key) is not None
    return pattern == key


@dataclasses.dataclass(frozen=True)
class Observation:
    id: str  # evidence id, <env>:<episode>:<step>
    episode: str  # evidence id of its episode, <env>:<episode>
    t: int
    scope: str
    key: str
    outcome: str  # outcome class: "ok", "err:...", or any value class the trace gives
    ok: bool
    features: tuple[tuple[str, str], ...] = ()

    def feature(self, name: str) -> str | None:
        for k, v in self.features:
            if k == name:
                return v
        return None


@dataclasses.dataclass
class EpisodeRecord:
    id: str
    t: int
    scope: str = ""
    score: float | None = None
    instruction: str = ""
    served: list[str] = dataclasses.field(default_factory=list)
    observations: list[Observation] = dataclasses.field(default_factory=list)
    features: dict[str, list[str]] = dataclasses.field(default_factory=dict)  # multi-valued, incl. derived ones
    learn: bool = True  # False: a frozen / probe episode -- may contradict, never promote
    learn_assumed: bool = False  # the source did not record the flag (legacy trace): learn=True is an assumption

    def keys_in_order(self, ok_only: bool = True) -> list[str]:
        return [o.key for o in self.observations if o.ok or not ok_only]


def _scalar_features(args: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    if isinstance(args, Mapping):
        for k, v in args.items():
            if isinstance(v, bool) or isinstance(v, (int, float)):
                out[f"arg.{k}".lower()] = str(v).lower()
            elif isinstance(v, str) and 0 < len(v) <= _SCALAR_MAX and "\n" not in v:
                out[f"arg.{k}".lower()] = v.strip().lower()
    return out


class EvidenceStore:
    """Read-only index over E. Episodes are ordered by (t, id)."""

    def __init__(self, episodes: Iterable[EpisodeRecord], source: str = "", source_digest: str = ""):
        eps = sorted(episodes, key=lambda e: (e.t, e.id))
        self._episodes: dict[str, EpisodeRecord] = {e.id: e for e in eps}
        self._obs: dict[str, Observation] = {}
        self._by_key: dict[str, list[Observation]] = {}
        self.source = source
        self.source_digest = source_digest
        for e in eps:
            self._derive(e)
            for o in e.observations:
                self._obs[o.id] = o
                self._by_key.setdefault(o.key, []).append(o)

    # ------------------------------------------------------------------------------------------ construction
    @staticmethod
    def _derive(e: EpisodeRecord) -> None:
        fam: dict[str, set[str]] = {}
        fam_keys: dict[str, set[str]] = {}
        per_key: dict[str, set[str]] = {}
        for o in e.observations:
            fam.setdefault(family_of(o.key), set()).add(o.outcome)
            fam_keys.setdefault(family_of(o.key), set()).add(o.key)
            per_key.setdefault(o.key, set()).add(o.outcome)
        f = {k: list(v) for k, v in e.features.items() if not k.startswith(("state:", "outcome:"))}
        for name, outs in fam.items():
            only = next(iter(outs)) if len(outs) == 1 and len(fam_keys[name]) >= 2 else ""
            f[f"state:{name}".lower()] = [only] if only.startswith("err") else ["ok"]
        for key, outs in per_key.items():
            f[f"outcome:{key}".lower()] = sorted(outs)
        e.features = dict(sorted(f.items()))

    @classmethod
    def from_records(cls, records: Sequence[Mapping[str, Any]], source: str = "records") -> "EvidenceStore":
        """Each record: {"id", "t", "scope", "score", "instruction", "served": [...], "features": {...},
        "learn": bool (absent: assumed True and recorded as an assumption),
        "steps": [{"key", "outcome" | "ok", "args", "features", "id"?}]}."""
        eps = []
        for r in records:
            eid = str(r["id"])
            t = int(r.get("t") or 0)
            scope = norm_path(r.get("scope") or "")
            obs = []
            for n, s in enumerate(r.get("steps") or []):
                outcome = str(s.get("outcome") or ("ok" if s.get("ok", True) else "err")).lower()
                ok = bool(s["ok"]) if s.get("ok") is not None else not outcome.startswith("err")
                feats = {**_scalar_features(s.get("args")),
                         **{str(k).lower(): str(v).lower() for k, v in (s.get("features") or {}).items()}}
                obs.append(Observation(id=str(s.get("id") or f"{eid}:{n}"), episode=eid, t=t, scope=scope,
                                       key=str(s["key"]), outcome=outcome, ok=ok, features=tuple(sorted(feats.items()))))
            feats_e = {str(k).lower(): [str(x).lower() for x in (v if isinstance(v, (list, tuple)) else [v])]
                       for k, v in (r.get("features") or {}).items()}
            sc = r.get("score")
            eps.append(EpisodeRecord(id=eid, t=t, scope=scope, score=float(sc) if sc is not None else None,
                                     instruction=str(r.get("instruction") or ""), served=list(r.get("served") or []),
                                     observations=obs, features=feats_e,
                                     learn=r.get("learn") is not False, learn_assumed=r.get("learn") is None))
        return cls(eps, source=source)

    @classmethod
    def from_system(cls, root: str | Path) -> "EvidenceStore":
        """Load ``<root>/episodes/*.json`` (the traces of ``SWMv2.run_task``; unreadable files are skipped). The
        learn flag of an episode whose trace does not record it is taken from ``<root>/experience/raw`` (read
        only; not part of ``source_digest``)."""
        d = Path(root) / "episodes"
        recs: list[dict[str, Any]] = []
        h = hashlib.sha256()
        flags = _raw_learn_flags(Path(root) / "experience" / "raw")
        for p in sorted(d.glob("*.json")) if d.is_dir() else []:
            raw = p.read_bytes()
            h.update(p.name.encode() + b"\0" + hashlib.sha256(raw).hexdigest().encode() + b"\n")
            try:
                rec = record_from_trace(json.loads(raw))
            except (ValueError, KeyError, TypeError):
                continue
            if rec.get("learn") is None and rec["id"] in flags:
                rec["learn"] = flags[rec["id"]]
            recs.append(rec)
        st = cls.from_records(recs, source=str(d))
        st.source_digest = h.hexdigest()
        return st

    # ------------------------------------------------------------------------------------------ reads
    def __len__(self) -> int:
        return len(self._episodes)

    def episodes(self) -> list[EpisodeRecord]:
        return list(self._episodes.values())

    # -- learning vs frozen episodes (see the module docstring) --
    def may_promote(self, eid: str) -> bool:
        """May this episode count as support when an entry is promoted? Only a loaded LEARNING episode may."""
        r = self._episodes.get(eid)
        return r is not None and r.learn

    def may_contradict(self, eid: str) -> bool:
        """May this episode count against an entry? Every loaded episode may, frozen ones included."""
        return eid in self._episodes

    def frozen_episodes(self) -> list[str]:
        return [e.id for e in self._episodes.values() if not e.learn]

    def learn_summary(self) -> dict[str, int]:
        eps = list(self._episodes.values())
        return {"learning": sum(1 for e in eps if e.learn), "frozen": sum(1 for e in eps if not e.learn),
                "assumed": sum(1 for e in eps if e.learn_assumed)}

    def episode(self, eid: str) -> EpisodeRecord | None:
        return self._episodes.get(eid)

    def observation(self, oid: str) -> Observation | None:
        return self._obs.get(oid)

    def keys(self) -> list[str]:
        return sorted(self._by_key)

    def episode_of(self, evidence_id: str) -> str | None:
        """The episode an evidence id belongs to, or None when E has no such record."""
        evidence_id = str(evidence_id)
        if evidence_id in self._episodes:
            return evidence_id
        o = self._obs.get(evidence_id)
        if o is not None:
            return o.episode
        head = evidence_id.rsplit(":", 1)[0]
        return head if head in self._episodes else None

    def resolves(self, evidence_id: str) -> bool:
        return self.episode_of(evidence_id) is not None

    def matching(self, pattern: str) -> list[Observation]:
        if not pattern.startswith(FAMILY_PREFIX) and "{" not in pattern:
            return list(self._by_key.get(pattern, ()))
        return [o for k in sorted(self._by_key) if key_matches(pattern, k) for o in self._by_key[k]]

    def applies(self, scope: Scope, ep: EpisodeRecord, obs: Observation | None = None,
                ignore: Iterable[str] = ()) -> bool:
        """Does an entry scope cover this episode (and observation)? Paths/excludes against the episode scope;
        ``where`` / ``where_not`` against the observable features (a feature E does not have never excludes)."""
        if any(is_within(ep.scope, x) for x in scope.excludes):
            return False
        if scope.paths and not any(is_within(ep.scope, p) for p in scope.paths):
            return False
        skip = set(ignore)
        feats = dict(ep.features)
        if obs is not None:
            for k, v in obs.features:
                feats[k] = [v]
        for k, allowed in scope.where.items():
            if k in skip or k not in feats:
                continue
            if not set(feats[k]) & set(allowed):
                return False
        for k, banned in scope.where_not.items():
            if k in skip or k not in feats:
                continue
            if set(feats[k]) & set(banned):
                return False
        return True


def _raw_learn_flags(d: Path) -> dict[str, bool]:
    """episode evidence id -> learn flag, from the experience pipeline's raw records (``learn: false`` marks a
    frozen run; a record without the key is a learning run)."""
    out: dict[str, bool] = {}
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            raw = json.loads(p.read_bytes())
        except (ValueError, OSError):
            continue
        if isinstance(raw, dict) and raw.get("episode_id"):
            out[str(raw["episode_id"])] = raw.get("learn") is not False
    return out


def record_from_trace(trace: Mapping[str, Any]) -> dict[str, Any]:
    """One episode trace -> an ``EvidenceStore.from_records`` record (``learn``: None when the trace does not
    record the flag)."""
    ev = str(trace.get("evidence_id") or trace.get("episode"))
    steps = []
    wm_steps = (trace.get("wm") or {}).get("steps") or []
    if wm_steps:
        for s in wm_steps:
            ok = bool(s.get("ok"))
            status = s.get("status") or (s.get("outcome") or {}).get("status")
            steps.append({"id": s.get("id") or f"{ev}:{s.get('step')}", "key": s.get("key") or s.get("action"),
                          "ok": ok, "outcome": str(status) if status else ("ok" if ok else "err"),
                          "args": s.get("args"), "features": s.get("features")})
    else:
        for n, x in enumerate(trace.get("transitions") or []):
            ok = bool(x.get("ok"))
            steps.append({"id": f"{ev}:{x.get('step', n)}", "key": x.get("key") or x.get("action"), "ok": ok,
                          "outcome": str(x.get("outcome") or ("ok" if ok else "err")), "args": x.get("args"),
                          "features": x.get("features")})
    kn = trace.get("knowledge") or {}
    served = list((kn.get("package") or {}).get("catalog_ids") or [])
    for pull in kn.get("pulls") or []:
        a = ((pull.get("args") or {}).get("args") or {})
        if (pull.get("args") or {}).get("name") in ("read", "memory") and a.get("id"):
            served.append(str(a["id"]))
        served += re.findall(r"^\[([A-Za-z0-9][A-Za-z0-9_.-]*)\]", str(pull.get("result") or ""), flags=re.M)
    fb = trace.get("feedback") or {}
    score = fb.get("score", fb.get("reward"))
    learn = trace.get("learn")
    return {"id": ev, "t": int(trace.get("t") or 0), "scope": trace.get("scope") or "", "score": score,
            "learn": bool(learn) if isinstance(learn, bool) else None,
            "instruction": trace.get("instruction") or "", "served": list(dict.fromkeys(served)),
            "features": trace.get("features") or {}, "steps": [s for s in steps if s["key"]]}
