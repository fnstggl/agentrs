"""The consolidation run: one pass over a working copy of the repository state, every replacement behind the
regression gate, the result staged as one transaction by ``api.consolidate``.

Order of a run (``Engine.run``):
  1. evidence handed in by the caller (world-model refutations) is added as contradicting evidence;
  2. duplicates -> one representation (lexical signature groups and equal explicit claims; vetoed when the cited
     behaviour differs);
  3. structured experiences: equal signatures merged, parents proposed for shared sub-patterns (children kept);
  4. every claim is evaluated against E and each conflict decided (``model.diagnose``): versioned, narrowed with an
     exception, conditioned, confidence only, refuted;
  5. remaining pairs of contradictory entries (same claim key or same wording with other numbers, overlapping scope,
     condition and time) -> versioned by evidence time, or quarantined;
  6. generalizations proposed from clusters of entries, fitted and validated on disjoint episodes of E;
  7. evidence accounting, confidence, promotion H->A, demotion A->H, quarantine, restore;
  8. dependents of changed entries flagged for revalidation; learning targets; briefings.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any, Callable, Iterable, Mapping, Sequence

from swm2.knowledge.consolidate import find_near_duplicates, find_value_conflicts
from swm2.knowledge.hygiene import EpisodeIndex, claim_signature, identifier_tokens, jaccard, policy_of, promotion_check
from swm2.knowledge.schema import (BRIEF_MAX_CHARS, ID_MAX_CHARS, KIND_PREFIX, DriftEvent, Entry, Scope,
                                   common_ancestor, is_within, slugify, union)
from swm2.knowledge.view import KnowledgeView

from .evidence import FAMILY_PREFIX, EvidenceStore, key_matches
from .model import (ABS_PAYLOAD, CLAIM_KINDS, LEVELS, Claim, ClaimEval, ConsolidationConfig, Decision, claims_of,
                    confidence, demote, diagnose, evaluate, find_change_point, find_condition, in_window, is_abstraction, is_experience,
                    layer_of, log_op, own_feature, promote, quarantine, restore, scopes_overlap, sw, sw_peek)
from .retention import Probe, build_probes, check

Proposer = Callable[[dict[str, Any]], Mapping[str, Any] | None]
DIAG_KINDS = ("fact", "rule", "mechanism", "procedure", "example")


def _sha(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _scope(sc: Scope, **kw: Any) -> Scope:
    d = {"paths": list(sc.paths), "excludes": list(sc.excludes), "when": sc.when, "not_when": sc.not_when,
         "where": dict(sc.where), "where_not": dict(sc.where_not)}
    d.update(kw)
    if d["paths"]:
        d["excludes"] = [x for x in d["excludes"] if any(is_within(x, p) and x != p for p in d["paths"])]
    return Scope(**d)


def _scope_key(e: Entry) -> tuple:
    return (tuple(sorted(e.scope.paths)), tuple(sorted(e.scope.excludes)),
            tuple(sorted((k, tuple(v)) for k, v in e.scope.where.items())),
            tuple(sorted((k, tuple(v)) for k, v in e.scope.where_not.items())))


def _lcs(a: Sequence[str], b: Sequence[str]) -> list[tuple[int, int]]:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if a[i] == b[j] else max(dp[i + 1][j], dp[i][j + 1])
    out, i, j = [], 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            out.append((i, j))
            i, j = i + 1, j + 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def _is_subseq(small: Sequence[str], big: Sequence[str]) -> bool:
    it = iter(big)
    return all(any(x == y for y in it) for x in small)


class Engine:
    def __init__(self, view: KnowledgeView, E: EvidenceStore, cfg: ConsolidationConfig, *, t: int | None, run: str,
                 proposer: Proposer | None = None, extra_against: Mapping[str, Sequence[str]] | None = None):
        self.base, self.E, self.cfg, self.t, self.run_id = view, E, cfg, t, run
        self.proposer = proposer
        self.extra_against = dict(extra_against or {})
        self.W: dict[str, Entry] = {e.id: e for e in view.entries()}
        self.policy = policy_of(view)
        self.index = EpisodeIndex(view, self.policy)
        self.ops: list[dict[str, Any]] = []
        self.touched: dict[str, str] = {}  # entry id -> the operation that changed what it says or where it holds
        self.created: set[str] = set()
        self.targets: list[dict[str, Any]] = []
        self.contradictions: list[dict[str, Any]] = []
        self.abstractions: list[dict[str, Any]] = []
        self.briefings: dict[str, str] = {}
        self._view: KnowledgeView | None = None
        self._claims: dict[str, list[Claim]] = {}
        self._min_eps = max(cfg.promote_min_episodes, self.policy.min_support_episodes)
        self.probes, self.probe_stats = build_probes(E, view, cfg, self.claims, self.policy.full_score)

    # ------------------------------------------------------------------------------------------ state
    def view(self) -> KnowledgeView:
        if self._view is None:
            self._view = KnowledgeView(self.W, self.base.briefings(), self.base.config)
        return self._view

    def claims(self, e: Entry) -> list[Claim]:
        got = self._claims.get(e.id)
        if got is None:
            got = claims_of(e, self.E)
            self._claims[e.id] = got
        return got

    def apply(self, changes: Mapping[str, Entry]) -> None:
        for i, e in changes.items():
            if i not in self.W:
                self.created.add(i)
            self.W[i] = e
            self._claims.pop(i, None)
        self._view = None

    def live(self, kinds: Sequence[str] = DIAG_KINDS) -> list[Entry]:
        return [e for i, e in sorted(self.W.items()) if e.kind in kinds and e.status != "retired"]

    def op(self, name: str, **info: Any) -> dict[str, Any]:
        rec = {"op": name, **info}
        self.ops.append(rec)
        return rec

    def new_id(self, kind: str, hint: str, fixed: str | None = None) -> str:
        base = (fixed or f"{KIND_PREFIX.get(kind, 'k')}-{slugify(hint, 60)}")[:ID_MAX_CHARS - 4].rstrip("-.")
        cand, n = base, 2
        while cand in self.W:
            cand, n = f"{base}-{n}", n + 1
        return cand

    def clean_brief(self, text: str) -> str:
        s = " ".join(str(text).split())
        for tok, _ in identifier_tokens(s, self.index.local_ids()):
            s = s.replace(tok, "<id>")
        if len(s) > BRIEF_MAX_CHARS:
            s = s[:BRIEF_MAX_CHARS - 3].rstrip() + "..."
        return s.strip() or "entry"

    def word(self, draft: dict[str, Any]) -> str:
        """Wording of a new abstraction: the deterministic draft, or the proposer's wording of it. The proposer
        sees the draft (claim, conditions, member briefs) and may return {"brief": ...}; it decides nothing."""
        brief = draft["brief"]
        if self.proposer is not None:
            try:
                got = self.proposer(copy.deepcopy(draft)) or {}
            except Exception:  # noqa: BLE001 -- a proposer failure never changes a decision
                got = {}
            if isinstance(got.get("brief"), str) and got["brief"].strip():
                brief = got["brief"]
        return self.clean_brief(brief)

    def ep_t(self, ep: str) -> int | None:
        r = self.E.episode(ep)
        if r is not None:
            return r.t
        info = self.index.by_key.get(ep)
        if info is not None:
            m = (self.base.peek(info.entry_id).meta or {}) if self.base.peek(info.entry_id) else {}
            if isinstance(m.get("t"), int):
                return m["t"]
            return self.base.peek(info.entry_id).first_seen_t if self.base.peek(info.entry_id) else None
        return None

    def cited(self, ids: Iterable[str]) -> tuple[list[str], list[str]]:
        """(distinct real episodes, evidence ids that resolve to no logged episode)."""
        eps, bad = [], []
        for x in ids:
            ep = self.E.episode_of(x)
            if ep is None:
                k = self.index.episode_of(x)
                ep = k if k in self.index.by_key else None
            if ep is None:
                bad.append(x)
            elif ep not in eps:
                eps.append(ep)
        return eps, bad

    def spread(self, ev: ClaimEval, eps: Sequence[str]) -> list[str]:
        return [ev.obs[e] for e in eps if e in ev.obs][: self.cfg.max_evidence_ids]

    # ------------------------------------------------------------------------------------------ regression gate
    def gate(self, changes: Mapping[str, Entry], members: Iterable[str]) -> list[dict[str, Any]]:
        """Probes that the candidate ``changes`` would lose (empty: the replacement may be activated)."""
        if self.cfg.off("retention_gate"):
            return []
        mem = set(members)
        cur = self.view()
        affected = [p for p in self.probes if p.need in mem or cur.resolve(p.need) in mem]
        if not affected:
            return []
        before = {(x["episode"], x["need"]) for x in check(cur, affected, self.cfg)["lost"]}
        trial = KnowledgeView({**self.W, **changes}, self.base.briefings(), self.base.config)
        return [x for x in check(trial, affected, self.cfg)["lost"] if (x["episode"], x["need"]) not in before]

    # ------------------------------------------------------------------------------------------ 1. handed-in evidence
    def step_extra_against(self) -> None:
        for i, ev in sorted(self.extra_against.items()):
            e = self.W.get(i)
            if e is None or e.status == "retired" or not ev:
                continue
            new = union(e.evidence_against, ev)
            if new != e.evidence_against:
                e2 = e.copy()
                e2.evidence_against = new
                self.apply({i: e2})
                self.op("contradicting_evidence", id=i, evidence=list(ev), reason="world-model hypothesis refuted")

    # ------------------------------------------------------------------------------------------ 2. duplicates
    def behaviour_differs(self, a: Entry, b: Entry) -> str:
        """Why two similar-looking entries are not the same knowledge ('' when nothing says so): their claims give
        one action different outcomes, or both have claims and share no action (nor action family) at all."""
        if self.cfg.off("behaviour_veto"):
            return ""
        ca, cb = self.claims(a), self.claims(b)
        if not ca or not cb:
            return ""
        shared = False
        for x in ca:
            for y in cb:
                if x.key == y.key:
                    shared = True
                    if not (x.allows(y.outcome) or y.allows(x.outcome)):
                        return f"{x.key}: {x.outcome!r} vs {y.outcome!r}"
        if not shared:
            fa = {(c.key if c.key.startswith(FAMILY_PREFIX) else c.key.split("/")[0], c.outcome) for c in ca}
            fb = {(c.key if c.key.startswith(FAMILY_PREFIX) else c.key.split("/")[0], c.outcome) for c in cb}
            if not fa & fb:
                return "no common action: " + ", ".join(sorted(c.key for c in ca)[:2]) + " vs " \
                    + ", ".join(sorted(c.key for c in cb)[:2])
        return ""

    def same_subject(self, a: Entry, b: Entry, ca: Claim, cb: Claim) -> bool:
        """May two entries be compared through their claims on one action? Yes when both claims are explicit; a
        derived claim only says the entry *cites* that action, so the wordings must also be about the same thing
        (claim-signature Jaccard >= 0.5, the write path's "ask the learner" threshold)."""
        if ca.explicit and cb.explicit:
            return True
        return jaccard(claim_signature(a)[0], claim_signature(b)[0]) >= 0.5

    def _absorb(self, keep: Entry, other: Entry) -> None:
        keep.derived_from = union(keep.derived_from, other.derived_from)
        keep.evidence_for = union(keep.evidence_for, other.evidence_for)
        keep.evidence_against = union(keep.evidence_against, other.evidence_against)
        keep.tags = union(keep.tags, other.tags)
        ts = [x for x in (keep.first_seen_t, other.first_seen_t) if x is not None]
        keep.first_seen_t = min(ts) if ts else None
        ts = [x for x in (keep.last_confirmed_t, other.last_confirmed_t) if x is not None]
        keep.last_confirmed_t = max(ts) if ts else None
        keep.add_link("merged_from", other.id)

    def _retire_into(self, e: Entry, into: str, reason: str) -> None:
        e.status = "retired"
        e.superseded_by = into
        if self.t is not None and e.valid_to_t is None:
            e.valid_to_t = max(self.t, e.valid_from_t) if e.valid_from_t is not None else self.t
        sw(e)["layer"] = "history"
        sw(e)["history"] = {"reason": reason, "run": self.run_id, "into": into}
        log_op(e, self.run_id, "supersede", reason, into=into)

    def step_dedup(self) -> None:
        if self.cfg.off("dedup"):
            return
        groups: list[tuple[list[str], str]] = []
        for g in find_near_duplicates(self.view(), threshold=self.cfg.dedup_threshold, method="signature"):
            groups.append((list(g.ids), "same wording (claim signature)"))
        by_claim: dict[tuple, list[str]] = {}
        for e in self.live(("fact", "rule", "mechanism")):
            ex = [c for c in self.claims(e) if c.explicit]
            if len(ex) == 1 and not is_abstraction(e):
                by_claim.setdefault((ex[0].key, ex[0].outcome, ex[0].alts, _scope_key(e)), []).append(e.id)
        groups += [(ids, "same explicit claim and scope") for _, ids in sorted(by_claim.items()) if len(ids) > 1]
        rank = {"confirmed": 0, "hypothesis": 1, "contradicted": 2}
        for ids, why in groups:
            live = [self.W[i] for i in ids if self.W[i].status != "retired" and not is_experience(self.W[i])]
            if len(live) < 2:
                continue
            live.sort(key=lambda e: (rank.get(e.status, 3), -len(self.cited(e.evidence_for)[0]),
                                     e.first_seen_t if e.first_seen_t is not None else 10 ** 12, e.id))
            keep = live[0].copy()
            changes: dict[str, Entry] = {}
            merged, vetoed = [], []
            for o in live[1:]:
                why_not = self.behaviour_differs(keep, o)
                if why_not:
                    vetoed.append({"id": o.id, "why": why_not})
                    continue
                if o.valid_to_t is not None and keep.valid_from_t is not None and o.valid_to_t <= keep.valid_from_t:
                    continue
                o2 = o.copy()
                self._absorb(keep, o2)
                self._retire_into(o2, keep.id, "duplicate: " + why)
                changes[o2.id] = o2
                merged.append(o2.id)
            if vetoed:
                self.op("merge_vetoed", keep=keep.id, vetoed=vetoed, reason="behaviour_differs")
            if not merged:
                continue
            sw(keep)["built_from"] = union(sw(keep).get("built_from") or [], merged)
            changes[keep.id] = keep
            lost = self.gate(changes, merged)
            if lost:
                self.op("merge_blocked", keep=keep.id, ids=merged, reason="retention_regression", lost=lost[:5])
                continue
            self.apply(changes)
            self.op("deduplicate", keep=keep.id, ids=merged, reason=why)

    # ------------------------------------------------------------------------------------------ 3. experiences
    @staticmethod
    def _pattern(e: Entry) -> list[dict[str, Any]]:
        return [p for p in (e.payload or {}).get("pattern") or [] if isinstance(p, dict) and p.get("key")]

    def _level(self, e: Entry) -> int:
        lv = sw_peek(e).get("level")
        if isinstance(lv, dict) and isinstance(lv.get("index"), int):
            return lv["index"]
        return 1 if (is_experience(e) or e.payload_type == ABS_PAYLOAD) else 0

    def step_experiences(self) -> None:
        xs = [e for e in self.live(("example",)) if is_experience(e)]
        by_sig: dict[str, list[Entry]] = {}
        for e in xs:
            by_sig.setdefault(str(e.payload.get("signature") or e.id), []).append(e)
        for sig, group in sorted(by_sig.items()):
            if len(group) < 2 or self.cfg.off("dedup"):
                continue
            group.sort(key=lambda e: (-int(e.payload.get("support") or 0), e.id))
            keep = group[0].copy()
            changes = {}
            for o in group[1:]:
                o2 = o.copy()
                have = {s.get("episode") for s in keep.payload.get("sources") or []}
                keep.payload.setdefault("sources", []).extend(
                    copy.deepcopy(s) for s in o2.payload.get("sources") or [] if s.get("episode") not in have)
                self._absorb(keep, o2)
                self._retire_into(o2, keep.id, "duplicate: same pattern signature")
                changes[o2.id] = o2
            keep.payload["support"] = len({s.get("episode") for s in keep.payload.get("sources") or []})
            sw(keep)["built_from"] = union(sw(keep).get("built_from") or [], sorted(changes))
            changes[keep.id] = keep
            if self.gate(changes, [i for i in changes if i != keep.id]):
                self.op("merge_blocked", keep=keep.id, ids=sorted(changes), reason="retention_regression")
                continue
            self.apply(changes)
            self.op("merge_experiences", keep=keep.id, ids=sorted(i for i in changes if i != keep.id),
                    reason="equal pattern signature", support=keep.payload["support"])
        if self.cfg.off("experience_parent"):
            return
        for level in (1, 2):
            items = [e for e in self.live(("example",))
                     if (is_experience(e) or e.payload_type == ABS_PAYLOAD) and self._level(e) == level
                     and (e.payload or {}).get("polarity", "positive") == "positive" and len(self._pattern(e)) >= 2]
            common: dict[tuple[str, ...], set[str]] = {}
            for n, a in enumerate(items):
                ka = [p["key"] for p in self._pattern(a)]
                for b in items[n + 1:]:
                    kb = [p["key"] for p in self._pattern(b)]
                    pairs = _lcs(ka, kb)
                    if len(pairs) < self.cfg.min_common_steps or len(pairs) < 0.5 * min(len(ka), len(kb)):
                        if len(set(ka) & set(kb)) >= 0.5 * min(len(set(ka)), len(set(kb))):  # same actions, other order
                            self.abstractions.append({"type": "procedure_parent", "members": [a.id, b.id],
                                                      "outcome": "rejected", "reason": "no_common_sub_pattern",
                                                      "common_steps": len(pairs)})
                        continue
                    bad = [(i, j) for i, j in pairs
                           if {self._pattern(a)[i].get("role"), self._pattern(b)[j].get("role")} == {"fails", "works"}]
                    if bad:
                        self.abstractions.append({"type": "procedure_parent", "members": [a.id, b.id],
                                                  "outcome": "rejected", "reason": "behaviour_differs"})
                        continue
                    common.setdefault(tuple(ka[i] for i, _ in pairs), set()).update((a.id, b.id))
            taken: set[str] = set()
            for seq in sorted(common, key=lambda s: (-len(s), s)):
                members = sorted(i for i in common[seq] if i not in taken)
                if len(members) < 2:
                    continue
                taken.update(members)
                self._experience_parent(level, seq, [self.W[i] for i in members])

    def _experience_parent(self, level: int, seq: tuple[str, ...], kids: list[Entry]) -> None:
        env = str((kids[0].payload or {}).get("env") or "")
        pid = f"x-abs-{_sha('abs', level + 1, env, seq)[:16]}"
        steps, variables = [], []
        for n, key in enumerate(seq):
            argsets = []
            for k in kids:
                pat = self._pattern(k)
                pos = [i for i, _ in _lcs([p["key"] for p in pat], list(seq))]
                argsets.append(pat[pos[n]].get("args") if n < len(pos) and isinstance(pat[pos[n]].get("args"), dict) else {})
            args: dict[str, Any] = {}
            for name in sorted({a for s in argsets for a in s}):
                vals = [json.dumps(s.get(name), sort_keys=True, default=str) for s in argsets]
                if len(set(vals)) == 1:
                    args[name] = argsets[0].get(name)
                else:
                    slot = f"<var_{len(variables) + 1}>"
                    variables.append({"slot": slot, "step": n, "arg": name, "values": sorted(set(vals))[:12]})
                    args[name] = slot
            steps.append({"key": key, "args": args})
        sources: dict[str, dict[str, Any]] = {}
        for k in kids:
            for s in (k.payload or {}).get("sources") or []:
                if s.get("episode"):
                    sources.setdefault(str(s["episode"]), {"episode": s["episode"], "t": s.get("t"), "via": k.id})
        fit = set(sources)
        hold, violate = [], []
        for ep in self.E.episodes():
            ok_keys = ep.keys_in_order(True)
            if _is_subseq(seq, ok_keys):
                hold.append(ep.id)
            elif _is_subseq(seq, ep.keys_in_order(False)):
                violate.append(ep.id)
        val_hold = [e for e in hold if e not in fit]
        val_bad = [e for e in violate if e not in fit]
        support = sorted(fit | set(hold))
        n_val = len(val_hold) + len(val_bad)
        acc = len(val_hold) / n_val if n_val else None
        if n_val < self.cfg.min_validation_episodes:
            verdict, why = "held", "insufficient_validation"
        elif acc is not None and acc < self.cfg.validation_hold:
            verdict, why = "rejected", "validation_failed"
        else:
            verdict, why = "validated", "validation_holds"
        rec = {"type": "procedure_parent", "id": pid, "level": LEVELS[min(level + 1, 3)], "members": [k.id for k in kids],
               "common_steps": list(seq), "variables": len(variables), "outcome": verdict, "reason": why,
               "validation": {"held_out_hold": len(val_hold), "held_out_violated": len(val_bad), "fit": len(fit)}}
        self.abstractions.append(rec)
        if verdict == "rejected":
            self.op("abstraction_rejected", id=pid, members=rec["members"], reason=why)
            return
        prev = self.W.get(pid)
        if prev is not None and prev.status == "retired":
            return
        lv = min(level + 1, 3)
        draft = {"kind": "procedure_parent", "level": LEVELS[lv], "steps": list(seq),
                 "variables": [v["arg"] for v in variables], "members": [k.brief for k in kids],
                 "brief": (f"{LEVELS[lv].replace('_', ' ').capitalize()}: " + " -> ".join(seq)
                           + (f" (varies: {', '.join(sorted({v['arg'] for v in variables}))})" if variables else ""))}
        scope_path = common_ancestor(p for k in kids for p in (k.scope.paths or [""]))
        p = (prev.copy() if prev is not None else
             Entry(id=pid, kind="example", brief=self.word(draft), status="hypothesis",
                   scope=Scope(paths=[scope_path] if scope_path else [], where={"experience": [pid[6:18]]}),
                   tags=["experience", "abstraction"], owner="consolidation", payload_type=ABS_PAYLOAD,
                   first_seen_t=self.t))
        p.payload = {"version": "1", "env": env, "polarity": "positive", "level": lv, "level_name": LEVELS[lv],
                     "pattern": steps, "variables": variables, "children": [k.id for k in kids],
                     "sources": [sources[e] for e in sorted(sources)], "support": len(support)}
        p.body = "Common steps of: " + "; ".join(f"[{k.id}] {k.brief}" for k in kids)
        if not self.cfg.off("provenance"):
            p.evidence_for = union(p.evidence_for, support[: self.cfg.max_evidence_ids])
            p.derived_from = union(p.derived_from, support[: self.cfg.max_evidence_ids])
            sw(p)["built_from"] = [k.id for k in kids]
        p.links["children"] = [k.id for k in kids]
        m = sw(p)
        m["level"] = {"index": lv, "name": LEVELS[lv]}
        m["abstraction"] = {"type": "procedure_parent", "validation": {**rec["validation"], "passed": verdict == "validated",
                                                                    "reason": why}}
        changes = {pid: p}
        for k in kids:
            k2 = k.copy()
            k2.add_link("parent", pid)
            sw(k2)["level"] = {"index": level, "name": LEVELS[level]}
            changes[k2.id] = k2
        if prev is not None and all(json.dumps(changes[i].to_dict(), sort_keys=True, default=str)
                                    == json.dumps(self.W[i].to_dict(), sort_keys=True, default=str) for i in changes):
            return
        self.apply(changes)
        self.op("abstraction_proposed", id=pid, level=LEVELS[lv], members=rec["members"], reason=why,
                children_kept=True)

    # ------------------------------------------------------------------------------------------ 4. claims against E
    def _record_decision(self, e: Entry, claim: Claim, d: Decision) -> None:
        m = sw(e)
        row = {"claim": claim.as_dict(), **d.as_dict()}
        row.pop("evidence", None)
        row["evidence"] = d.evidence[:6]
        old = [x for x in (m.get("decisions") or []) if {k: v for k, v in x.items() if k not in ("run", "evidence")}
               != {k: v for k, v in row.items() if k != "evidence"}]
        m["decisions"] = (old + [{**row, "run": self.run_id}])[-8:]

    def _opposing(self, e: Entry, claim: Claim, alt: str, *, inside: str | None = None,
                  where: Mapping[str, list[str]] | None = None) -> Entry | None:
        """A live entry that already states ``claim.key -> alt`` where ``e`` fails."""
        best = None
        for o in self.live():
            if o.id == e.id or is_abstraction(o) and sw_peek(o)["abstraction"].get("type") == "varies":
                continue
            if not any(c.key == claim.key and c.outcome == alt and self.same_subject(e, o, claim, c)
                       for c in self.claims(o)):
                continue
            if inside is not None and not any(is_within(p, inside) or is_within(inside, p)
                                              for p in (o.scope.paths or [""])):
                continue
            if inside is None and where is None and not scopes_overlap(_no_window(e), _no_window(o)):
                continue
            if best is None or (o.first_seen_t or 0, o.id) > (best.first_seen_t or 0, best.id):
                best = o
        return best

    def _child(self, e: Entry, claim: Claim, alt: str, scope: Scope, evidence: list[str], what: str) -> Entry:
        key = claim.key
        draft = {"kind": "exception", "claim": {"key": key, "outcome": alt}, "condition": what, "general": e.brief,
                 "brief": f"Exception ({what}): {key} gives {alt}; elsewhere: {e.brief}"}
        kind = e.kind if e.kind in ("fact", "rule") else "fact"
        c = Entry(id=self.new_id(kind, f"{e.id[2:40]}-exc-{what}"), kind=kind,
                  brief=self.word(draft), status="hypothesis", scope=scope, first_seen_t=self.t,
                  body=f"Exception to [{e.id}], found by consolidation run {self.run_id}: where {what}, the observed "
                       f"outcome of {key} is {alt}, not {claim.outcome}.")
        sw(c)["claim"] = {"key": key, "outcome": alt}
        sw(c)["abstraction"] = {"type": "exception", "of": e.id, "condition": what}
        sw(c)["level"] = {"index": 0, "name": LEVELS[0]}
        if not self.cfg.off("provenance"):
            c.evidence_for = evidence[: self.cfg.max_evidence_ids]
            c.derived_from = evidence[: self.cfg.max_evidence_ids]
            sw(c)["built_from"] = [e.id]
        c.links["parent"] = [e.id]
        return c

    def _apply_condition(self, e: Entry, claim: Claim, ev: ClaimEval, d: Decision, allow_positive: bool = True) -> None:
        f, bad = d.feature, list(d.values)
        e2 = e.copy()
        positive = allow_positive and bool(d.hold_values) and len(d.hold_values) <= len(bad)
        if f == "scope":
            e2.scope = _scope(e2.scope, paths=list(d.hold_values)) if positive else \
                _scope(e2.scope, excludes=union(e2.scope.excludes, bad))
        elif positive:
            e2.scope = _scope(e2.scope, where={**e2.scope.where, f: list(d.hold_values)})
        else:
            e2.scope = _scope(e2.scope, where_not={**e2.scope.where_not, f: union(e2.scope.where_not.get(f, []), bad)})
        self._record_decision(e2, claim, d)
        log_op(e2, self.run_id, "narrow" if positive else "add_exception", d.kind, feature=f, values=bad)
        changes = {e2.id: e2}
        kids = []
        if not f.startswith("state:"):
            for v in bad:
                alt = d.alt_by_value.get(v, d.alt)
                opp = self._opposing(e, claim, alt, inside=v) if f == "scope" else self._opposing(e, claim, alt, where={f: [v]})
                if opp is not None:
                    narrower = f == "scope" and all(is_within(p, v) for p in (opp.scope.paths or [""])) \
                        or f != "scope" and set(opp.scope.where.get(f, [])) == {v}
                    if narrower and not positive:
                        o2 = changes.get(opp.id, opp).copy()
                        o2.add_link("parent", e2.id)
                        changes[o2.id] = o2
                        e2.add_link("exceptions", o2.id)
                        kids.append(o2.id)
                    continue
                eps = [x for x in ev.violate if ev.alt.get(x) == alt and (
                    (f == "scope" and is_within(self.E.episode(x).scope, v)) or
                    (f != "scope" and (v in self.E.episode(x).features.get(f, [])
                                       or (self.E.observation(ev.obs[x]) is not None
                                           and self.E.observation(ev.obs[x]).feature(f) == v))))]
                sc = Scope(paths=[v]) if f == "scope" else _scope(e.scope, where={**e.scope.where, f: [v]})
                c = self._child(e, claim, alt, sc, [ev.obs[x] for x in eps], f"{f} = {v}" if f != "scope" else f"in {v}")
                while c.id in changes:
                    c.id = c.id + "-x"
                changes[c.id] = c
                if not positive:
                    e2.add_link("exceptions", c.id)
                else:
                    c.links.pop("parent", None)
                    c.add_link("related", e2.id)
                kids.append(c.id)
        self.apply(changes)
        self.touched[e.id] = d.kind
        self.contradictions.append({"entry": e.id, "key": claim.key, "decision": d.kind, "resolution": "scoped",
                                    "feature": f, "values": bad, "exceptions": kids, "reason": d.reason})
        self.op("specialize", id=e.id, decision=d.kind, feature=f, values=bad,
                mode="narrowed_to_where_it_holds" if positive else "exception", exceptions=kids, reason=d.reason)

    def _apply_change(self, e: Entry, claim: Claim, ev: ClaimEval, d: Decision) -> None:
        t_star = int(d.t_change)
        new = self._opposing(e, claim, d.alt)
        made = new is None
        if made:
            draft = {"kind": "new_version", "claim": {"key": claim.key, "outcome": d.alt}, "previous": e.brief,
                     "since_t": t_star, "brief": f"{claim.key} gives {d.alt} (changed; before: {e.brief})"}
            new = Entry(id=self.new_id(e.kind, "", fixed=f"{e.id[:80]}-v{t_star}"), kind=e.kind, brief=self.word(draft),
                        status="hypothesis", scope=_scope(e.scope), first_seen_t=t_star,
                        body=f"Version of [{e.id}] valid from t={t_star} (consolidation run {self.run_id}): {d.reason}.")
            sw(new)["claim"] = {"key": claim.key, "outcome": d.alt}
            sw(new)["abstraction"] = {"type": "version", "of": e.id}
            if e.payload is not None:
                new.payload, new.payload_type, new.owner = copy.deepcopy(e.payload), e.payload_type, e.owner
        else:
            new = new.copy()
        if not self.cfg.off("provenance"):
            new.evidence_for = union(new.evidence_for, d.evidence)
            new.derived_from = union(new.derived_from, d.evidence)
            sw(new)["built_from"] = union(sw(new).get("built_from") or [], [e.id])
        if new.valid_from_t is None or new.valid_from_t > t_star:
            new.valid_from_t = t_star
        if new.first_seen_t is not None and new.first_seen_t > t_star:
            new.first_seen_t = t_star
        new.add_link("supersedes", e.id)
        new.drift = list(new.drift) + [DriftEvent(t=t_star, before=e.id, after=new.id, evidence=d.evidence[:6],
                                                  note="environment_changed")]
        old = e.copy()
        old.status = "retired"
        old.superseded_by = new.id
        old.valid_to_t = max(t_star, old.valid_from_t) if old.valid_from_t is not None else t_star
        if old.valid_from_t is None:  # the closed version's window starts at its earliest supporting evidence
            ts = [self.E.episode(x).t for x in ev.hold] + ([old.first_seen_t] if old.first_seen_t is not None else [])
            old.valid_from_t = min(ts + [t_star])
        sw(old)["layer"] = "history"
        sw(old)["history"] = {"reason": "environment_changed", "t_change": t_star, "run": self.run_id, "into": new.id}
        self._record_decision(old, claim, d)
        log_op(old, self.run_id, "close_version", "environment_changed", t=t_star, into=new.id)
        changes = {old.id: old, new.id: new}
        lost = self.gate(changes, [old.id])
        if lost:
            self.op("version_blocked", id=e.id, reason="retention_regression", lost=lost[:5])
            return
        self.apply(changes)
        self.touched[e.id] = "environment_changed"
        self.contradictions.append({"entry": e.id, "key": claim.key, "decision": d.kind, "resolution": "versioned",
                                    "t_change": t_star, "new_version": new.id, "created": made, "reason": d.reason})
        self.op("new_version", old=e.id, new=new.id, t_change=t_star, created=made, reason=d.reason)

    @staticmethod
    def is_conditional(e: Entry, claim: Claim) -> bool:
        """Is this claim of the entry already marked as holding in some episodes only?"""
        return any(c.get("key") == claim.key and c.get("value") == claim.outcome
                   for c in sw_peek(e).get("conditional") or [])

    def _apply_latent(self, e: Entry, claim: Claim, ev: ClaimEval, d: Decision, write_where: bool = True) -> None:
        """The claim holds in some episodes and not in others, and nothing observable says which. The entry is
        marked conditional on the probe (``meta.swm3.conditional``: the action's own outcome); an entry with this
        single claim also gets the machine-checkable ``where`` constraint. (An entry with several claims does
        not: its clauses may come from different episodes and a conjunction of their probes would be wrong.)"""
        f = own_feature(claim)
        e2 = e.copy()
        if write_where:
            e2.scope = _scope(e2.scope, where={**e2.scope.where, f: [claim.outcome]})
        sw(e2)["conditional"] = (list(sw(e2).get("conditional") or [])
                                 + [{"key": claim.key, "feature": f, "value": claim.outcome}])[-12:]
        self._record_decision(e2, claim, d)
        log_op(e2, self.run_id, "condition", d.kind, feature=f)
        vid = f"f-varies-{slugify(claim.key, 60)}"
        outs = sorted({claim.outcome, *d.values})
        v = self.W.get(vid)
        if v is None or v.status == "retired" and not v.superseded_by and not sw_peek(v).get("quarantine"):
            draft = {"kind": "varies", "claim": {"key": claim.key, "outcomes": outs}, "members": [e.brief],
                     "brief": ("The outcome of " + (f"{claim.key[len(FAMILY_PREFIX):]} service actions"
                                                      if claim.key.startswith(FAMILY_PREFIX) else claim.key)
                               + f" varies by episode between {' and '.join(o[:60] for o in outs)}; no observable "
                               "condition identified yet -- probe before relying on either outcome")}
            v = Entry(id=vid if v is None else self.new_id("fact", "", fixed=vid), kind="fact", brief=self.word(draft),
                      status="hypothesis", scope=Scope(paths=list(e.scope.paths)), first_seen_t=self.t)
            sw(v)["abstraction"] = {"type": "varies", "key": claim.key}
        else:
            v = v.copy()
            old = sw(v).get("claim") or {}
            outs = sorted(set(outs) | {old.get("outcome", outs[0]), *(old.get("alts") or [])})
            if v.scope.paths and not all(any(is_within(p, q) for q in v.scope.paths) for p in (e.scope.paths or [""])):
                anc = common_ancestor(list(v.scope.paths) + list(e.scope.paths or [""]))
                v.scope = Scope(paths=[anc] if anc else [])
        sw(v)["claim"] = {"key": claim.key, "outcome": outs[0], "alts": outs[1:]}
        if not self.cfg.off("provenance"):
            ids = self.spread(ev, ev.hold[:4] + ev.violate[:4])
            v.evidence_for = union(v.evidence_for, ids)[:40]
            v.derived_from = union(v.derived_from, ids)[:40]
            sw(v)["built_from"] = union(sw(v).get("built_from") or [], [e.id])
        v.add_link("children", e.id)
        e2.add_link("parent", v.id)
        self.apply({e2.id: e2, v.id: v})
        self.touched[e.id] = d.kind
        self.contradictions.append({"entry": e.id, "key": claim.key, "decision": d.kind,
                                    "resolution": "scoped" if write_where else "marked_conditional",
                                    "feature": f, "values": [claim.outcome], "varies_entry": v.id, "reason": d.reason})
        self.op("condition_on_probe", id=e.id, feature=f, value=claim.outcome, varies_entry=v.id, reason=d.reason,
                machine_scoped=write_where)
        self.targets.append({"type": "find_condition", "priority": min(1.0, 0.6 + 0.05 * ev.n), "entries": [e.id, v.id],
                             "key": claim.key, "condition": f"{f} in {outs}",
                             "ask": (f"find what distinguishes the episodes where {claim.key} gives {outs[0]} from those "
                                     f"where it gives {' / '.join(outs[1:])} (holds in {len(ev.hold)}, differs in "
                                     f"{len(ev.violate)}): record an observable present before the call")})

    def _retire_varies(self, key: str) -> None:
        """The "outcome varies by episode" entry of ``key`` goes when no entry is conditioned on that action any more."""
        v = self.W.get(f"f-varies-{slugify(key, 60)}")
        if v is None or v.status == "retired":
            return
        if any(c.get("key") == key for o in self.live() for c in sw_peek(o).get("conditional") or []):
            return
        v2 = v.copy()
        v2.status = "retired"
        if self.t is not None and v2.valid_to_t is None:
            v2.valid_to_t = max(self.t, v2.valid_from_t) if v2.valid_from_t is not None else self.t
        sw(v2)["layer"] = "history"
        sw(v2)["history"] = {"reason": "explained_by_environment_change", "run": self.run_id}
        log_op(v2, self.run_id, "retire", "explained_by_environment_change")
        self.apply({v2.id: v2})
        self.op("retire_varies", id=v2.id, reason="the variation is explained by an environment change")

    def step_diagnose(self) -> None:
        for i in [e.id for e in self.live()]:
            e = self.W[i]
            if e.status == "retired" or is_experience(e) or e.payload_type == ABS_PAYLOAD:
                continue
            # every clause is judged against the entry as it stood before this run: the clauses of one entry may
            # rest on different episodes, so a condition added for one must not cut the evidence of another
            base_scope = e.scope
            evals = [(c, evaluate(self.E, c, base_scope, entry=e)) for c in self.claims(e)]
            single = len(evals) == 1
            for claim, ev in evals:
                e = self.W[i]
                if e.status == "retired":
                    break
                if self.is_conditional(e, claim):
                    # a mark "holds in some episodes only" is not final: once the evidence shows a change point,
                    # it was the environment that changed -- lift the mark and handle the change
                    own = own_feature(claim)
                    ev = evaluate(self.E, claim, base_scope, entry=e, ignore_where=[own])
                    ch = None if self.cfg.off("drift") or not single else (
                        find_change_point(self.E, ev, self.cfg) or find_change_point(self.E, ev, self.cfg, flip=True))
                    if ch is None:
                        continue
                    e2 = e.copy()
                    e2.scope = _scope(e2.scope, where={k: v for k, v in e2.scope.where.items() if k != own})
                    sw(e2)["conditional"] = [c for c in sw(e2).get("conditional") or [] if c.get("key") != claim.key]
                    log_op(e2, self.run_id, "lift_condition", "change_point_found", feature=own)
                    self.apply({i: e2})
                    self.op("lift_condition", id=i, feature=own, reason="a change point now explains the variation: " + ch.reason)
                    e, base_scope = self.W[i], e2.scope
                    self._retire_varies(claim.key)
                if not ev.violate:
                    continue
                d = diagnose(self.E, claim, base_scope, ev, self.cfg)
                if not claim.explicit and len(ev.violate) < 2:
                    # a derived claim is a coarse reading of free text: one violated episode does not contradict it
                    self.op("unverified_reading", id=i, key=claim.key, decision=d.kind, evidence=d.evidence[:2],
                            reason="one violated episode against a claim derived from cited evidence: not counted")
                    continue
                if d.kind == "refuted" and not claim.explicit and len(ev.hold) > (1 - self.cfg.purity) * ev.n:
                    # free text read through its evidence: seen in more than an outlier's share of the relevant
                    # episodes, so it is something that holds in some episodes -- conditional, not refuted
                    d = Decision("episode_specific", f"holds in {len(ev.hold)} of {ev.n} relevant episodes (derived "
                                 "claim): true in some episodes only", alt=d.alt or "", evidence=d.evidence,
                                 values=sorted(set(ev.alt.values())))
                if d.kind in ("environment_changed", "valid_since") and not single:
                    d = Decision("clause_outdated", f"one of {len(evals)} clauses: " + d.reason, evidence=d.evidence)
                if d.kind == "environment_changed":
                    self._apply_change(e, claim, ev, d)
                elif d.kind == "valid_since":
                    if e.valid_from_t is None or e.valid_from_t < d.t_change:
                        e2 = e.copy()
                        e2.valid_from_t = int(d.t_change)
                        self._record_decision(e2, claim, d)
                        self.apply({i: e2})
                        self.op("set_valid_from", id=i, t=d.t_change, reason=d.reason)
                elif d.kind in ("overgeneralized", "missing_condition"):
                    self._apply_condition(e, claim, ev, d, allow_positive=single)
                elif d.kind in ("latent_condition", "episode_specific"):
                    self._apply_latent(e, claim, ev, d, write_where=single)
                else:
                    e2 = e.copy()
                    e2.evidence_against = union(e2.evidence_against, d.evidence[:6])
                    self._record_decision(e2, claim, d)
                    if d.kind == "refuted" and e2.status in ("hypothesis", "confirmed"):
                        demote(e2, self.run_id, "refuted_by_evidence: " + d.reason, status="contradicted")
                        self.touched[i] = "refuted"
                    if d.kind == "single_conflict":
                        sw(e2)["unresolved"] = {"type": "single_conflict", "key": claim.key, "evidence": d.evidence[:4]}
                    if json.dumps(e2.to_dict(), sort_keys=True, default=str) != json.dumps(e.to_dict(), sort_keys=True,
                                                                                         default=str):
                        self.apply({i: e2})
                    self.contradictions.append({"entry": i, "key": claim.key, "decision": d.kind,
                                                "resolution": {"unreliable_observation": "confidence_only",
                                                               "refuted": "refuted", "possible_change": "confidence_only",
                                                               "clause_outdated": "confidence_only"}.get(d.kind, "unresolved"),
                                                "reason": d.reason})
                    self.op("evidence_conflict", id=i, decision=d.kind, reason=d.reason, evidence=d.evidence[:4])
                    if d.kind not in ("unreliable_observation",):
                        cond = "; ".join(f"{k} in {v}" for k, v in e.scope.where.items())
                        self.targets.append({"type": "retest", "priority": 0.8 if d.kind == "single_conflict" else 0.5,
                                             "entries": [i], "key": claim.key,
                                             "condition": f"scope {e.scope.label()}" + (f"; {cond}" if cond else ""),
                                             "ask": (f"re-test operation {claim.key} under scope {e.scope.label()}"
                                                     + (f" with {cond}" if cond else "")
                                                     + f": expected {claim.outcome}, observed otherwise ({d.reason})")})

    # ------------------------------------------------------------------------------------------ 5. pairs
    def _support_ts(self, e: Entry) -> list[int]:
        eps, _ = self.cited(e.evidence_for)
        return sorted(t for t in (self.ep_t(x) for x in eps) if t is not None)

    def _quick_conf(self, e: Entry) -> float:
        return self.account(e)["confidence"]

    def step_pairs(self) -> None:
        if self.cfg.off("pair_conflicts"):
            return
        pairs: list[tuple[str, str, str]] = []
        by_key: dict[str, list[tuple[str, Claim]]] = {}
        for e in self.live():
            if is_experience(e) or e.payload_type == ABS_PAYLOAD:
                continue
            for c in self.claims(e):
                if not self.is_conditional(e, c):
                    by_key.setdefault(c.key, []).append((e.id, c))
        for key, rows in sorted(by_key.items()):
            for n, (a, ca) in enumerate(rows):
                for b, cb in rows[n + 1:]:
                    if a != b and not (ca.allows(cb.outcome) or cb.allows(ca.outcome)) \
                            and self.same_subject(self.W[a], self.W[b], ca, cb):
                        pairs.append((a, b, f"{key}: {ca.outcome!r} vs {cb.outcome!r}"))
        for a, b, sim in find_value_conflicts(self.view(), threshold=self.cfg.dedup_threshold, method="signature"):
            if not self.claims(self.W[a]) and not self.claims(self.W[b]):
                pairs.append((a, b, f"same wording, different values (similarity {sim:.2f})"))
        seen = set()
        for a, b, why in pairs:
            ea, eb = self.W[a], self.W[b]
            if (a, b) in seen or ea.status == "retired" or eb.status == "retired" or not scopes_overlap(ea, eb):
                continue
            seen.add((a, b))
            ta, tb = self._support_ts(ea), self._support_ts(eb)
            old = new = None
            if ta and tb and not self.cfg.off("drift"):
                if min(tb) > max(ta) and len(set(self.cited(eb.evidence_for)[0])) >= self.cfg.drift_min_run:
                    old, new = ea, eb
                elif min(ta) > max(tb) and len(set(self.cited(ea.evidence_for)[0])) >= self.cfg.drift_min_run:
                    old, new = eb, ea
            if old is not None:
                t_star = min(self._support_ts(new))
                o2, n2 = old.copy(), new.copy()
                o2.status, o2.superseded_by = "retired", n2.id
                o2.valid_to_t = max(t_star, o2.valid_from_t) if o2.valid_from_t is not None else t_star
                sw(o2)["layer"] = "history"
                sw(o2)["history"] = {"reason": "environment_changed", "t_change": t_star, "run": self.run_id, "into": n2.id}
                log_op(o2, self.run_id, "close_version", "later evidence consistently differs", t=t_star)
                if n2.valid_from_t is None:
                    n2.valid_from_t = t_star
                n2.add_link("supersedes", o2.id)
                n2.drift = list(n2.drift) + [DriftEvent(t=t_star, before=o2.id, after=n2.id, note="environment_changed")]
                sw(n2)["built_from"] = union(sw(n2).get("built_from") or [], [o2.id])
                changes = {o2.id: o2, n2.id: n2}
                if not self.gate(changes, [o2.id]):
                    self.apply(changes)
                    self.touched[o2.id] = "environment_changed"
                    self.contradictions.append({"entries": [a, b], "decision": "environment_changed",
                                                "resolution": "versioned", "t_change": t_star, "new_version": n2.id,
                                                "reason": f"{why}; all support of {n2.id} is later than all of {o2.id}"})
                    self.op("new_version", old=o2.id, new=n2.id, t_change=t_star, created=False, reason=why)
                    continue
            if self.cfg.off("quarantine"):
                continue
            ca, cb = self._quick_conf(ea), self._quick_conf(eb)
            losers = [eb] if ca - cb >= self.cfg.conflict_margin else [ea] if cb - ca >= self.cfg.conflict_margin else [ea, eb]
            changes = {}
            for x in losers:
                x2 = x.copy()
                other = b if x.id == a else a
                quarantine(x2, self.run_id, "unresolved_contradiction" if len(losers) == 2 else "contradicted_by_stronger",
                           self.t, conflict_with=[other], detail=why)
                changes[x2.id] = x2
                self.touched[x.id] = "quarantined"
            self.apply(changes)
            self.contradictions.append({"entries": [a, b], "decision": "unresolved" if len(losers) == 2 else "weaker_side",
                                        "resolution": "quarantined", "quarantined": [x.id for x in losers],
                                        "confidence": {a: ca, b: cb}, "reason": why})
            self.op("quarantine", ids=[x.id for x in losers], reason="contradiction: " + why)
            self.targets.append({"type": "retest", "priority": 0.9, "entries": [a, b], "key": why.split(":")[0],
                                 "condition": f"scope {ea.scope.label()}",
                                 "ask": f"re-test under scope {ea.scope.label()} which holds: [{a}] {ea.brief[:80]} "
                                        f"or [{b}] {eb.brief[:80]}"})

    # ------------------------------------------------------------------------------------------ 6. generalization
    def step_generalize(self) -> None:
        if self.cfg.off("generalize"):
            return
        cands: dict[tuple[str, str], list[Entry]] = {}
        for e in self.live(("fact", "rule", "mechanism")):
            if is_abstraction(e) and sw_peek(e)["abstraction"].get("type") in ("generalization", "varies"):
                continue
            cs = self.claims(e)
            if len(cs) != 1 or cs[0].alts or cs[0].key.startswith(FAMILY_PREFIX) or not e.scope.paths \
                    or e.valid_to_t is not None:
                continue
            cands.setdefault((cs[0].key, cs[0].outcome), []).append(e)
        groups: dict[tuple[str, str], list[Entry]] = {}
        for (key, out), ents in cands.items():  # exact keys, then keys that differ in exactly one path segment
            if len({tuple(e.scope.paths) for e in ents}) >= 2:
                groups[(key, out)] = ents
            segs = key.split("/")
            for n in range(1, len(segs)):
                tpl = "/".join(segs[:n] + ["{x}"] + segs[n + 1:])
                groups.setdefault((tpl, out), [])
                groups[(tpl, out)] += ents
        for (tpl, out), ents in sorted(groups.items()):
            ents = sorted({e.id: self.W[e.id] for e in ents if self.W[e.id].status != "retired"}.values(),
                          key=lambda e: e.id)
            if len(ents) < 2:
                continue
            keys = {self.claims(e)[0].key for e in ents}
            if len(ents) < 2 or ("{x}" in tpl and len(keys) < 2):
                continue
            explicit = all(self.claims(e)[0].explicit for e in ents)
            if not explicit:  # free-text members must also say the same thing
                sigs = [claim_signature(e)[0] for e in ents]
                if min(jaccard(sigs[0], s) for s in sigs[1:]) < self.cfg.merge_threshold:
                    continue
            parent_scope = common_ancestor(p for e in ents for p in e.scope.paths)
            if not parent_scope or ("{x}" not in tpl and all(e.scope.paths == [parent_scope] for e in ents)):
                continue
            self._generalize(tpl, out, parent_scope, ents, explicit)

    def _generalize(self, tpl: str, out: str, parent_scope: str, ents: list[Entry], explicit: bool) -> None:
        cfg = self.cfg
        gid = f"r-gen-{_sha('gen', tpl, out, parent_scope)[:14]}"
        claim = Claim(tpl, out, True)
        scope = Scope(paths=[parent_scope])
        ev = evaluate(self.E, claim, scope)
        order = ev.hold + ev.violate
        order.sort(key=lambda x: (self.E.episode(x).t, x))
        # held-out split: the len/val_every episodes with the smallest hash of their id (deterministic, and not
        # aligned with any period of the stream the way "every third episode" would be)
        chosen = set(sorted(order, key=lambda x: _sha("split", x))[: len(order) // cfg.val_every])
        val = [x for x in order if x in chosen]
        fit = [x for x in order if x not in chosen]
        rec: dict[str, Any] = {"type": "generalization", "id": gid, "claim": claim.as_dict(), "scope": parent_scope,
                               "members": [e.id for e in ents], "fit_episodes": len(fit), "validation_episodes": len(val)}
        self.abstractions.append(rec)
        fit_bad = [x for x in fit if x in ev.violate]
        fit_ok = [x for x in fit if x in ev.hold]
        cond = None
        if fit_bad:
            cond = find_condition(self.E, claim, scope, ev, fit_ok, fit_bad, cfg) \
                if len(fit_bad) >= cfg.condition_min_episodes else None
        exc_scopes = list(cond.values) if cond is not None and cond.feature == "scope" else []
        exc_where = {cond.feature: list(cond.values)} if cond is not None and cond.feature != "scope" else {}
        g_scope = Scope(paths=[parent_scope], excludes=exc_scopes, where_not=exc_where)
        ev2 = evaluate(self.E, claim, g_scope)
        unexplained = [x for x in fit if x in ev2.violate]
        if len(unexplained) > int((1 - cfg.purity) * max(1, len(fit))):
            rec.update(outcome="rejected", reason="fit_violations_unexplained", violations=len(unexplained))
            self.op("abstraction_rejected", id=gid, members=rec["members"], reason=rec["reason"])
            return
        val_rel = [x for x in val if x in ev2.hold or x in ev2.violate]
        val_ok = [x for x in val_rel if x in ev2.hold]
        exc_ok = exc_n = 0
        if cond is not None:  # the exception must hold on held-out episodes too
            for v in cond.values:
                sc = Scope(paths=[v]) if cond.feature == "scope" else Scope(paths=[parent_scope], where={cond.feature: [v]})
                evx = evaluate(self.E, Claim(tpl, cond.alt_by_value[v], True), sc)
                exc_n += len([x for x in val if x in evx.hold or x in evx.violate])
                exc_ok += len([x for x in val if x in evx.hold])
        n_val, n_ok = len(val_rel) + exc_n, len(val_ok) + exc_ok
        rec["validation"] = {"episodes": n_val, "correct": n_ok, "exceptions": cond.as_dict() if cond else None}
        if n_val < cfg.min_validation_episodes:
            verdict, why = "held", "insufficient_validation"
        elif n_ok / n_val < cfg.validation_hold:
            rec.update(outcome="rejected", reason="validation_failed")
            self.op("abstraction_rejected", id=gid, members=rec["members"], reason="validation_failed",
                    validation=rec["validation"])
            return
        else:
            verdict, why = "validated", "validation_holds"
        prev = self.W.get(gid)
        if prev is not None and prev.status == "retired":
            rec.update(outcome="skipped", reason="parent_retired")
            return
        rep = sorted(ents, key=lambda e: (e.status != "confirmed", -len(e.evidence_for), e.id))[0]
        except_txt = ""
        if cond is not None:
            except_txt = "; except " + ", ".join(f"{'in ' if cond.feature == 'scope' else cond.feature + ' = '}{v}: "
                                                 f"{cond.alt_by_value[v]}" for v in cond.values)
        draft = {"kind": "generalization", "claim": claim.as_dict(), "scope": parent_scope,
                 "exceptions": cond.as_dict() if cond else None, "members": [e.brief for e in ents],
                 "brief": (f"{tpl} gives {out} across {parent_scope}" if explicit else rep.brief) + except_txt}
        g = prev.copy() if prev is not None else Entry(id=gid, kind="rule", brief=self.word(draft), status="hypothesis",
                                                       first_seen_t=self.t)
        g.scope = Scope(paths=[parent_scope], excludes=exc_scopes, where_not=exc_where,
                        when=("holds for " + ", ".join(sorted({self.claims(e)[0].key for e in ents})[:6])) if "{x}" in tpl else "",
                        not_when=except_txt[2:] if except_txt else "")
        g.body = (f"Generalized by consolidation run {self.run_id} from: "
                  + "; ".join(f"[{e.id}] {e.brief}" for e in ents)
                  + f". Fitted on {len(fit)} episodes, validated on {n_val} held-out episodes ({n_ok} correct).")
        m = sw(g)
        m["claim"] = claim.as_dict()
        m["level"] = {"index": 0, "name": LEVELS[0]}
        m["abstraction"] = {"type": "generalization", "variable": "action" if "{x}" in tpl else "scope",
                            "validation": {"fit": len(fit), "episodes": n_val, "correct": n_ok,
                                           "passed": verdict == "validated", "reason": why}}
        if not cfg.off("provenance"):
            ids = self.spread(ev2, [x for x in order if x in ev2.hold])
            g.evidence_for = union(g.evidence_for, ids)
            g.derived_from = union(g.derived_from, ids, *[e.derived_from[:4] for e in ents])[:60]
            m["built_from"] = [e.id for e in ents]
        changes: dict[str, Entry] = {gid: g}
        kids = []
        if cond is not None and not cond.feature.startswith("state:"):
            for v in cond.values:
                alt = cond.alt_by_value[v]
                sc = Scope(paths=[v]) if cond.feature == "scope" else Scope(paths=[parent_scope], where={cond.feature: [v]})
                have = next((o for o in self.live() if o.id != gid and o.id not in [e.id for e in ents]
                             and any(c.key == tpl and c.outcome == alt for c in self.claims(o))
                             and _scope_key(o) == _scope_key(Entry(id="x", kind="fact", brief="x", scope=sc))), None)
                if have is None:
                    eps = [x for x in ev.violate if ev.alt.get(x) == alt]
                    have = self._child(g, claim, alt, sc, [ev.obs[x] for x in eps],
                                       f"in {v}" if cond.feature == "scope" else f"{cond.feature} = {v}")
                    while have.id in changes:
                        have.id += "-x"
                else:
                    have = have.copy()
                    have.add_link("parent", gid)
                changes[have.id] = have
                g.add_link("exceptions", have.id)
                kids.append(have.id)
        superseded = []
        if verdict == "validated":
            trial = dict(changes)
            for e in ents:
                if any(is_within(p, x) for p in e.scope.paths for x in exc_scopes):
                    continue  # lies inside an exception: stays, its own diagnosis decides
                e2 = e.copy()
                self._retire_into(e2, gid, "generalized")
                trial[e2.id] = e2
                superseded.append(e2.id)
            lost = self.gate(trial, superseded)
            if lost:
                verdict, why = "held", "retention_regression"
                m["abstraction"]["validation"].update(passed=False, reason=why)
                rec["lost"] = lost[:5]
                superseded = []
            else:
                changes = trial
        g.links["children"] = [e.id for e in ents]
        if not superseded:
            for e in ents:
                e2 = changes.get(e.id, e).copy()
                e2.add_link("parent", gid)
                changes[e2.id] = e2
        rec.update(outcome=verdict, reason=why, superseded=superseded, exceptions=kids)
        if prev is not None and all(i in self.W and json.dumps(changes[i].to_dict(), sort_keys=True, default=str)
                                    == json.dumps(self.W[i].to_dict(), sort_keys=True, default=str) for i in changes):
            return
        self.apply(changes)
        for i in superseded:
            self.touched[i] = "generalized"
        self.op("abstraction_proposed", id=gid, members=rec["members"], verdict=verdict, reason=why,
                superseded=superseded, exceptions=kids, validation=rec["validation"])
        if verdict == "held":
            self.targets.append({"type": "validate_abstraction", "priority": 0.7, "entries": [gid], "key": tpl,
                                 "condition": f"scope {parent_scope}",
                                 "ask": f"observe {tpl} in at least {cfg.min_validation_episodes} more episodes within "
                                        f"{parent_scope} (expected {out}) to validate the generalization ({why})"})

    # ------------------------------------------------------------------------------------------ 7. accounting
    def account(self, e: Entry) -> dict[str, Any]:
        """Evidence accounting of one entry over *distinct episodes*. Support: the episodes of its cited
        ``evidence_for`` that resolve to a logged episode, plus -- for explicit claims only -- the episodes of E in
        which the claim holds. Contradiction: the episodes of its cited ``evidence_against`` that still fall inside
        its scope and validity window, plus the episodes of E in which any of its claims is violated."""
        s_cited, s_bad = self.cited(e.evidence_for)
        c_cited, explained = [], []
        for x in e.evidence_against:
            ep = self.E.episode_of(x)
            r = self.E.episode(ep) if ep else None
            o = self.E.observation(x)
            if r is not None and (not self.E.applies(e.scope, r, o) or not in_window(e, r.t)):
                explained.append(x)
                continue
            if o is not None and any(self.is_conditional(e, c) and key_matches(c.key, o.key) and not c.allows(o.outcome)
                                     for c in self.claims(e)):
                explained.append(x)  # the other outcome of a claim marked "holds in some episodes only"
                continue
            k = ep or (self.index.episode_of(x) if self.index.episode_of(x) in self.index.by_key else x)
            if k not in c_cited:
                c_cited.append(k)
        s_obs, c_obs, evals = [], [], []
        for c in self.claims(e):
            own = own_feature(c)
            if self.is_conditional(e, c) and own in e.scope.where:
                # conditioned on the action's own outcome: inside that condition the claim is true by construction,
                # so what is counted is how often the condition is met -- the episodes in which the claimed outcome
                # occurred against those in which it did not. The confidence of such an entry is the (smoothed)
                # share of episodes in which it applies; a rare mode falls below the quarantine threshold.
                ev = evaluate(self.E, c, e.scope, entry=e, ignore_where=[own])
                evals.append(ev)
                s_obs += [x for x in ev.hold if x not in s_obs]
                c_obs += [x for x in ev.violate if x not in c_obs]
                continue
            ev = evaluate(self.E, c, e.scope, entry=e)
            evals.append(ev)
            if c.explicit:
                s_obs += [x for x in ev.hold if x not in s_obs]
            if self.is_conditional(e, c):
                continue  # marked "holds in some episodes only": its violations are what the mark says
            if c.explicit or len(ev.violate) >= 2:  # a derived claim needs two violated episodes to count
                c_obs += [x for x in ev.violate if x not in c_obs]
        support = list(dict.fromkeys(s_cited + s_obs))
        contra = list(dict.fromkeys(c_cited + c_obs))
        return {"support": support, "contra": contra, "n_support": len(support), "n_contra": len(contra),
                "cited_support": len(s_cited), "observed_support": len(s_obs), "observed_contra": len(c_obs),
                "unresolved_evidence": len(s_bad), "explained_against": explained, "evals": evals,
                "confidence": confidence(len(support), len(contra), self.cfg)}

    def step_account(self) -> None:
        cfg = self.cfg
        stats: dict[str, dict[str, Any]] = {}
        for i, e in sorted(self.W.items()):
            if e.kind not in CLAIM_KINDS or (e.status == "retired" and layer_of(e) != "Q"):
                continue
            a = self.account(e)
            stats[i] = a
            e2 = e.copy()
            if a["explained_against"]:
                e2.evidence_against = [x for x in e2.evidence_against if x not in a["explained_against"]]
                sw(e2)["explained_against"] = union(sw(e2).get("explained_against") or [], a["explained_against"])[-20:]
            if not cfg.off("provenance"):
                for ev in a["evals"]:  # explicit claims: the observations that support them become citable evidence
                    if ev.claim.explicit and e2.status != "retired":
                        have = {self.E.episode_of(x) for x in e2.evidence_for}
                        add = [ev.obs[x] for x in ev.hold if x not in have][: max(0, cfg.max_evidence_ids - len(have))]
                        if add:
                            e2.evidence_for = union(e2.evidence_for, add)
                            ts = [self.E.episode(x).t for x in ev.hold]
                            e2.last_confirmed_t = max(ts + ([e2.last_confirmed_t] if e2.last_confirmed_t is not None else []))
                            if e2.first_seen_t is not None and e2.last_confirmed_t < e2.first_seen_t:
                                e2.first_seen_t = e2.last_confirmed_t
            e2.confidence = a["confidence"]
            m = sw(e2)
            m["stats"] = {"support_episodes": a["n_support"], "contradicting_episodes": a["n_contra"],
                          "cited_support": a["cited_support"], "observed_support": a["observed_support"],
                          "observed_contradiction": a["observed_contra"], "unresolved_evidence": a["unresolved_evidence"],
                          "support": a["support"][:12], "contradiction": a["contra"][:12],
                          "claims": [{**c.as_dict(), "explicit": c.explicit} for c in self.claims(e)][:8]}
            m["layer"] = layer_of(e2)
            self.apply({i: e2})
        for i, a in sorted(stats.items()):
            e = self.W[i].copy()
            before = (e.status, layer_of(e))
            lay = layer_of(e)
            conf, n_s, n_c = a["confidence"], a["n_support"], a["n_contra"]
            if is_experience(e):
                continue  # the experience pipeline owns the status of its entries; they only get stats
            if lay == "Q":
                if cfg.off("restore"):
                    continue
                q = sw_peek(e).get("quarantine") or {}
                partners = [self.W[p] for p in q.get("conflict_with") or [] if p in self.W]
                clear = all(p.superseded_by or conf - (stats.get(p.id, {}).get("confidence", p.confidence or 0.0))
                            >= cfg.conflict_margin for p in partners)
                rivals = [o for o in self.live() if o.id != i and scopes_overlap(e, o) and any(
                    x.key == y.key and not (x.allows(y.outcome) or y.allows(x.outcome)) and self.same_subject(e, o, x, y)
                    and not self.is_conditional(e, x) and not self.is_conditional(o, y)
                    for x in self.claims(e) for y in self.claims(o))]
                verdicts = []
                for ev in a["evals"]:  # would its claims still be refuted today?
                    if ev.violate and not self.is_conditional(e, ev.claim):
                        d = diagnose(self.E, ev.claim, e.scope, ev, cfg)
                        soft = d.kind == "refuted" and not ev.claim.explicit and len(ev.hold) > (1 - cfg.purity) * ev.n
                        verdicts.append("episode_specific" if soft else d.kind)
                recurs = bool(verdicts) and all(k not in ("refuted", "single_conflict") for k in verdicts) \
                    and q.get("reason") == "low_confidence" and not [x for x in e.evidence_against
                                                                     if self.E.observation(x) is None]
                if (conf >= cfg.quarantine_confidence + cfg.restore_margin or recurs) and clear and not rivals:
                    restore(e, self.run_id, f"evidence_recovered: confidence {conf} from {n_s} supporting / {n_c} "
                                            "contradicting episodes" + ("; its claim now recurs across episodes"
                                                                        if recurs else ""))
                    sw(e).pop("unresolved", None)
                    self.apply({i: e})
                    self.op("restore", id=i, confidence=conf, reason="evidence_recovered")
                continue
            if conf < cfg.quarantine_confidence and n_c >= 1 and not cfg.off("quarantine"):
                rare = bool(sw_peek(e).get("conditional")) and any(c["feature"] in e.scope.where
                                                                  for c in sw_peek(e)["conditional"])
                quarantine(e, self.run_id, "rare_mode" if rare else "low_confidence", self.t, confidence=conf,
                           support=n_s, contradiction=n_c)
                self.apply({i: e})
                self.touched[i] = "quarantined"
                self.op("quarantine", ids=[i], confidence=conf,
                        reason=(f"rare_mode: its outcome occurred in {n_s} episodes and not in {n_c}" if rare else
                                f"low_confidence: {n_s} supporting vs {n_c} contradicting episodes"))
                continue
            if e.status == "confirmed":
                if conf < cfg.demote_confidence:
                    demote(e, self.run_id, f"low_confidence: {conf} ({n_s} supporting / {n_c} contradicting episodes)")
                    self.apply({i: e})
                    self.touched[i] = "demoted"
                    self.op("demote", id=i, confidence=conf, reason="low_confidence", support=n_s, contradiction=n_c)
                continue
            if e.status == "contradicted" and n_c == 0:
                demote(e, self.run_id, "contradiction_explained: no contradicting episode inside its scope and window")
                self.apply({i: e})
                self.op("uncontest", id=i, reason="contradiction_explained")
                continue
            if e.status != "hypothesis" or e.kind not in cfg.promote_kinds:
                continue
            why_not = self.promotion_blockers(e, a)
            if not why_not:
                promote(e, self.run_id, f"{n_s} distinct supporting episodes, none contradicting, confidence {conf}")
                self.apply({i: e})
                self.op("promote", id=i, confidence=conf, support=n_s,
                        reason="support_from_distinct_episodes_and_no_contradiction")
            elif n_s >= 1 and before[0] == "hypothesis" and len(self.targets) < 400:
                self.targets.append({"type": "confirm", "priority": round(0.2 + 0.1 * min(3, n_s), 3), "entries": [i],
                                     "key": (self.claims(e)[0].key if self.claims(e) else ""),
                                     "condition": f"scope {e.scope.label()}",
                                     "ask": f"confirm [{i}] in another episode: " + "; ".join(why_not)[:200]})
        for a in self.abstractions:
            e = self.W.get(a.get("id", ""))
            if e is not None and a.get("outcome") in ("validated", "held"):
                a["status"] = e.status
                a["promoted"] = e.status == "confirmed"

    def promotion_blockers(self, e: Entry, a: Mapping[str, Any]) -> list[str]:
        if self.cfg.off("promotion_guard"):
            return []
        out = []
        if a["n_support"] < self._min_eps:
            out.append(f"support from {a['n_support']} distinct episode(s), needs {self._min_eps}")
        if a["n_contra"] > 0:
            out.append(f"{a['n_contra']} contradicting episode(s)")
        if a["confidence"] < self.cfg.promote_confidence:
            out.append(f"confidence {a['confidence']} < {self.cfg.promote_confidence}")
        ab = sw_peek(e).get("abstraction") or {}
        if ab.get("type") in ("generalization", "procedure_parent") and not (ab.get("validation") or {}).get("passed"):
            out.append("abstraction not validated on held-out episodes: " + str((ab.get("validation") or {}).get("reason")))
        if sw_peek(e).get("unresolved"):
            out.append("unresolved conflict")
        if sw_peek(e).get("conditional"):
            out.append("holds in some episodes only and the condition is not observable: stays provisional")
        if not out:
            out += promotion_check(self.view(), e, self.policy, self.index)
        return out

    # ------------------------------------------------------------------------------------------ 8. dependents
    def step_dependents(self) -> list[dict[str, Any]]:
        flagged = []
        for e in self.live(CLAIM_KINDS + ("question",)):
            hits = sorted({x for rel, ids in e.links.items() if rel not in ("merged_from", "supersedes", "exceptions",
                                                                           "children", "parent")
                           for x in ids if x in self.touched} | {x for x in e.derived_from if x in self.touched})
            if not hits or e.id in self.touched:
                continue
            e2 = e.copy()
            sw(e2)["revalidate"] = {"because": hits, "ops": [self.touched[h] for h in hits], "run": self.run_id}
            self.apply({e2.id: e2})
            flagged.append({"id": e.id, "because": hits})
            self.targets.append({"type": "revalidate", "priority": 0.6, "entries": [e.id] + hits, "key": "",
                                 "condition": f"scope {e.scope.label()}",
                                 "ask": f"revalidate [{e.id}]: it depends on {', '.join(hits)}, which changed "
                                        f"({', '.join(self.touched[h] for h in hits)})"})
        if flagged:
            self.op("flag_revalidation", ids=[f["id"] for f in flagged], reason="a linked entry changed")
        return flagged

    # ------------------------------------------------------------------------------------------ briefings
    @staticmethod
    def _condition_text(e: Entry) -> str:
        parts = []
        if e.scope.where:
            parts.append("only when " + "; ".join(f"{k} = {'/'.join(v)}" for k, v in e.scope.where.items()))
        if e.scope.where_not:
            parts.append("not when " + "; ".join(f"{k} = {'/'.join(v)}" for k, v in e.scope.where_not.items()))
        if e.scope.excludes:
            parts.append("not in " + ", ".join(e.scope.excludes))
        marks = [c["key"] for c in sw_peek(e).get("conditional") or [] if c.get("feature") not in e.scope.where]
        if marks:
            parts.append("holds in some episodes only -- depends on the outcome of " + ", ".join(marks[:3]))
        if e.valid_from_t is not None:
            parts.append(f"since t={e.valid_from_t}")
        return (" [" + "; ".join(parts) + "]") if parts else ""

    def step_briefings(self) -> None:
        by_scope: dict[str, list[Entry]] = {}
        mixed = self.cfg.off("briefing_layers")
        for e in self.W.values():
            if e.kind not in ("fact", "rule", "mechanism", "example") or is_experience(e) or e.payload_type == ABS_PAYLOAD:
                continue
            if e.status == "retired" and not (mixed and layer_of(e) == "Q"):
                continue
            for p in e.scope.paths or [""]:
                by_scope.setdefault(p, []).append(e)

        def line(e: Entry) -> str:
            st = sw_peek(e).get("stats") or {}
            return (f"- [{e.id}] {e.brief}{self._condition_text(e)} (confidence {e.confidence if e.confidence is not None else '?'}; "
                    f"{st.get('support_episodes', 0)} episodes for / {st.get('contradicting_episodes', 0)} against)")

        def rank(e: Entry) -> tuple:
            return (-(e.confidence or 0.0), -(sw_peek(e).get("stats") or {}).get("support_episodes", 0), e.id)
        for sc, ents in sorted(by_scope.items()):
            settled = sorted([e for e in ents if e.status == "confirmed" or mixed], key=rank)
            prov = sorted([e for e in ents if e.status == "hypothesis" and not mixed], key=rank)
            lines = [f"Knowledge for {sc or 'every scope'} ({len(settled)} settled, {len(prov)} provisional; "
                     "quarantined and superseded items are not listed):"]
            lines.append("Settled (confirmed by at least two episodes, nothing contradicts them):")
            lines += [line(e) for e in settled[: self.cfg.briefing_settled]] or ["- (nothing settled yet)"]
            if prov:
                lines.append("Provisional (unconfirmed -- verify before relying on it):")
                lines += [line(e) for e in prov[: self.cfg.briefing_provisional]]
            text = "\n".join(lines) + "\n"
            if self.base.briefing(sc) != text:
                self.briefings[sc] = text

    # ------------------------------------------------------------------------------------------ run
    def run(self) -> None:
        self.step_extra_against()
        self.step_dedup()
        self.step_experiences()
        self.step_diagnose()
        self.step_pairs()
        self.step_generalize()
        self.step_account()
        self.revalidate = self.step_dependents()
        self.step_briefings()

    def changed(self) -> dict[str, Entry]:
        out = {}
        for i, e in sorted(self.W.items()):
            b = self.base.peek(i)
            if b is None or b.to_dict() != e.to_dict():
                out[i] = e
        return out


def _no_window(e: Entry) -> Entry:
    x = e.copy()
    x.valid_from_t = x.valid_to_t = None
    return x


def ranked_targets(targets: Sequence[Mapping[str, Any]], served: Mapping[str, int] | None = None) -> list[dict[str, Any]]:
    """Learning targets, most valuable first: priority (type and amount of conflicting evidence), then how often
    the entries were served to past episodes."""
    served = served or {}
    seen, rows = set(), []
    for x in targets:
        key = (x["type"], tuple(x["entries"]), x.get("key", ""))
        if key in seen:
            continue
        seen.add(key)
        use = sum(served.get(i, 0) for i in x["entries"])
        rows.append({**x, "times_served": use, "priority": round(min(1.0, float(x["priority"]) + 0.02 * min(use, 10)), 3)})
    rows.sort(key=lambda r: (-r["priority"], r["type"], r["entries"]))
    return [{"rank": n + 1, **r} for n, r in enumerate(rows)]


_ = re  # (kept for subclasses that template keys)
