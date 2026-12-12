"""``PolicyStore``: the evidence table and the induced decision tables of one system, on disk under ``<root>/policy``.

    rows.jsonl      one row per learning episode with a decision: episode, ref, t, scope, anchor (first lookup),
                    feats, decision, parts, score, full, named numbers, what the policy advised (rule id, version,
                    decision, state), whether the request was served as exploratory
    state.json      rule versions and their history, policy-change cuts (rows made stale), trails of advised
                    decisions per rule, LLM proposals (accepted / rejected with the reason), exploration counters,
                    the write operations the environment offers
    tables.json     the induced tables per scope and kind (regenerated after every observation; inspection and
                    the hand-off API ``swm2.policy.api``)
    explore.jsonl   one line per exploratory decision: episode, situation, what was known to fail, the decision
                    taken, its score
    served.jsonl    one line per request the policy was shown on (state, rule, tokens, phase)

Request kinds. The ANCHOR of a scope is the lookup most episodes make first. A KIND is the anchor operation plus the
value of its kind fields: enumerated string fields of the anchor's result with 2..``MAX_KIND_VALUES`` distinct values
that each recur. So a kind is recognised right after the anchor lookup of a running request -- or at task start when
the request's own words identify it (``kind_from_instruction``: words that occur in the requests of exactly one
kind).

Policy change. Every row records which rule advised its decision. When the newest ``drift_run`` rows that followed
a rule all scored below full, the rule had at least ``drift_min_full`` full-score rows before, and no single
condition over recurring values separates those failures from the rule's full-score rows, the policy for that
situation has CHANGED: a cut is recorded, the rows of the rule's region older than the first of those failures
become stale (kept, labelled, not used for induction), and the rule's version is advanced. Nothing is averaged.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from .induce import Stats, advise, cover, fit, induce_kind, matches

MAX_KIND_VALUES = 6
MIN_KIND_ROWS = 4
_WORD = re.compile(r"[a-z]{3,}")
DEFAULTS: dict[str, Any] = {
    "serve": True,            # show the policy to the executor (False: learn only)
    "explore": True,          # serving tasks: say that a situation is unsettled and which alternatives are open
    "max_explore": 5,         # exploratory decisions per unsettled situation
    "table_tokens": 320,      # the kind's decision table (once per task)
    "advice_tokens": 170,     # the line(s) about this request
    "llm_on_demand": True,    # also call when an unsettled situation has no untried trial suggestion left
    "llm_every": 12,          # one focused learner call every N learning tasks (0: never)
    "need_prior": False,      # with a learner model: serve only once it has named the plausible fields
    "plausible_only": True,   # conditions only over plausible predicates (``PolicyStore.plausible``)
    "llm_max_tokens": 1500,
    "drift_run": 3, "drift_run_default": 4, "drift_min_full": 3,
    "min_rows": 3,            # rows of a kind before anything is served
}


def options(d: dict[str, Any] | None) -> dict[str, Any]:
    bad = sorted(set(d or {}) - set(DEFAULTS))
    if bad:
        raise ValueError(f"unknown policy options {bad}")
    return {**DEFAULTS, **(d or {})}


def _atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class PolicyStore:
    def __init__(self, root: str | Path, opts: dict[str, Any] | None = None) -> None:
        self.dir = Path(root) / "policy"
        self.opts = options(opts)
        self.rows: list[dict[str, Any]] = []
        self.state: dict[str, Any] = {"versions": {}, "history": [], "cuts": [], "trails": {}, "proposals": [],
                                      "explore": {}, "actions": {}, "names": {}, "llm": {"calls": 0, "at": 0}}
        self._tables: dict[str, dict[str, dict[str, Any]]] | None = None
        if (self.dir / "rows.jsonl").exists():
            self.rows = [json.loads(x) for x in (self.dir / "rows.jsonl").read_text().splitlines() if x.strip()]
        if (self.dir / "state.json").exists():
            self.state.update(json.loads((self.dir / "state.json").read_text()))

    # ------------------------------------------------------------------ persistence
    def _append(self, name: str, rec: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str, sort_keys=True) + "\n")

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        _atomic(self.dir / "state.json", json.dumps(self.state, default=str, indent=1, sort_keys=True))
        _atomic(self.dir / "tables.json", json.dumps(self.tables(), default=str, indent=1, sort_keys=True))

    def truncate(self, episodes: set[str]) -> None:
        """Keep only the rows of ``episodes`` (resume from a checkpoint older than the files)."""
        keep = [r for r in self.rows if r["episode"] in episodes]
        if len(keep) != len(self.rows):
            self.rows = keep
            self.dir.mkdir(parents=True, exist_ok=True)
            _atomic(self.dir / "rows.jsonl", "".join(json.dumps(r, default=str, sort_keys=True) + "\n" for r in keep))
            self._tables = None

    # ------------------------------------------------------------------ kinds
    def scope_rows(self, scope: str) -> list[dict[str, Any]]:
        return [r for r in self.rows if r.get("scope") == scope]

    def anchor(self, scope: str) -> str:
        c: dict[str, int] = {}
        for r in self.scope_rows(scope):
            if r.get("anchor"):
                c[r["anchor"]] = c.get(r["anchor"], 0) + 1
        return max(sorted(c), key=lambda k: c[k]) if c else ""

    def kind_fields(self, scope: str) -> list[str]:
        a = self.anchor(scope)
        rows = [r for r in self.scope_rows(scope) if any(f.startswith(a + ".") for f in r["feats"])] if a else []
        if len(rows) < MIN_KIND_ROWS:
            return []
        vals: dict[str, dict[Any, int]] = {}
        for r in rows:
            for f, v in r["feats"].items():
                if f.startswith(a + ".") and isinstance(v, str) and 2 <= len(v) <= 32 and not re.search(r"\d", v):
                    c = vals.setdefault(f, {})
                    c[v] = c.get(v, 0) + 1
        ok = [f for f, c in vals.items() if 2 <= len(c) <= MAX_KIND_VALUES and sum(c.values()) >= 0.8 * len(rows)
              and sum(1 for n in c.values() if n >= 2) >= 2]
        return sorted(ok, key=lambda f: (len(vals[f]), f))[:2]

    def kind_of(self, scope: str, feats: dict[str, Any], *, anchor: str | None = None,
                fields: list[str] | None = None) -> str | None:
        """The kind label of a request with these features; None before its anchor lookup happened."""
        a = self.anchor(scope) if anchor is None else anchor
        if not a:
            return None
        if not any(f.startswith(a + ".") for f in feats):
            return None
        fields = self.kind_fields(scope) if fields is None else fields
        if any(f not in feats for f in fields):
            return a
        return a + "".join(f"|{f[len(a) + 1:]}={feats[f]}" for f in fields)

    def entity_fields(self, scope: str) -> list[str]:
        """Identifier-valued fields of the anchor lookup whose values recur across requests (a counterparty, a
        product, ...): always candidate fields -- a roster or list can name them."""
        a = self.anchor(scope)
        vals: dict[str, dict[str, int]] = {}
        for r in self.scope_rows(scope):
            for f, v in r["feats"].items():
                if a and f.startswith(a + ".") and isinstance(v, str) and re.search(r"\d", v):
                    c = vals.setdefault(f, {})
                    c[v] = c.get(v, 0) + 1
        return sorted(f for f, c in vals.items() if sum(1 for n in c.values() if n >= 2) >= 2)

    def plausible(self, scope: str) -> Any:
        """The predicate filter of the induction (deterministic; no model). A condition may use
        * an equality on a value the documents the agent read NAME (an enumerated level, category or status the
          written policy talks about), or a boolean / null;
        * an equality on a recurring identifier of the anchor lookup (``entity_fields``: who or what the request
          is about -- a roster or list can name it);
        * a threshold on a number of the anchor lookup (the request's own quantities).
        Everything else -- where a customer lives, when an account was opened, how long it has existed -- can
        separate a handful of rows by chance and is left out."""
        docs = str((self.state.get("docs") or {}).get(scope, "")).lower().replace("_", " ")
        ents, a = set(self.entity_fields(scope)), self.anchor(scope)

        def ok(p: dict[str, Any]) -> bool:
            if p["op"] in ("gt", "le", "between"):
                return bool(a) and p["f"].startswith(a + ".")
            vals = p["v"] if p["op"] == "in" else [p["v"]]
            return all(isinstance(v, bool) or v is None or p["f"] in ents
                       or (isinstance(v, str) and len(v) >= 3 and v.lower().replace("_", " ") in docs) for v in vals)
        ok.entities = ents   # type: ignore[attr-defined]
        return ok

    def kind_ready(self, scope: str) -> bool:
        """Are the scope's request kinds told apart yet? (Kind fields found, or enough rows to say there is one
        kind.) Before that the rows of different kinds share one table and nothing is served from it. With a
        learner model (``has_llm``) and ``need_prior``, also: the plausible fields are known."""
        if self.opts["need_prior"] and getattr(self, "has_llm", False) and int(self.opts["llm_every"]) \
                and not (self.state.get("plausible") or {}).get(scope):
            return False
        return bool(self.kind_fields(scope)) or len(self.scope_rows(scope)) >= 12

    def kind_from_instruction(self, scope: str, instruction: str) -> str | None:
        """The kind whose requests alone use one of this instruction's words (>= 3 requests per kind seen)."""
        a, fields = self.anchor(scope), self.kind_fields(scope)
        by: dict[str, list[set[str]]] = {}
        for r in self.scope_rows(scope):
            k = self.kind_of(scope, r["feats"], anchor=a, fields=fields)
            if k and r.get("words") is not None:
                by.setdefault(k, []).append(set(r["words"]))
        if len(by) < 2 or any(len(v) < 3 for v in by.values()):
            return None
        words = set(_WORD.findall(str(instruction or "").lower()))
        hits = set()
        for w in words:
            ks = [k for k, docs in by.items() if any(w in d for d in docs)]
            if len(ks) == 1 and sum(1 for d in by[ks[0]] if w in d) >= 2:
                hits.add(ks[0])
        return next(iter(hits)) if len(hits) == 1 else None

    # ------------------------------------------------------------------ stale rows and tables
    def stale(self, r: dict[str, Any], kind: str | None) -> dict[str, Any] | None:
        for c in self.state["cuts"]:
            if c["scope"] == r.get("scope") and c["kind"] == kind and (r.get("t") or 0) < c["t0"] \
                    and r["episode"] not in c.get("keep", []) and matches(c["when"], r) \
                    and not any(matches(w, r) for w in c.get("unless", [])):
                return c
        return None

    def kind_rows(self, scope: str) -> dict[str, list[dict[str, Any]]]:
        a, fields = self.anchor(scope), self.kind_fields(scope)
        out: dict[str, list[dict[str, Any]]] = {}
        for r in self.scope_rows(scope):
            k = self.kind_of(scope, r["feats"], anchor=a, fields=fields)
            if k is None:
                continue
            if self.stale(r, k) is None:
                out.setdefault(k, []).append(r)
        return out

    def tables(self) -> dict[str, dict[str, dict[str, Any]]]:
        if self._tables is None:
            out: dict[str, dict[str, dict[str, Any]]] = {}
            for scope in sorted({str(r.get("scope")) for r in self.rows}):
                for kind, rows in sorted(self.kind_rows(scope).items()):
                    named = sorted({n for r in rows for n in r.get("named") or []})
                    t = induce_kind(rows, scope=scope, kind=kind, named=named,
                                    prior=self.plausible(scope) if self.opts["plausible_only"] else None)
                    for g in t["rules"]:
                        g["version"] = int(self.state["versions"].get(g["id"], 1))
                        g["name"] = self.state["names"].get(g["id"], "")
                    t["default_version"] = int(self.state["versions"].get(t["default_id"] or "", 1))
                    t["proposals"] = [p for p in self.state["proposals"]
                                      if p.get("status") == "accepted" and p["scope"] == scope and p["kind"] == kind]
                    out.setdefault(scope, {})[kind] = t
            self._tables = out
        return self._tables

    def table(self, scope: str, kind: str | None) -> dict[str, Any] | None:
        return self.tables().get(scope, {}).get(kind or "") if kind else None

    def scope_decisions(self, scope: str) -> list[str]:
        """Every decision seen in the scope, most frequent first (the alternatives a request kind could take)."""
        c: dict[str, int] = {}
        for r in self.scope_rows(scope):
            c[r["decision"]] = c.get(r["decision"], 0) + 1
        return sorted(c, key=lambda d: (-c[d], d))

    def alternatives(self, scope: str) -> list[str]:
        """Decisions a request of the scope could take, most used first: those seen; then, for single-call
        decisions with one choice argument, the same operation with (a) the values its enumerated argument allows
        (tool list), (b) values seen for that argument name under another operation, (c) code-shaped values
        (``snake_case``) the documents the agent read name -- when the values seen for the argument are
        code-shaped too. (c) is how a reason code nobody has used yet becomes a candidate."""
        seen = self.scope_decisions(scope)
        out = list(seen)
        rows = self.scope_rows(scope)
        ops: dict[str, set[str]] = {}
        vals: dict[str, list[Any]] = {}
        for r in rows:
            if len(r["parts"]) != 1:
                continue
            p = r["parts"][0]
            ops.setdefault(p["op"], set()).update(p["args"])
            for a, v in p["args"].items():
                if v not in vals.setdefault(a, []):
                    vals[a].append(v)
        acts = self.state.get("actions") or {}
        for op in acts:   # a write operation with the same choice argument as a used one is a candidate too
            for a in acts[op]:
                if a in vals:
                    ops.setdefault(op, set()).add(a)
        fields = {f.rpartition(".")[2] for r in rows for f in r["feats"]} | set(acts) | {r["anchor"] for r in rows}
        fields |= {f.partition(".")[0] for r in rows for f in r["feats"]}
        docs = str((self.state.get("docs") or {}).get(scope, ""))
        coded = [w for w in dict.fromkeys(re.findall(r"\b[a-z]+(?:_[a-z]+)+\b", docs)) if w not in fields]
        for op in sorted(ops):
            args = sorted(ops[op])
            if len(args) != 1:
                continue
            a = args[0]
            spec = (acts.get(op) or {}).get(a)
            cand = list(spec) if isinstance(spec, list) else []
            cand += [v for v in vals.get(a, []) if v not in cand]
            if vals.get(a) and all(isinstance(v, str) and re.fullmatch(r"[a-z]+(?:_[a-z]+)+", v) for v in vals[a]):
                cand += [w for w in coded if w not in cand]
            out += [f"{op}({a}={v})" for v in cand if f"{op}({a}={v})" not in out]
        return out[:60]

    # ------------------------------------------------------------------ learning
    def observe(self, case: dict[str, Any], *, episode: str, ref: str, t: int, scope: str, score: float,
                full: bool, instruction: str = "", advised: dict[str, Any] | None = None) -> dict[str, Any]:
        """Add one graded episode; detect a policy change; re-induce. -> what changed (for the journal)."""
        feats = case["feats"]
        row = {"episode": episode, "ref": ref, "t": int(t), "scope": scope, "anchor": case.get("anchor") or "",
               "feats": feats, "decision": case["decision"], "parts": case["parts"], "score": float(score),
               "full": bool(full), "named": case.get("named") or [], "advised": advised or {},
               "trial": bool((advised or {}).get("state") == "unsettled"),
               "words": sorted(set(_WORD.findall(re.sub(r"current timestamp:\s*\d+", " ", str(instruction).lower()))))[:60]}
        kind = self.kind_of(scope, feats)
        before = self.table(scope, kind)
        if case.get("docs"):   # the policy texts the agent read (newest per scope; material of the LLM call)
            cur = str(self.state.setdefault("docs", {}).get(scope, ""))
            for line in str(case["docs"]).splitlines():
                if line.strip() and line not in cur and len(cur) < 6000:
                    cur += line + "\n"
            self.state["docs"][scope] = cur
        self.rows.append(row)
        self._append("rows.jsonl", row)
        self._tables = None
        out: dict[str, Any] = {"episode": episode, "kind": kind, "decision": row["decision"], "full": row["full"]}
        drift = self._trail(row, kind, before)
        if drift:
            out["drift"] = drift
            self._tables = None
        ex = (advised or {}).get("explore")
        if ex:
            st = self.state["explore"].setdefault(ex["key"], {"shown": 0, "trials": 0, "found": 0})
            novel = row["decision"] not in ex.get("failed", [])
            st["trials"] += int(novel)
            st["found"] += int(novel and row["full"])
            self._append("explore.jsonl", {"episode": episode, "t": int(t), "kind": kind, "key": ex["key"],
                                           "failed_before": ex.get("failed", []), "suggested": ex.get("suggested"),
                                           "decision": row["decision"], "novel": novel, "score": row["score"]})
            out["explore"] = {"novel": novel, "score": row["score"]}
        self._revalidate()
        after = self.table(scope, kind)
        if after is not None:
            out["table"] = {"rules": len(after["rules"]), "avoid": len(after["avoid"]), "default": after["default"],
                            "confidence": after["confidence"], "n": after["n"]}
        self.save()
        return out

    def _trail(self, row: dict[str, Any], kind: str | None, before: dict[str, Any] | None) -> dict[str, Any] | None:
        """Bookkeeping of "the decision a rule advised was taken and scored ..."; a policy-change cut when due."""
        if before is None or kind is None:
            return None
        a = advise(before, row["feats"])
        if a["state"] != "advice" or a["decision"] != row["decision"]:
            return None
        rid = a["rule"] or before.get("default_id")
        tr = self.state["trails"].setdefault(rid, [])
        tr.append([row["episode"], row["t"], bool(row["full"])])
        del tr[:-12]
        if row["full"]:
            return None
        run = []
        for ep, t, full in reversed(tr):
            if full:
                break
            run.append(ep)
        need = self.opts["drift_run"] if a["rule"] else self.opts["drift_run_default"]
        if len(run) < need:
            return None
        rows = self.kind_rows(row["scope"]).get(kind, [])
        by_ep = {r["episode"]: r for r in rows}
        fails = [by_ep[e] for e in run if e in by_ep]
        passes = [r for r in rows if r["full"] and r["decision"] == row["decision"] and matches(a["when"], r)
                  and not (a["rule"] is None and any(matches(g["when"], r) for g in before["rules"]))]
        if len(passes) < self.opts["drift_min_full"] or len(fails) < need:
            return None
        regs, left = cover(fails, passes, stats=Stats(rows), max_rules=1, band=False, once=False)
        if regs and not left:
            return None   # one condition over recurring values explains the failures: an exception, not a change
        t0 = min(r["t"] for r in fails)
        cut = {"scope": row["scope"], "kind": kind, "when": a["when"], "t0": t0, "rule": rid,
               "decision": row["decision"], "keep": [r["episode"] for r in fails],
               "unless": [g["when"] for g in before["rules"]] if a["rule"] is None else []}
        self.state["cuts"].append(cut)
        old = int(self.state["versions"].get(rid, 1))
        self.state["versions"][rid] = old + 1
        self.state["history"].append({"rule": rid, "version": old, "ended_t": t0, "reason": "policy_change",
                                      "decision": row["decision"], "when": a["when"], "kind": kind,
                                      "support": {"full": len(passes)}, "contradicted_by": [r["episode"] for r in fails]})
        self.state["trails"][rid] = []
        return {"rule": rid, "old_version": old, "new_version": old + 1, "t0": t0, "stale_full_rows": len(passes),
                "failures": [r["episode"] for r in fails]}

    # ------------------------------------------------------------------ LLM proposals (accepted only if they fit)
    def check_proposal(self, scope: str, kind: str, when: list[dict[str, Any]], decision: str) -> tuple[bool, str]:
        """A proposed ``if when -> decision`` is accepted only if, tried before the current table, it gets no more
        of the kind's logged rows wrong than the current table does, and it says something the table does not."""
        t = self.table(scope, kind)
        rows = self.kind_rows(scope).get(kind, [])
        if t is None or not rows:
            return False, "unknown kind"
        known = {f for r in rows for f in r["feats"]}
        bad = [p["f"] for p in when if p["f"] not in known]
        if bad:
            return False, f"unknown feature(s) {bad}"
        if not when:
            return False, "no condition"
        base, new = fit(t, rows), fit(t, rows, {"when": when, "decision": decision})
        if new > base:
            hit = [r["episode"] for r in rows if matches(when, r) and ((r["full"] and r["decision"] != decision)
                                                                     or (not r["full"] and r["decision"] == decision))]
            return False, f"contradicted by logged rows {hit[:4]} (errors {new} > {base})"
        return True, f"fits (errors {new} <= {base})"

    def add_proposals(self, scope: str, proposals: list[dict[str, Any]], *, t: int) -> list[dict[str, Any]]:
        out = []
        for p in proposals:
            ok, why = self.check_proposal(scope, p["kind"], p["when"], p["decision"])
            rec = {"scope": scope, "kind": p["kind"], "when": p["when"], "decision": p["decision"],
                   "why": str(p.get("why") or "")[:200], "t": int(t), "status": "accepted" if ok else "rejected",
                   "check": why}
            self.state["proposals"] = [q for q in self.state["proposals"] if not (
                q["scope"] == scope and q["kind"] == rec["kind"] and q["decision"] == rec["decision"]
                and json.dumps(q["when"], sort_keys=True) == json.dumps(rec["when"], sort_keys=True))]
            self.state["proposals"].append(rec)
            out.append(rec)
        del self.state["proposals"][:-60]
        self._tables = None
        self.save()
        return out

    def _revalidate(self) -> None:
        """Accepted proposals that later rows contradict are dropped (kept in the state as ``refuted``)."""
        for p in self.state["proposals"]:
            if p.get("status") != "accepted":
                continue
            rows = self.kind_rows(p["scope"]).get(p["kind"], [])
            if any(matches(p["when"], r) and not r["full"] and r["decision"] == p["decision"] for r in rows):
                p["status"] = "refuted"
            elif any(matches(p["when"], r) and r["full"] and r["decision"] == p["decision"] for r in rows):
                p["status"] = "confirmed"   # the induction has it now
        self._tables = None


__all__ = ["DEFAULTS", "PolicyStore", "options"]
