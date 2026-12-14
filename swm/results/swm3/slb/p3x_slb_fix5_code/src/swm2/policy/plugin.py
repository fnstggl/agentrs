"""``PolicyPlugin``: puts the induced decision policy in front of the executor BEFORE it decides.

* task start (``brief``): when the request's own words identify its kind, that kind's decision table;
* after the lookup that identifies the kind (``after_action`` note on that tool result): the table, once;
* as soon as the looked-up fields settle the walk of the decision list: one line about THIS request -- the
  decision the list gives with its support and what is known to score 0 here, or "not settled" with what failed,
  what is untried and the best current hypothesis. On a learning (serving) task with ``explore`` on, an unsettled
  situation is offered as a trial, at most ``max_explore`` times per situation; never on a frozen test.

Matching is structural (request kind, looked-up field values), never lexical overlap with stored text; the newest
version of a rule is the only one in the table; the text is cut to ``table_tokens`` / ``advice_tokens``.
Nothing is emitted after the request's first write. What was shown is in ``trace`` and ``<root>/policy/served.jsonl``.
"""
from __future__ import annotations

import json
from typing import Any, Callable

from swm2.experience.extract import DOC_KEYS

from .features import read_features
from .induce import advise, conj, failed_here
from .render import advice_text, table_text, tokens
from .store import PolicyStore


class PolicyPlugin:
    name = "policy"

    def __init__(self, store: PolicyStore, scope: str, *, instruction: str, episode: str,
                 keyer: Callable[[str, dict[str, Any]], tuple[str, dict[str, Any]]],
                 is_read: Callable[[str], bool], learn: bool, trace: dict[str, Any] | None = None) -> None:
        self.store, self.scope, self.instruction, self.episode = store, scope, str(instruction or ""), episode
        self.keyer, self.is_read, self.learn = keyer, is_read, bool(learn)
        self.opts = store.opts
        self.trace = trace if trace is not None else {}
        self.feats: dict[str, Any] = {}
        self.kind: str | None = None
        self.table_shown = False
        self.wrote = False
        self.last_sig = ""
        self.advised: dict[str, Any] = {}
        self.trace.update(serve=bool(self.opts["serve"]), learn=self.learn, notes=[], tokens=0, kind=None,
                          kind_at="", state="none")

    # ------------------------------------------------------------------ plugin protocol
    def brief(self, task: Any) -> str:
        k = self.store.kind_from_instruction(self.scope, self.instruction)
        if k is None:
            return ""
        self.kind = k
        self.trace.update(kind=k, kind_at="task_start")
        return self._table_note("brief")

    def tools(self, task: Any) -> list[Any]:
        return []

    def before_action(self, ctx: Any, action: str, args: dict[str, Any]) -> None:
        return None

    def on_task_end(self, ctx: Any, episode: Any) -> None:
        self.store._append("served.jsonl", {"episode": self.episode, "learn": self.learn, "kind": self.kind,
                                            "state": self.trace.get("state"), "tokens": self.trace.get("tokens"),
                                            "advised": self.advised, "notes": len(self.trace.get("notes") or [])})

    def after_action(self, ctx: Any, tr: Any) -> str | None:
        key = self.keyer(str(tr.action), dict(tr.args or {}))[0]
        if not tr.ok or self.wrote:
            return None
        if key in DOC_KEYS or str(tr.action) in DOC_KEYS:
            return None
        if not self.is_read(key):
            self.wrote = True
            return None
        obs = tr.observation if isinstance(tr.observation, str) else json.dumps(tr.observation, default=str)
        self.feats.update(read_features(key, obs))
        parts = []
        k = self.store.kind_of(self.scope, self.feats)
        if k is not None and k != self.kind:
            if self.kind is not None and self.table_shown:   # the words suggested another kind: show the right one
                self.table_shown = False
            self.kind = k
            self.trace.update(kind=k, kind_at=self.trace.get("kind_at") or f"after:{key}")
        if self.kind is not None and not self.table_shown:
            t = self._table_note("note")
            if t:
                parts.append(t)
        a = self._advice()
        if a:
            parts.append(a)
        if not parts or not self.opts["serve"]:
            return None
        return "\n".join(parts)

    # ------------------------------------------------------------------ text
    def _emit(self, where: str, what: str, text: str) -> str:
        n = tokens(text)
        self.trace["notes"].append({"where": where, "what": what, "tokens": n, "text": text,
                                    "step": len(self.feats)})
        if self.opts["serve"]:
            self.trace["tokens"] = int(self.trace["tokens"]) + n
        return text

    def _table_note(self, where: str) -> str:
        t = self.store.table(self.scope, self.kind)
        if t is None or t["n"] < self.opts["min_rows"] or not (t["rules"] or t["avoid"]) \
                or not self.store.kind_ready(self.scope):
            return ""   # nothing beyond "what was always done": no table (the plain agent's prompt)
        self.table_shown = True
        text = self._emit(where, "table", table_text(t, max_tokens=self.opts["table_tokens"]))
        return text if self.opts["serve"] else ""

    def _advice(self) -> str:
        t = self.store.table(self.scope, self.kind)
        if t is None or t["n"] < self.opts["min_rows"] or not self.store.kind_ready(self.scope):
            return ""
        adv = advise(t, self.feats)
        self.trace["state"] = adv["state"]
        if adv["state"] in ("none", "pending"):
            return ""
        if adv["state"] == "advice" and adv.get("rule") is None and not adv.get("vetoed") and not (
                t["rules"] or t["avoid"]):
            return ""
        sig = json.dumps([adv["state"], adv.get("decision"), adv.get("rule"),
                          sorted(v["id"] for v in adv.get("vetoed") or []),
                          sorted(u["id"] for u in adv.get("unless") or [])])
        if sig == self.last_sig:
            return ""
        self.last_sig = sig
        failed = [v["decision"] for v in adv.get("vetoed") or []]
        self.advised = {"state": adv["state"], "decision": adv.get("decision"),
                        "rule": adv.get("rule") or (t.get("default_id") if adv["state"] == "advice" else None),
                        "version": next((g["version"] for g in t["rules"] if g["id"] == adv.get("rule")),
                                        t.get("default_version", 1)), "kind": self.kind}
        untried: list[str] = []
        suggested = None
        explore = False
        if adv["state"] == "unsettled":
            # one exploration budget per unsettled situation: named by its best-evidenced condition
            main = max((v for v in adv["vetoed"] if v["when"]), key=lambda v: (v["n"], v["id"]), default=adv["vetoed"][0])
            key = self.kind + "::" + main["id"]
            here = failed_here(self.store.kind_rows(self.scope).get(self.kind, []), adv["vetoed"])
            failed = list(here)
            untried = [d for d in self.store.alternatives(self.scope) if d not in failed]
            prop = next((p for p in t.get("proposals") or [] if p["decision"] not in failed
                         and conj(p["when"], self.feats) is True), None)
            ranked = [d for v in sorted(adv["vetoed"], key=lambda v: -v["n"])
                      for d in (self.store.state.get("trials") or {}).get(v["id"], []) if d not in failed]
            suggested = ranked[0] if ranked else (prop["decision"] if prop else None)
            if suggested is None:   # analogy: the same field settled another situation of this kind
                fs = {p["f"] for v in adv["vetoed"] for p in v["when"] if p["op"] == "eq"}
                ana = [g for g in t["rules"] if g["decision"] not in failed and len(g["when"]) == len(fs) > 0
                       and all(p["op"] == "eq" and p["f"] in fs for p in g["when"])]
                if ana:
                    suggested = max(ana, key=lambda g: g["support"]["full"])["decision"]
            st = self.store.state["explore"].setdefault(key, {"shown": 0, "trials": 0, "found": 0})
            explore = self.learn and bool(self.opts["explore"]) and st["trials"] < int(self.opts["max_explore"])
            if self.learn:
                st["shown"] += 1
                self.advised["explore"] = {"key": key, "failed": sorted(set(failed)), "suggested": suggested,
                                           "offered": explore}
        text = advice_text(t, adv, serving=self.learn, explore=explore, untried=untried, suggested=suggested,
                           max_tokens=self.opts["advice_tokens"])
        if adv["state"] == "unsettled":
            extra = sorted(set(failed) - {v["decision"] for v in adv["vetoed"]})
            if extra:
                text += " Also scored 0 here: " + ", ".join(extra) + "."
        self._emit("note", adv["state"], text)
        return text


__all__ = ["PolicyPlugin"]
