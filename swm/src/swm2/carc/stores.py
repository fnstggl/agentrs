"""The persistent state of the Continual-ARC adapter: three small stores in one JSON-serialisable dict.

  * ``skills``    -- one executable program per task name (the name the environment shows for a task), each VERIFIED
                     by running it in the sandbox on every example pair seen for that task. An entry carries a
                     one-line description of the rule, a mechanical signature of the task's examples (``features``),
                     the helper code it was verified with, its use record (uses / hits / misses) and a status:
                     ``ok`` or ``stale`` (it gave a wrong answer on a later instance and has not been repaired);
  * ``demos``     -- the example pairs bought for each task (at most ``DEMOS_PER_TASK``): the free check for any
                     later program of that task;
  * ``negs``      -- negative constraints per task: (input, an answer the environment judged WRONG for it), kept for
                     inputs whose right output is not known. Together with ``demos`` (bought pairs and inputs whose
                     submitted output was confirmed) this is the task's SUITE: a program is consistent when it
                     reproduces every pair and returns none of the answers judged wrong;
  * ``ens``       -- the ensemble per task: up to K programs derived independently, each consistent with the suite
                     (``skills`` holds the first of them, with the use record); ``status``: ``unsolved`` for a task
                     that has a suite but no consistent program (nothing unverified is ever stored as a program);
  * ``knowledge`` -- what is NOT tied to one task: ``helpers`` (functions abstracted from verified programs; admitted
                     only when a program rewritten to call them still reproduces every example of its task) and
                     ``concepts`` (kinds of transformation met, with the approach that worked), token-bounded.

Every entry carries ``t``, the stream position it was last written / verified at. The stores start EMPTY: nothing
about any task family is built in.
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any

FORMAT = "swm3.carc/1"
DEMOS_PER_TASK = 12
NEGS_PER_TASK = 6
HELPERS_MAX = 24
HELPER_LINES_MAX = 60
CONCEPTS_MAX = 24
CONCEPT_CHARS = 320
DESC_CHARS = 300
_NAME = re.compile(r"^[a-z_][a-z0-9_]{2,40}$")


def approx_tokens(text: str) -> int:
    return len(text) // 3 + 1


def features(pairs: list[list[Any]]) -> dict[str, Any]:
    """A mechanical signature of a task from its example pairs: only what can be counted on the grids."""
    if not pairs:
        return {}
    f: dict[str, Any] = {}
    shapes = [((len(i), len(i[0])), (len(o), len(o[0]))) for i, o in pairs]
    f["same_shape"] = all(a == b for a, b in shapes)
    f["out_shape_fixed"] = len({b for _, b in shapes}) == 1 and len(pairs) > 1
    ratios = {(b[0] / a[0], b[1] / a[1]) for a, b in shapes}
    f["ratio"] = [round(x, 3) for x in next(iter(ratios))] if len(ratios) == 1 else None
    f["out_smaller"] = all(b[0] * b[1] < a[0] * a[1] for a, b in shapes)
    f["out_larger"] = all(b[0] * b[1] > a[0] * a[1] for a, b in shapes)
    cin = [set(c for r in i for c in r) for i, _ in pairs]
    cout = [set(c for r in o for c in r) for _, o in pairs]
    f["new_values"] = any(b - a for a, b in zip(cin, cout))
    f["values_lost"] = all(a - b for a, b in zip(cin, cout))
    f["n_values_in"] = min(5, round(sum(map(len, cin)) / len(cin)))
    if f["same_shape"]:
        changed = [sum(x != y for ri, ro in zip(i, o) for x, y in zip(ri, ro)) / (len(i) * len(i[0])) for i, o in pairs]
        m = sum(changed) / len(changed)
        f["changed"] = "few" if m < 0.1 else "some" if m < 0.4 else "most"
    return f


def similarity(a: dict[str, Any], b: dict[str, Any]) -> float:
    keys = set(a) | set(b)
    return sum(1 for k in keys if k in a and k in b and a[k] == b[k]) / len(keys) if keys else 0.0


def helper_signature(code: str, name: str) -> str:
    m = re.search(rf"^def\s+{re.escape(name)}\s*\((.*?)\)\s*(?:->[^:]+)?:", code, re.M | re.S)
    return f"{name}({' '.join(m.group(1).split()) if m else '...'})"


class CarcStores:
    def __init__(self, state: dict[str, Any] | None = None, *, knowledge_budget: int = 1500) -> None:
        self.knowledge_budget = int(knowledge_budget)
        self.state: dict[str, Any] = copy.deepcopy(state) if state else self.empty()
        for k in ("negs", "ens", "status"):
            self.state.setdefault(k, {})

    @staticmethod
    def empty() -> dict[str, Any]:
        return {"format": FORMAT, "t": 0, "skills": {}, "demos": {}, "knowledge": {"helpers": {}, "concepts": {}},
                "retired": 0, "negs": {}, "ens": {}, "status": {}}

    def wipe(self) -> None:
        self.state = self.empty()

    def export(self) -> dict[str, Any]:
        return copy.deepcopy(self.state)

    def bytes(self) -> int:
        return len(json.dumps(self.state, separators=(",", ":")))

    # ------------------------------------------------------------------ demos
    def demos(self, task: str) -> list[list[Any]]:
        return [list(p) for p in self.state["demos"].get(task, [])]

    def add_demos(self, task: str, pairs: list[list[Any]]) -> None:
        have = self.state["demos"].setdefault(task, [])
        seen = {json.dumps(p[0]) for p in have}
        for p in pairs:
            k = json.dumps(p[0])
            if k not in seen and len(have) < DEMOS_PER_TASK:
                have.append([p[0], p[1]])
                seen.add(k)

    # ------------------------------------------------------------------ negative constraints, ensembles
    def negs(self, task: str) -> list[list[Any]]:
        return [list(p) for p in self.state["negs"].get(task, [])]

    def add_negs(self, task: str, pairs: list[list[Any]]) -> None:
        have = self.state["negs"].setdefault(task, [])
        seen = {json.dumps(p) for p in have}
        for p in pairs:
            if json.dumps(p) not in seen and len(have) < NEGS_PER_TASK:
                have.append([p[0], p[1]])
                seen.add(json.dumps(p))

    def ensemble(self, task: str) -> list[dict[str, Any]]:
        return [dict(m) for m in self.state["ens"].get(task, [])]

    def put_ensemble(self, task: str, members: list[dict[str, Any]], *, n_demos: int) -> None:
        """``members``: programs the caller has just verified against the task's whole suite (never anything else).
        An empty list marks the task ``unsolved``: its suite is kept, no program is."""
        t = self.state["t"]
        if not members:
            self.state["ens"].pop(task, None)
            if self.state["skills"].pop(task, None) is not None:
                self.state["retired"] += 1
            self.state["status"][task] = "unsolved"
            return
        self.state["ens"][task] = [{"program": m["program"], "lib": m.get("lib") or "",
                                    "desc": " ".join(str(m.get("desc") or "").split())[:DESC_CHARS],
                                    "origin": str(m.get("origin") or "derived"), "t": t} for m in members]
        self.state["status"][task] = "ok"
        first = members[0]
        old = self.state["skills"].get(task)
        if old and old.get("program") == first["program"]:
            old.update(status="ok", t_verified=t, n_demos=int(n_demos), features=features(self.demos(task)))
        else:
            self.put_skill(task, program=first["program"], lib=first.get("lib") or "", desc=first.get("desc") or "",
                           n_demos=n_demos, origin=str(first.get("origin") or "derived"))

    # ------------------------------------------------------------------ skills
    def skill(self, task: str) -> dict[str, Any] | None:
        return self.state["skills"].get(task)

    def put_skill(self, task: str, *, program: str, lib: str, desc: str, n_demos: int, origin: str) -> None:
        t = self.state["t"]
        old = self.state["skills"].get(task) or {}
        if old and old.get("program") != program:
            self.state["retired"] += 1
        self.state["skills"][task] = {
            "program": program, "lib": lib, "desc": " ".join(desc.split())[:DESC_CHARS],
            "features": features(self.demos(task)), "n_demos": int(n_demos), "t": t, "t_verified": t,
            "origin": origin, "uses": int(old.get("uses", 0)), "hits": int(old.get("hits", 0)),
            "misses": int(old.get("misses", 0)), "versions": int(old.get("versions", 0)) + 1, "status": "ok"}

    def record_use(self, task: str, hit: bool) -> None:
        e = self.state["skills"].get(task)
        if not e:
            return
        e["uses"] += 1
        if hit:
            e["hits"] += 1
            e["t_verified"] = self.state["t"]
        else:
            e["misses"] += 1
            if task not in self.state["ens"]:  # (the ensemble learner re-verifies and rewrites its members itself)
                e["status"] = "stale"
                e["stale_t"] = self.state["t"]

    def revive(self, task: str, n_demos: int) -> None:
        """A stale skill reproduced every example, new ones included, and its answer was judged correct."""
        e = self.state["skills"].get(task)
        if e:
            e.update(status="ok", t_verified=self.state["t"], n_demos=int(n_demos), features=features(self.demos(task)))
            e["uses"] += 1
            e["hits"] += 1

    def related(self, feats: dict[str, Any], exclude: str, k: int = 2) -> list[tuple[str, dict[str, Any]]]:
        """The ``k`` verified skills of OTHER tasks whose example signature is closest (ties: most recently verified)."""
        cands = [(similarity(feats, e.get("features") or {}), e["t_verified"], name, e)
                 for name, e in self.state["skills"].items() if name != exclude and e["status"] == "ok"]
        cands.sort(key=lambda x: (-x[0], -x[1]))
        return [(name, e) for s, _, name, e in cands[:k] if s >= 0.5]

    # ------------------------------------------------------------------ knowledge
    def lib_source(self) -> str:
        """All admitted helpers as one source text (defined before a program at run time)."""
        return "\n\n".join(h["code"].rstrip() for h in self.state["knowledge"]["helpers"].values())

    def check_helper(self, name: str, code: str) -> str | None:
        if not _NAME.match(name or ""):
            return "bad helper name"
        if name == "transform" or f"def {name}(" not in code.replace(" (", "("):
            return "the code does not define the named function"
        if len(code.splitlines()) > HELPER_LINES_MAX:
            return "too long"
        if re.search(r"^\s*(import|from)\s+(os|sys|subprocess|socket|shutil|pathlib)\b", code, re.M):
            return "imports a module helpers may not use"
        return None

    def put_helper(self, name: str, code: str, doc: str, origin: str) -> bool:
        helpers = self.state["knowledge"]["helpers"]
        if name in helpers or len(helpers) >= HELPERS_MAX:
            return False                      # an admitted helper is never redefined: verified programs depend on it
        helpers[name] = {"code": code.rstrip(), "doc": " ".join(str(doc).split())[:200], "t": self.state["t"],
                         "origin": origin, "sig": helper_signature(code, name)}
        return True

    def put_concept(self, key: str, text: str) -> None:
        concepts = self.state["knowledge"]["concepts"]
        key = " ".join(str(key).lower().split())[:60]
        text = " ".join(str(text).split())[:CONCEPT_CHARS]
        if not key or not text:
            return
        old = concepts.get(key)
        concepts[key] = {"text": text, "t": self.state["t"], "n": (old["n"] + 1) if old else 1}
        while len(concepts) > CONCEPTS_MAX:   # the least supported, then oldest, goes
            del concepts[min(concepts, key=lambda c: (concepts[c]["n"], concepts[c]["t"]))]

    def render_knowledge(self) -> str:
        """The knowledge text shown when a program is derived ("" when nothing has been learned); within budget."""
        kn = self.state["knowledge"]
        if not kn["helpers"] and not kn["concepts"]:
            return ""
        out = []
        if kn["concepts"]:
            out.append("KINDS OF RULE met in earlier tasks, and what worked (from your own earlier work; the present "
                       "task may or may not be one of them):")
            for key, c in sorted(kn["concepts"].items(), key=lambda kv: (-kv[1]["n"], -kv[1]["t"])):
                out.append(f"- {key} [{c['n']} task(s)]: {c['text']}")
        if kn["helpers"]:
            out.append("HELPERS -- these functions are already defined when your program runs (taken from earlier "
                       "verified programs); call one where it fits instead of rewriting it:")
            for name, h in kn["helpers"].items():
                out.append(f"- {h.get('sig') or name}: {h['doc']}")
        lines: list[str] = []
        for ln in out:
            if approx_tokens("\n".join(lines + [ln])) > self.knowledge_budget:
                break
            lines.append(ln)
        return "\n".join(lines)

    def counts(self) -> dict[str, Any]:
        sk = self.state["skills"].values()
        return {"skills": len(self.state["skills"]), "skills_ok": sum(1 for e in sk if e["status"] == "ok"),
                "skills_stale": sum(1 for e in sk if e["status"] == "stale"),
                "skill_uses": sum(e["uses"] for e in sk), "skill_hits": sum(e["hits"] for e in sk),
                "skill_misses": sum(e["misses"] for e in sk), "skill_versions": sum(e["versions"] for e in sk),
                "tasks_with_demos": len(self.state["demos"]),
                "ensembles": len(self.state["ens"]), "members": sum(len(v) for v in self.state["ens"].values()),
                "tasks_unsolved": sum(1 for v in self.state["status"].values() if v == "unsolved"),
                "negs": sum(len(v) for v in self.state["negs"].values()),
                "demos": sum(len(v) for v in self.state["demos"].values()),
                "helpers": len(self.state["knowledge"]["helpers"]),
                "concepts": len(self.state["knowledge"]["concepts"]),
                "knowledge_tokens": approx_tokens(self.render_knowledge()), "state_bytes": self.bytes()}


__all__ = ["CarcStores", "features", "similarity", "approx_tokens"]
