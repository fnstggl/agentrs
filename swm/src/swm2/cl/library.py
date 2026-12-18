"""Executable abstraction library: the persistent state through which experience enters COMPUTATION.

An entry is a verified, named Python function that later programs (the model's or the search's) can call:
  stage  -- ``def name(grid, **params) -> grid`` with a finite parameter DOMAIN per parameter (a literal list or the
            string "colour"); usable by the model-free composition search and by the model.
  helper -- ``def name(grid, ...) -> value`` (a query such as the objects of a grid); usable by the model.
Entries may call earlier entries (hierarchy); ``closure`` resolves dependencies. Every entry keeps the statistics
credit assignment needs: in which tasks' verified programs it was used, how often it was shown and not used, how
often the composition search found a solution with it, and its origin task (so transfer to OTHER tasks, the
quantity that predicts generality, is counted separately from reuse on its own task).
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

NAME = re.compile(r"^[a-z_][a-z0-9_]{1,48}$")
DEF = re.compile(r"^def\s+([a-z_][a-z0-9_]*)\s*\(", re.M)


def norm_code(code: str) -> str:
    lines = [ln.split("#")[0].rstrip() for ln in code.splitlines()]
    return "\n".join(ln for ln in lines if ln.strip())


class Library:
    def __init__(self, entries: list[dict[str, Any]] | None = None) -> None:
        self.entries: dict[str, dict[str, Any]] = {}
        for e in entries or []:
            self.entries[e["name"]] = e

    # ------------------------------------------------------------------ persistence
    def export(self) -> dict[str, Any]:
        return {"entries": list(self.entries.values())}

    @classmethod
    def load(cls, obj: dict[str, Any] | None) -> "Library":
        return cls([dict(e) for e in (obj or {}).get("entries", [])])

    def copy(self) -> "Library":
        return Library.load(json.loads(json.dumps(self.export())))

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.export(), sort_keys=True).encode()).hexdigest()

    def __len__(self) -> int:
        return len(self.entries)

    # ------------------------------------------------------------------ structure
    def deps_of(self, code: str, own: str = "") -> list[str]:
        # any reference counts: a function passed as a value (apply_rule(grid, seg, pred, act)) is a dependency too
        return [n for n in self.entries if n != own and re.search(rf"\b{n}\b", code)]

    def closure(self, names: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()

        def visit(n: str) -> None:
            if n in seen or n not in self.entries:
                return
            seen.add(n)
            for d in self.entries[n].get("deps", []):
                visit(d)
            out.append(n)
        for n in names:
            visit(n)
        return out

    TYPED = ("objects", "predicate", "action")

    def source(self, names: list[str] | None = None) -> str:
        names = self.closure(list(self.entries) if names is None else names)
        if any(n.startswith("objects_by_colour_") for n in self.entries):  # base segmenters depend on each other
            names = self.closure(["objects_by_colour_4"] + names)
        src = "\n\n".join(self.entries[n]["code"].rstrip() for n in names)
        if any(e["kind"] in self.TYPED for e in self.entries.values()):
            from .objrule import COMBINATORS
            src = COMBINATORS.strip() + "\n\n" + src
        return src

    def stages(self) -> list[dict[str, Any]]:
        return [e for e in self.entries.values() if e["kind"] == "stage"]

    def api(self, names: list[str]) -> str:
        rows = []
        for n in names:
            e = self.entries[n]
            head = e["code"].strip().splitlines()[0].rstrip(":").replace("def ", "", 1)
            dom = ""
            if e["kind"] != "helper" and e.get("domain"):
                dom = "  params: " + ", ".join(f"{k} in {v if v != 'colour' else 'colours 0-9'}"
                                               for k, v in e["domain"].items())
            kind = "" if e["kind"] in ("stage", "helper") else f"[{e['kind']}] "
            rows.append(f"- {kind}{head}: {e.get('doc', '')}{dom}")
        if any(self.entries[n]["kind"] in self.TYPED for n in names):
            rows.append("- apply_rule(grid, objects_fn, predicate_fn, action_fn, op={}, pp={}, ap={}, negate=False): "
                        "for each object of objects_fn(grid, **op) with predicate_fn(obj, objs, grid, **pp) (or not, "
                        "if negate), out = action_fn(out, obj, objs, **ap); returns out")
            rows.append("- select_crop(grid, objects_fn, predicate_fn, op={}, pp={}, negate=False): the bounding-box "
                        "crop of the single object with the predicate")
        return "\n".join(rows)

    # ------------------------------------------------------------------ admission
    def unique_name(self, name: str) -> str:
        base = name if NAME.match(name or "") else "fn"
        n, k = base, 2
        while n in self.entries:
            n, k = f"{base}_{k}", k + 1
        return n

    def find_same(self, sig: str) -> str | None:
        return next((n for n, e in self.entries.items() if e.get("sig") == sig), None)

    def admit(self, e: dict[str, Any], *, origin: str, step: int) -> tuple[str, bool]:
        """-> (name, new?). Same behaviour signature as an existing entry: the existing entry gains a provenance."""
        same = self.find_same(e["sig"])
        if same:
            if origin not in self.entries[same]["origins"]:
                self.entries[same]["origins"].append(origin)
            return same, False
        name = e["name"]
        self.entries[name] = {"name": name, "kind": e["kind"], "doc": e.get("doc", "")[:200], "code": e["code"],
                              "domain": e.get("domain") or {}, "deps": self.deps_of(e["code"], name),
                              "origins": [origin], "step": step, "sig": e["sig"],
                              "stats": {"shown": 0, "used": 0, "used_tasks": [], "search_hits": 0}}
        return name, True


__all__ = ["Library", "norm_code", "DEF", "NAME"]
