"""Generalizable Mechanism Learning (GML) for Continual-ARC: mechanism schemas, their verification and grounding.

A MECHANISM SCHEMA is not a task's solution. It is an executable, parameterised, falsifiable claim about a CLASS of
transformations, written in terms of roles (objects, background, markers, lines, regions, symmetry axes ...) whose
task-specific values (colours, sizes, directions, counts, which object plays which role) are PARAMETERS inferred
from example pairs:

    infer(pairs) -> params (a JSON-able dict) or None     # None: the mechanism does not explain these pairs
    apply(grid, params) -> grid

    M_e = Instantiate(M_abstract, theta_e): an unfamiliar task is explained by an old mechanism with NEW parameters.

Verification (sandbox only; the finite-suite results are evidence, not a proof of semantic correctness):
  * contract       infer(all pairs of the origin suite) reproduces every pair;
  * generalisation leave-one-out on the origin suite: infer(pairs without i) predicts pair i (parameters really are
                   inferred from data, not memorised);
  * specificity    on the suites of the OTHER tasks met: how many it claims to explain fully (a mechanism that
                   explains every task is vacuous; one that explains a few is a candidate shared mechanism).

Grounding on a new task (free: sandbox only): infer on the new examples, apply to their inputs, and score how much of
the transformation is explained (``score_pairs``): a likelihood proxy P(D | H). The ranking posterior adds a prior
from the schema's own record (verification and measured transfer), the "prior over mechanisms" that experience moves.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

FORMAT = "swm3.gml/1"
NAME = re.compile(r"^[a-z][a-z0-9_]{2,40}$")


def mech_id(code: str) -> str:
    return "m" + hashlib.sha256(code.encode()).hexdigest()[:8]


def harness(code: str, pairs: list[list[Any]] | None, *, loo: int | None = None) -> str:
    """A ``transform(grid)`` program: the schema's code, the fitting pairs, ``apply(grid, infer(pairs))``."""
    fit = [p for i, p in enumerate(pairs or []) if i != loo]
    return (f"{code.rstrip()}\n\n_PAIRS = {json.dumps(fit)}\n\n"
            "def transform(grid):\n"
            "    params = infer([[p[0], p[1]] for p in _PAIRS])\n"
            "    if params is None:\n"
            "        raise ValueError('mechanism does not apply: infer returned None')\n"
            "    return apply(grid, params)\n")


def library_entry(alias: str, code: str) -> str:
    """The schema as two callable functions ``<alias>_infer(pairs)``, ``<alias>_apply(grid, params)`` (its own
    helpers stay local to a factory, so schemas never collide)."""
    body = "\n".join("    " + ln if ln.strip() else ln for ln in code.rstrip().splitlines())
    return (f"def _gml_{alias}():\n{body}\n    return infer, apply\n\n"
            f"{alias}_infer, {alias}_apply = _gml_{alias}()")


def pair_score(x: Any, want: Any, got: Any) -> float:
    """How much of one example's transformation a prediction explains, in [0, 1] (1: exact).
    Same shape as the input: the share of CHANGED cells it gets right, minus unchanged cells it wrongly changes (so
    the identity scores 0, not the share of cells that happen to stay); other shapes: cell accuracy if the shape
    matches, else 0."""
    if got is None:
        return 0.0
    if got == want:
        return 1.0
    if len(got) != len(want) or len(got[0]) != len(want[0]):
        return 0.0
    cells = [(r, c) for r in range(len(want)) for c in range(len(want[0]))]
    if len(x) == len(want) and len(x[0]) == len(want[0]):
        changed = [(r, c) for r, c in cells if x[r][c] != want[r][c]]
        if not changed:
            return 0.0
        hit = sum(1 for r, c in changed if got[r][c] == want[r][c])
        spoil = sum(1 for r, c in cells if x[r][c] == want[r][c] and got[r][c] != want[r][c])
        return max(0.0, (hit - spoil) / len(changed))
    return sum(1 for r, c in cells if got[r][c] == want[r][c]) / len(cells)


def score_pairs(pairs: list[list[Any]], outs: list[tuple[Any, str | None]]) -> dict[str, Any]:
    per = [pair_score(p[0], p[1], g if e is None else None) for p, (g, e) in zip(pairs, outs)]
    errs = [e for _, e in outs if e is not None]
    return {"score": round(sum(per) / len(per), 4) if per else 0.0, "exact": sum(1 for s in per if s == 1.0),
            "n": len(per), "full": bool(per) and all(s == 1.0 for s in per),
            "applies": not any("does not apply" in (e or "") for e in errs), "err": errs[0][:160] if errs else None}


class MechanismStore:
    """``{"format", "mechs": {id: schema}}``; a schema: id, alias, name, roles, relations, params (text), invariants,
    applicability, falsifiers, code, origin (task alias), t, evidence {contract, loo [ok, n], cross_full [aliases]},
    transfer {tried, full, shown, helped}."""

    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.state = json.loads(json.dumps(state)) if state else {"format": FORMAT, "mechs": {}}

    def mechs(self) -> list[dict[str, Any]]:
        return list(self.state["mechs"].values())

    def add(self, schema: dict[str, Any]) -> str:
        mid = mech_id(schema["code"])
        if mid in self.state["mechs"]:            # the same mechanism abstracted from another task: more provenance
            old = self.state["mechs"][mid]
            old.setdefault("origins", [old.get("origin")]).append(schema.get("origin"))
            return mid
        schema = {**schema, "id": mid, "alias": schema.get("alias") or f"mech{len(self.state['mechs']) + 1}"}
        schema.setdefault("transfer", {"tried": 0, "full": 0, "shown": 0, "helped": 0})
        self.state["mechs"][mid] = schema
        return mid

    def log_prior(self, m: dict[str, Any]) -> float:
        """Prior weight of a schema before the new task's evidence: its verification and its measured transfer
        record (Beta(1, 1) over 'explains a task it is tried on')."""
        ev, tr = m.get("evidence") or {}, m.get("transfer") or {}
        ok, n = (ev.get("loo") or [0, 0])
        gen = (1 + ok) / (2 + n)
        utility = (1 + tr.get("full", 0) + tr.get("helped", 0)) / (2 + tr.get("tried", 0))
        vacuous = 1.0 / (1 + len(ev.get("cross_full") or []) ** 2) if len(ev.get("cross_full") or []) > 3 else 1.0
        return math.log(gen) + math.log(utility) + math.log(vacuous)

    def library(self, ids: list[str]) -> str:
        return "\n\n".join(library_entry(self.state["mechs"][i]["alias"], self.state["mechs"][i]["code"])
                           for i in ids)

    def describe(self, m: dict[str, Any], fit: dict[str, Any]) -> str:
        how = (f"reproduces {fit['exact']} of {fit['n']} examples exactly; explains {round(100 * fit['score'])}% of "
               "the changes" if fit.get("applies") else "its parameter inference REJECTS these examples")
        return (f"- {m['alias']} ({m['name']}; {how}).\n  Roles: {m.get('roles', '')}\n  Relations: "
                f"{m.get('relations', '')}\n  Parameters: {m.get('params', '')}\n  Applies when: "
                f"{m.get('applicability', '')}\n  Call: {m['alias']}_infer(pairs) -> params or None; "
                f"{m['alias']}_apply(grid, params) -> grid")


__all__ = ["MechanismStore", "harness", "library_entry", "pair_score", "score_pairs", "mech_id", "FORMAT"]
