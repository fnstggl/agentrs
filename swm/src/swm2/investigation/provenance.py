"""Where a change came from and whether it is a change at all (EXECUTION_PRIORITIES 4 and 6, R000003/F8).

``screen`` runs before anything expensive: proposals are compared with the parent and with each other as applied artifacts (canonical form) and, if a probe is
given, by what they compute. ``credit`` gives the proposal learner only what distinct changes earned. ``Lineage`` keeps the causal history of every accepted change.
"""
from __future__ import annotations

import hashlib
import json
import os

CLASSES = {"A": "human-supplied computational primitive", "B": "human-engineered complete solution", "C": "imported external research implementation", "D": "autonomous selection of an existing solution",
           "E": "autonomous adaptation of an existing solution", "F": "autonomous construction of a new computational composition", "G": "autonomous discovery of a new learning procedure",
           "H": "autonomous improvement of a research procedure", "I": "autonomous improvement of subsequent improvement capability"}
NEEDS_TRANSFER, NEEDS_RECURSION = {"F", "G", "H", "I"}, {"I"}


def canonical(x):
    """Applied artifact -> text that does not depend on key order, on names given to it, or on -0.0 / 1 / 1.0."""
    def f(v):
        if isinstance(v, dict):
            return {str(k): f(q) for k, q in sorted(v.items(), key=lambda t: str(t[0])) if k not in ("name", "label", "id")}
        if isinstance(v, (list, tuple)):
            return [f(q) for q in v]
        if isinstance(v, bool) or v is None or isinstance(v, str):
            return v
        return float(f"{float(v):.10g}") + 0.0
    return json.dumps(f(x), sort_keys=True)


def screen(parent, proposals, form=canonical, behave=None):
    """[(kind, representative)] per proposal; kind: 'parent' (identity), 'duplicate' (of an earlier proposal, index given), 'abstain' (None) or 'distinct'."""
    keys = lambda x: (form(x),) + ((behave(x),) if behave else ())
    p, seen, out = keys(parent), {}, []
    for i, q in enumerate(proposals):
        if q is None:
            out.append(("abstain", None))
            continue
        k = keys(q)
        if any(a == b for a, b in zip(k, p)):                                                 # same form or same behaviour as the parent
            out.append(("parent", None))
            continue
        j = next((seen[(n, a)] for n, a in enumerate(k) if (n, a) in seen), None)
        for n, a in enumerate(k):
            seen.setdefault((n, a), i if j is None else j)
        out.append(("distinct", i) if j is None else ("duplicate", j))
    return out


def credit(kinds, gains):
    """What the proposal learner may learn from: the measured gain of distinct changes, exactly zero for abstaining, None (no signal at all) for identities and duplicates."""
    return [g if k == "distinct" else 0.0 if k == "abstain" else None for (k, _), g in zip(kinds, gains)]


def tally(kinds, changed=None, useful=None, transferred=None, cost=None):
    n = lambda *k: sum(x[0] in k for x in kinds)
    return {"proposals": len(kinds), "unique": n("distinct") + (1 if n("parent") else 0), "unique_nonparent": n("distinct"), "parent_copies": n("parent"), "duplicates": n("duplicate"), "abstained": n("abstain"),
            "behaviour_changing": changed, "useful": useful, "transferable": transferred, "cost": cost}


class Lineage:
    """Append-only causal history. A change is refused if it changes nothing, and its class cannot be higher than its evidence."""
    FIELDS = ("start", "information", "generator", "change", "artifact", "validation", "cost", "functional_change", "transfer", "human")

    def __init__(self, path, harness):
        self.path, self.harness = path, harness                                               # digest of trainer, substrate, evaluator and budgets; another one means another lineage

    def rows(self):
        return [json.loads(l) for l in open(self.path)] if os.path.exists(self.path) else []

    def add(self, cls, **f):
        if cls not in CLASSES:
            raise ValueError(cls)
        if set(f) != set(self.FIELDS):
            raise ValueError(f"fields differ from {self.FIELDS}: {set(f) ^ set(self.FIELDS)}")
        if f["artifact"] == f["start"]:
            raise ValueError("the artifact is its parent; nothing to record")
        if cls in "DEFGHI" and f["human"]:
            raise ValueError("human intervention: not an autonomous contribution")
        if cls in NEEDS_TRANSFER and not (f["validation"] or {}).get("independent"):
            raise ValueError(f"class {cls} needs an independent validation")
        if cls in NEEDS_RECURSION and not (f["transfer"] or {}).get("against_frozen_ancestor"):
            raise ValueError("class I needs the comparison with the frozen ancestor")
        old = self.rows()
        if old and old[-1]["harness"] != self.harness:
            raise ValueError("the harness changed: begin a new lineage")
        row = dict(f, cls=cls, harness=self.harness, n=len(old), before=hashlib.sha256(json.dumps(old[-1], sort_keys=True).encode()).hexdigest()[:16] if old else None)
        with open(self.path, "a") as h:
            h.write(json.dumps(row, sort_keys=True) + "\n")
        return row
