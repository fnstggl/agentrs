"""Versioned store of uncertain executable hypotheses.

An entry keeps the ordered program tree, its typed slots, what each slot was bound to (constants and the ROLE that
constant played in the demonstrations), a precondition learned from counterexamples, supporting and conflicting tasks,
provenance and use statistics. Entries are never deleted: `retire` makes an entry inactive, `restore` brings it back,
and every change is appended to the log with the evidence that caused it.

Kinds: exact (no slots) | template (constants are slots) | fragment (grid -> grid part with a hole, used as a macro).
"""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import templates as T
from ..ws.program import names, size


# ---------------------------------------------------------------------------------------------------- roles


def color_roles(task) -> dict:
    """color literal -> set of roles it plays in the demonstrations (inputs/outputs only)."""
    ins = [set(np.unique(g).tolist()) for g in task.demo_in]
    outs = [set(np.unique(g).tolist()) for g in task.demo_out]
    roles: dict = {f"c{c}": set() for c in task.colors()}
    for c in range(10):
        k = f"c{c}"
        if k not in roles:
            continue
        if all(c in o and c not in i for i, o in zip(ins, outs)):
            roles[k].add("added")
        if all(c in i and c not in o for i, o in zip(ins, outs)):
            roles[k].add("removed")
        if all(c in i for i in ins):
            roles[k].add("always_in")
        if all(c in o for o in outs):
            roles[k].add("always_out")
        gain = [int((y == c).sum()) - int((x == c).sum()) for x, y in zip(task.demo_in, task.demo_out)]
        if all(g > 0 for g in gain):
            roles[k].add("grows")
        if all(g < 0 for g in gain):
            roles[k].add("shrinks")
        if all(int(np.bincount(x.ravel(), minlength=10).argmax()) == c for x in task.demo_in):
            roles[k].add("background")
        roles[k].add("lit" + k)                       # the literal value itself is a (weak) role
    return roles


@dataclass
class Hyp:
    hid: int
    kind: str
    tree: tuple
    first: dict = field(default_factory=dict)          # slot -> constant of the originating program
    roles: dict = field(default_factory=dict)          # slot -> Counter(role or constant)
    pre: list = field(default_factory=list)            # [(feature index, low, high)]: applies only inside the box
    feats: list = field(default_factory=list)          # features of supporting tasks
    support: list = field(default_factory=list)
    counter: list = field(default_factory=list)        # tasks where it fitted the demonstrations but was wrong
    cfeats: list = field(default_factory=list)
    prov: dict = field(default_factory=dict)
    tries: int = 0
    hits: int = 0
    evals: int = 0
    status: str = "probation"                          # probation | active | inactive
    version: int = 0
    parent: int | None = None
    values: dict = field(default_factory=dict)         # structural slot -> observed sub-expressions (typed holes)
    proposers: list = field(default_factory=list)      # tasks whose programs were merged to propose this entry
    seen: dict = field(default_factory=dict)           # slot -> Counter(constant) over supporting tasks

    def applies(self, f: np.ndarray) -> bool:
        return all(lo <= f[j] <= hi for j, lo, hi in self.pre)

    def n_bindings(self, dom: dict) -> int:
        n = 1
        for s in T.slots(self.tree):
            n *= max(1, len(dom[s[1]]))
        return n


class Store:
    def __init__(self):
        self.items: list[Hyp] = []
        self.index: dict = {}                          # (kind, tree) -> hid
        self.log: list[dict] = []
        self.clock = 0

    def __len__(self):
        return len(self.items)

    def active(self, kinds=("exact", "template", "fragment")) -> list:
        return [h for h in self.items if h.status != "inactive" and h.kind in kinds]

    def note(self, what: str, h: Hyp, **ev) -> None:
        self.log.append({"t": self.clock, "what": what, "hid": h.hid, "version": h.version, **ev})

    # ---- writing
    def add(self, kind: str, tree: tuple, first: dict, uid: str, feats, roles: dict, prov: dict | None = None,
            parent: int | None = None) -> Hyp:
        """Insert or reinforce. The same structure from another task adds support and role evidence, not a copy."""
        key = (kind, tree)
        if key in self.index:
            h = self.items[self.index[key]]
            if uid not in h.support:
                h.support.append(uid)
                h.feats.append(np.asarray(feats))
                self._roles(h, first, roles)
                if h.status == "inactive":
                    h.status = "probation"
                    self.note("restore", h, uid=uid)
                elif h.status == "probation" and (len(h.support) >= 2 or (h.proposers and uid not in h.proposers)):
                    h.status = "active"
                    self.note("promote", h, uid=uid)
            return h
        h = Hyp(len(self.items), kind, tree, dict(first), {s: Counter() for s in T.slots(tree)}, [], [np.asarray(feats)],
                [uid], prov=dict(prov or {}), parent=parent)
        self._roles(h, first, roles)
        self.items.append(h)
        self.index[key] = h.hid
        self.note("create", h, uid=uid, kind=kind, size=size(tree))
        return h

    @staticmethod
    def _roles(h: Hyp, bind: dict, roles: dict) -> None:
        for s, v in bind.items():
            if s in h.roles:
                h.seen.setdefault(s, Counter())[v] += 1
                if isinstance(v, tuple):
                    v = v[0] if len(v) == 1 else v
                h.roles[s].update(roles.get(v, set()) if (s[1] == "C" and not isinstance(v, tuple)) else [v])

    def generalize(self, h: Hyp, uid: str, feats, types: dict, max_holes: int = 2, max_new: int = 2) -> list:
        """Merge the entry just written with structurally close entries from OTHER tasks into parents with typed
        holes. A parent stays on probation until it solves a task that did not propose it."""
        if h.kind != "template" or h.values:
            return []
        out = []
        cands = []
        for g in self.items:
            if g.kind != "template" or g.hid == h.hid or g.status == "inactive" or g.values:
                continue
            m = T.lgg(g.tree, h.tree, types)
            if m is None:
                continue
            tree, holes = m
            struct = [s for s, (a, b) in holes.items() if not (a[0][0] == "?" and b[0][0] == "?")]
            conc = sum(1 for n in names(tree) if n[0] != "?" and n != "x")
            if not struct or len(struct) > max_holes or conc < 2:
                continue
            cands.append((len(struct), -conc, g.hid, tree, holes, struct))
        for _, _, gid, tree, holes, struct in sorted(cands, key=lambda c: c[:3])[:max_new]:
            g = self.items[gid]
            tree, ren = T.canonical(tree)

            def concrete(v, src):
                return T.fill(v, src.first) if T.slots(v) else v
            vals = {ren[s]: [concrete(holes[s][0], g), concrete(holes[s][1], h)] for s in struct}
            first = {ren[s]: (concrete(b, h) if s in struct else h.first.get(b[0])) for s, (a, b) in holes.items()}
            key = ("template", tree)
            if key in self.index:
                p = self.items[self.index[key]]
                for s, vs in vals.items():
                    p.values.setdefault(s, [])
                    p.values[s] += [v for v in vs if v not in p.values[s]]
                continue
            p = Hyp(len(self.items), "template", tree, first, {s: Counter() for s in T.slots(tree)}, [],
                    [np.asarray(feats), *g.feats[:3]], [], prov={"source": "generalize", "from": [gid, h.hid]}, parent=gid,
                    values=vals, proposers=sorted(set(g.support + h.support)))
            for s, vs in vals.items():
                for v in vs:
                    p.roles[s][v[0] if len(v) == 1 else v] += 1
            for s, (a, b) in holes.items():
                if s not in struct:
                    for src, v in ((g, a[0]), (h, b[0])):
                        p.roles[ren[s]].update(src.roles.get(v, Counter()))
            self.items.append(p)
            self.index[key] = p.hid
            self.note("generalize", p, uid=uid, merged=[gid, h.hid], holes=len(struct))
            out.append(p)
        return out

    # ---- revision
    def conflict(self, h: Hyp, uid: str, feats) -> None:
        """Demo-consistent under some binding, but refuted by permitted verification."""
        if uid not in h.counter:
            h.counter.append(uid)
            h.cfeats.append(np.asarray(feats))
            self.note("counterexample", h, uid=uid)

    def specialize(self, h: Hyp) -> bool:
        """Narrow the precondition: the single-feature interval over the supports that excludes most counterexamples
        while keeping every support. Returns False if no feature separates them."""
        if not h.cfeats or not h.feats:
            return False
        F, N = np.array(h.feats), np.array(h.cfeats)
        lo, hi = F.min(0), F.max(0)
        out = ((N < lo - 1e-9) | (N > hi + 1e-9)).sum(0)
        span = np.maximum(hi - lo, 1e-3)
        gap = np.where(N < lo, lo - N, np.where(N > hi, N - hi, 0)).mean(0) / span
        j = int(np.lexsort((gap, out))[-1])
        if out[j] == 0:
            return False
        h.pre = [c for c in h.pre if c[0] != j] + [(j, float(lo[j]) - 1e-6, float(hi[j]) + 1e-6)]
        h.version += 1
        self.note("specialize", h, feature=j, low=float(lo[j]), high=float(hi[j]), excluded=int(out[j]))
        return True

    def relax(self, h: Hyp, feats) -> None:
        """A verified success outside the precondition widens it."""
        f = np.asarray(feats)
        new = [(j, min(lo, float(f[j]) - 1e-6), max(hi, float(f[j]) + 1e-6)) for j, lo, hi in h.pre]
        if new != h.pre:
            h.pre = new
            h.version += 1
            self.note("relax", h)

    def retire(self, h: Hyp, why: str) -> None:
        if h.status != "inactive":
            h.status = "inactive"
            self.note("retire", h, why=why)

    def clone(self) -> "Store":
        return copy.deepcopy(self)

    # ---- reading
    @staticmethod
    def settled(h: Hyp, min_support: int = 2) -> dict:
        """Slots whose constant was the same in every supporting task (at least `min_support`): the minimal hypothesis
        keeps them fixed. A slot opens again as soon as one support disagrees."""
        out = {}
        if len(h.support) >= min_support:
            for s in T.slots(h.tree):
                vals = h.seen.get(s, Counter())
                if len(vals) == 1 and s not in h.values:
                    out[s] = next(iter(vals))
        return out

    def slot_values(self, h: Hyp, dom: dict, roles: dict, leaves: dict | None = None) -> dict:
        """Slot -> candidate values, best first: values whose role in the current demonstrations matches the roles the
        slot had in earlier tasks; ties keep the domain order."""
        out = {}
        leaves = leaves or {}
        for s in T.slots(h.tree):
            cnt = h.roles.get(s, Counter())
            if s in h.values or s[1] not in dom:          # typed hole: observed parts first, then the type's leaves
                obs = sorted(h.values.get(s, []), key=lambda v: -cnt[v[0] if len(v) == 1 else v])
                out[s] = obs + [v for v in leaves.get(s[1], []) if v not in obs]
                continue
            tot = sum(cnt.values()) or 1
            vals = list(dom[s[1]])
            if s[1] == "C":
                sc = [sum(cnt[r] * (0.25 if r.startswith("lit") else 1.0) for r in roles.get(v, ())) / tot for v in vals]
            else:
                sc = [cnt[v] / tot for v in vals]
            out[s] = [vals[i] for i in sorted(range(len(vals)), key=lambda i: (-sc[i], i))]
        return out
