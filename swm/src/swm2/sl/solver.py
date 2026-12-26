"""One-budget solver: stored ordered structure first, learned macros next, the unchanged base search with the rest.

    attempt = solver.solve(task, budget, verify=True)     # practice: may use the task's alternative supports
    attempt = solver.solve(task, budget)                  # query: demonstrations and test inputs only

Every evaluation (template execution, macro bodies, base search) is charged to the same budget. With an empty store the
result is exactly the base search. The base distribution can be the innate prior, a frozen L1 state, and optionally
Phase 7's count evidence, so ordered structure is always compared with the same base underneath.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import templates as T
from .context import search_edges
from .enum import Language, search
from .store import Store, color_roles
from ..ng import prior as PR
from ..ws.features import task_features
from ..ws.grid import clear_cache
from ..ws.program import parse, run_safe, to_str


@dataclass
class SolverConfig:
    tpl_share: float = 0.4            # largest share of the budget stored programs may use
    macro_share: float = 0.8          # largest share of the REMAINING budget for the macro language (0: no macros)
    max_macros: int = 12
    settle: bool = True               # macros keep constants fixed that never varied across supporting tasks
    order: str = "near"               # near | freq | learned (reader)
    stop: str = "first"               # first: stop at the first accepted program; budget: spend everything (L1 style)
    max_bind: int = 240
    macro_logw: float = 2.5
    use_pre: bool = True


@dataclass
class Attempt:
    expr: tuple | None = None         # selected program (base language)
    preds: list | None = None
    verified: bool = False
    source: str = "none"              # template | macro | base | none
    hid: int | None = None
    evals: int = 0
    spent: dict = field(default_factory=dict)
    conflicts: list = field(default_factory=list)      # [(hid, binding)] consistent with demos, refuted by verification
    tried: list = field(default_factory=list)          # hids executed on this task
    n_found: int = 0
    cpu: float = 0.0
    feats: np.ndarray | None = None
    near: list = field(default_factory=list)


class Solver:
    def __init__(self, cfg: SolverConfig | None = None, store: Store | None = None, slow=None, scale=None, lang=None):
        self.cfg = cfg or SolverConfig()
        self.store = store if store is not None else Store()      # an empty store is falsy: never replace it
        self.slow = slow                                # frozen L1 state or None (innate prior)
        self.scale = scale                              # feature scale fitted on allowed experience only
        self.lang0 = lang                               # extended language (cycle 3B) or None
        self.reader = None                              # learned ordering (cycle 4)
        self.evidence = None                            # callable(feats) -> count evidence (Phase 7 read), optional
        self.edges = None                               # callable(feats) -> EdgeCounts: relations between operations (cycle 7)
        self.edge_a, self.count_a = 1.0, 2.0
        self.aliases = False                            # keep cheaper equivalents per argument place (cycle 8 check)
        self.two_queues = None                          # language factories: one queue each, interleaved, one budget
        self.task_queue = None                          # callable(task) -> further language for this task, or None (language test)
        self.cache = None                               # uid -> precomputed base search (exact replay, see base_record)

    # ---- base distribution
    def base_language(self, feats) -> Language:
        lang = self.lang0() if self.lang0 is not None else Language()
        if self.slow is not None:
            P = (PR.from_logw(self.slow.recog.task_logw(feats, self.slow.base_logp(), self.slow.cfg.eps_mix))
                 if self.slow.has_recognizer() else PR.from_logw(self.slow.rec_prior_logw()))
        else:
            P = None
        ev = self.evidence(feats) if self.evidence is not None else None
        if ev:
            P = PR.posterior(ev, P if P is not None else PR.innate(), self.count_a)
        if P is not None:
            lang.logw.update(PR.logw(P))
        return lang

    # ---- ordering of stored programs
    def ranking(self, feats) -> list:
        hs = [h for h in self.store.active(("exact", "template")) if not self.cfg.use_pre or h.applies(feats)]
        if not hs:
            return []
        sc = self.scale if self.scale is not None else np.ones(len(feats))
        d = [min(float((((g - feats) * sc) ** 2).mean()) for g in h.feats) for h in hs]
        if self.cfg.order == "freq":
            key = [(-len(h.support), h.hid) for h in hs]
        elif self.cfg.order == "learned" and self.reader is not None:
            nb = self._nb
            rt = [self.reader.rate(h, dd, min(nb(h), self.cfg.max_bind)) for h, dd in zip(hs, d)]
            keep = [i for i, r in enumerate(rt) if r > self.reader.stop_rate]       # worth less than the base search: stop
            keep.sort(key=lambda i: (-rt[i], hs[i].hid))
            return [(hs[i], d[i]) for i in keep]
        else:
            key = [(dd, h.hid) for h, dd in zip(hs, d)]
        o = sorted(range(len(hs)), key=lambda i: key[i])
        return [(hs[i], d[i]) for i in o]

    def macros(self, feats) -> list:
        fr = [h for h in self.store.active(("fragment",)) if not self.cfg.use_pre or h.applies(feats)]
        if not fr:
            return []
        sc = self.scale if self.scale is not None else np.ones(len(feats))

        def rel(h):
            """Evidence that the part recurs, times the search it saves (innate bits of its concrete structure)."""
            return (math.log1p(len(h.support)) + math.log1p(h.hits)) * T.innate_bits(h.tree)
        return sorted(fr, key=lambda h: (-rel(h), h.hid))[:self.cfg.max_macros]

    # ---- solving
    def solve(self, task, budget: int, verify: bool = False, feats=None) -> Attempt:
        cfg = self.cfg
        t0 = time.process_time()
        clear_cache()
        f = task_features(task.demo_in, task.demo_out) if feats is None else feats
        A = Attempt(feats=f)
        cands: list = []                                # (rank key, expr, preds, source, hid)
        lang = self.base_language(f)
        dom = T.domains(task)
        roles = color_roles(task)
        leaves: dict = {}
        for n, p in lang.prims.items():                 # nullary productions per type: candidate fillers of typed holes
            if not p.args and T.slot_type(n) != "C":
                leaves.setdefault(p.ret, []).append((n,))
        ex = T.Exec(task.demo_in, lang.prims)

        def passes(e) -> bool:
            for sup in task.alt_demos:
                for x, y in sup:
                    v = lang.run(e, x)
                    if v is None or v.shape != y.shape or not bool((v == y).all()):
                        return False
            return True
        ok = passes if (verify and task.alt_demos) else None

        def accept(e, source, hid=None, preds=None) -> bool:
            if preds is None:
                preds = [lang.run(e, x) for x in task.test_in]
            v = ok(e) if ok is not None else None
            if v is False:
                if hid is not None and hid not in [c[0] for c in A.conflicts]:
                    A.conflicts.append((hid, to_str(e)))
                cands.append((1, len(cands), e, preds, source, hid, False))
                return False
            cands.append((0, len(cands), e, preds, source, hid, bool(v)))
            return cfg.stop == "first"

        done = False
        # phase 1: stored complete programs, slots bound from the current demonstrations
        def n_bind(h) -> int:
            n = 1
            for s in T.slots(h.tree):
                n *= max(1, len(set(h.values.get(s, [])) | set(leaves.get(s[1], []))) if (s in h.values or s[1] not in dom)
                         else len(dom[s[1]]))
            return n
        self._nb = n_bind
        cap = int(budget * cfg.tpl_share)
        for h, d in self.ranking(f):
            if ex.evals >= cap or done:
                break
            A.tried.append(h.hid)
            before = ex.evals
            vals = self.store.slot_values(h, dom, roles, leaves)
            ss = list(vals)
            for combo in itertools.islice(itertools.product(*(vals[s] for s in ss)), cfg.max_bind):
                e = T.fill(h.tree, dict(zip(ss, combo)))
                if T.same(ex.vals(e), task.demo_out):
                    done = accept(e, "template", h.hid)
                    if done:
                        break
                if ex.evals >= cap:
                    break
            h.evals += ex.evals - before
        A.spent["template"] = ex.evals
        used = ex.evals
        # phase 2: learned grid-to-grid fragments as macros in a boosted language
        ms = self.macros(f) if (not done and cfg.macro_share > 0) else []
        if ms:
            ml = self.base_language(f)
            for h in ms:
                fixed = self.store.settled(h) if cfg.settle else {}
                tree = T.fill(h.tree, {**{s: (s,) for s in T.slots(h.tree)}, **fixed}) if fixed else h.tree
                ss = T.slots(tree)
                names = {s: (f"${i + 1}",) for i, s in enumerate(ss)}

                def body(e):
                    if e[0] == "?G":
                        return ("$0",)
                    if e[0] in names:
                        return names[e[0]]
                    return (e[0],) + tuple(body(c) for c in e[1:])
                ml.add_macro(f"m{h.hid}", ("G",) + tuple(s[1] for s in ss), "G", body(tree),
                             cfg.macro_logw + 0.5 * math.log1p(len(h.support)))
            b = int((budget - used) * cfg.macro_share)
            r = search(task.demo_in, task.demo_out, task.test_in, ml, b, colors=task.colors(),
                       accept=lambda e, p: accept(ml.expand(e), "macro", None, p))
            used += r.evals
            A.spent["macro"] = r.evals
            done = r.accepted is not None
        # phase 3: the base search with everything that is left
        rec = self.cache.get(task.uid) if self.cache is not None else None
        if not done and used < budget and rec is not None:
            assert budget - used <= rec["budget"], "cached base search is shorter than the remaining budget"
            left, spent = budget - used, budget - used
            for ev, txt, good in rec["found"]:          # discovery order; `good`: passes the alternative supports
                if ev > left:
                    break
                e = parse(txt)
                for x, y in zip(task.demo_in, task.demo_out):   # guard: a cached program must fit THIS task
                    v = lang.run(e, x)
                    if v is None or v.shape != y.shape or not bool((v == y).all()):
                        raise RuntimeError(f"cached program does not fit task {task.uid}: wrong or colliding cache")
                cands.append((0 if (good or ok is None) else 1, len(cands), e, None, "base", None, bool(good and ok)))
                if good or ok is None:
                    spent = ev
                    break
            used += spent
            A.spent["base"] = spent
        elif not done and used < budget and self.two_queues is not None:
            # languages interleaved evaluation for evaluation, all weighted by this learner's own count evidence
            ev = self.evidence(f) if self.evidence is not None else None
            left = budget - used
            rs = []
            langs = [mk() for mk in self.two_queues]
            extra = self.task_queue(task) if self.task_queue is not None else None
            if extra is not None:
                langs.append(extra)
                for n, p in extra.prims.items():        # `lang` runs and verifies whatever any queue finds
                    lang.prims.setdefault(n, p)
            q, lim = len(langs), left // len(langs)
            for lq in langs:
                paid = getattr(lq, "fit_cost", 0)       # evaluations already spent on fitting this queue's constants
                if ev:
                    lq.adapt(ev, self.count_a)
                flags: dict = {}

                def acc(e, _p, flags=flags):
                    flags[e] = ok(e) if ok is not None else True
                    return flags[e]
                if lim <= paid:
                    rs.append([])
                    continue
                if self.edges is not None:
                    r = search_edges(task.demo_in, task.demo_out, task.test_in, lq, lim - paid, self.edges(f), self.edge_a, task.colors(), accept=acc, aliases=self.aliases)
                else:
                    r = search(task.demo_in, task.demo_out, task.test_in, lq, lim - paid, colors=task.colors(), accept=acc)
                rs.append([(q * (x.evals + paid), i, x, flags[x.expr]) for i, x in enumerate(r.found)])
                if r.accepted is not None:
                    lim = min(lim, r.found[r.accepted].evals + paid)
            spent = left
            for ev2, _, x, good in sorted(sum(rs, []), key=lambda z: (z[0], z[1])):
                if ev2 > left:
                    break
                if accept(x.expr, "base", None, x.preds) or good:
                    spent = ev2
                    break
            used += spent
            A.spent["base"] = spent
        elif not done and used < budget:
            r = search(task.demo_in, task.demo_out, task.test_in, lang, budget - used, colors=task.colors(),
                       accept=(lambda e, p: accept(e, "base", None, p)))
            used += r.evals
            A.spent["base"] = r.evals
        A.evals = used
        A.n_found = len(cands)
        if cands:
            if cfg.stop == "budget":
                lp = {c[1]: r_lp(c[2], lang) for c in cands}
                best = min(cands, key=lambda c: (c[0], c[4] != "template", -lp[c[1]], c[1]))
            else:
                best = min(cands, key=lambda c: (c[0], c[1]))
            A.expr, A.preds, A.source, A.hid, A.verified = best[2], best[3], best[4], best[5], best[6]
            if A.preds is None:
                A.preds = [lang.run(A.expr, x) for x in task.test_in]
        A.cpu = time.process_time() - t0
        return A


def base_record(task, lang, budget: int) -> dict:
    """The base search of one task, stored so that any smaller budget can be replayed exactly (the enumeration is
    deterministic and prefix-consistent). Stops at the first program passing the alternative supports."""
    def good(e) -> bool:
        for sup in task.alt_demos:
            for x, y in sup:
                v = lang.run(e, x)
                if v is None or v.shape != y.shape or not bool((v == y).all()):
                    return False
        return bool(task.alt_demos)
    flags: dict = {}

    def accept(e, _p):
        flags[to_str(e)] = good(e)
        return flags[to_str(e)]
    r = search(task.demo_in, task.demo_out, task.test_in, lang, budget, colors=task.colors(), accept=accept)
    return {"budget": budget, "evals": r.evals, "cpu": round(r.cpu, 3),
            "found": [(f.evals, to_str(f.expr), flags[to_str(f.expr)]) for f in r.found]}


def r_lp(e, lang) -> float:
    from ..ws.program import names
    P = PR.from_logw({n: lang.logw.get(n, 0.0) for n in PR.VOC})
    try:
        return -PR.bits(e, P) * math.log(2)
    except Exception:
        return -1e3 * len(names(e))


__all__ = ["Solver", "SolverConfig", "Attempt", "run_safe"]
