"""A learner that builds its own operations: named selection rules, from solved AND failed tasks.

Solving: the effects that explain the demonstrations (goals.py) label the objects; rules (rules.py) are searched by cost until one fits all
labels of an effect and passes the alternative supports. Costs come from similarity-weighted counts of what worked before.

Learning, after the answer has been given and only from the demonstrations and alternative supports of that task:
  count   the symbols of a rule that solved the task are counted (the strongest fixed learner of phase 8)
  store   the rule gets a name and becomes an atom of the language (library learning)
  build   on a FAILED task whose effect explains all pairs, a rule is constructed from the labels: conjunctions are grown greedily from
          rules the learner can evaluate, own earlier rules included, joined by "or", fitted on part of the supports and adopted
          only if it holds on the supports that were kept out
  retry   (cycle 11b) failures without a rule are kept; when a rule has been added or revised, up to `retry` of them are tried again
  revise  a new rule that uses an earlier own rule and also explains the pairs that one came from replaces it
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import rules as R
from .goals import Goal, act_fn, goals, label
from .place import stamp, tally, fit_tally
from .substrate import LVal
from ..ws.features import task_features
from ..ws.grid import EvalError, segment


def _pc(v: int) -> int:
    return bin(v).count("1")


# ------------------------------------------------------------------------------------------------ what a task says


@dataclass
class Case:
    """Everything the learner may use about one task, computed once and shared by all compared learners."""
    uid: str
    feats: np.ndarray
    goals: list                                  # Goal with labels for the demonstrations
    alt: list                                    # per goal: labels of the alternative pairs, or None if the effect does not explain them all
    tried: int                                   # effects tried on the demonstrations (evaluations)
    demo_in: list
    demo_out: list
    test_in: list
    pairs: list                                  # alternative (input, output) pairs


def _tally_goals(xs, ys) -> list:
    out = []
    if any(x.shape != y.shape for x, y in zip(xs, ys)):
        return out
    for lay in fit_tally(xs, ys):
        ns = [_n_marks(x, y, lay) for x, y in zip(xs, ys)]
        if None not in ns and len(set(ns)) > 1:
            out += [Goal(s, "tally", lay, ns, []) for s in R.SEGS]
    return out


def _n_marks(x, y, lay):
    for n in range(1, 31):
        try:
            if (tally(x, n, lay) == y).all():
                return n
        except EvalError:
            return None
    return None


def make_case(task) -> Case:
    xs, ys = list(task.demo_in), list(task.demo_out)
    G, tried = goals(xs, ys)
    T = _tally_goals(xs, ys)
    pairs = [(x, y) for sup in task.alt_demos for x, y in sup]
    alt = []
    for g in G + T:
        L = []
        for x, y in pairs:
            l = _n_marks(x, y, g.arg) if g.kind == "tally" else label(g, x, y)
            if l is None:
                L = None
                break
            L.append(l)
        alt.append(L)
    return Case(task.uid, task_features(xs, ys), G + T, alt, tried + len(T), xs, ys, list(task.test_in), pairs)


def produce(g: Goal, x, s: int):
    """The output of an effect applied to the selected objects (None if undefined)."""
    if g.kind == "tally":
        try:
            return tally(x, _pc(s), g.arg)
        except EvalError:
            return None
    ctx = segment(x, g.seg)
    sel = [o for i, o in enumerate(ctx.objs) if s >> i & 1]
    if not sel:
        return None
    try:
        if g.kind == "stamp":
            return stamp(LVal(x, ctx.bg, sel), g.arg)
        if g.kind == "crop":
            return x[min(o.r0 for o in sel):max(o.r1 for o in sel) + 1, min(o.c0 for o in sel):max(o.c1 for o in sel) + 1].copy()
        if g.kind == "keep":
            out = np.full_like(x, ctx.bg)
            for o in sel:
                out[o.rows, o.cols] = o.colors
            return out
        out = x.copy()
        act_fn(g.arg)(out, sel, ctx)
        return out
    except (EvalError, IndexError, ValueError):
        return None


def fits(g: Goal, s: int, lab) -> bool:
    return _pc(s) == lab if g.kind == "tally" else (s & lab[1]) == 0 and (lab[0] & ~s) == 0


# ------------------------------------------------------------------------------------------------ building a rule from labels


def grow(P: list, N: list, pool: list, max_and: int = 4, max_or: int = 4, beam: int = 24, bits: float = 2.5):
    """P / N: per pair the objects that must / must not be selected. pool: [(expression, values, size)]; complements are added here.
    Returns an "or" of "and"s that separates the labels, or None. Each "and" comes from a beam search and is chosen by what it
    explains minus what it costs to state (`bits` per symbol)."""
    where = [(k, i) for k, (p, n) in enumerate(zip(P, N)) for i in range(max(p.bit_length(), n.bit_length())) if (p | n) >> i & 1]
    y = np.array([P[k] >> i & 1 for k, i in where], dtype=bool)
    if not y.any():
        return None
    lits, rows, seen = [], [], set()
    at = [(k, np.array([i for q, i in where if q == k])) for k in sorted({k for k, _ in where})]
    size = [(k, int(ix[-1]) // 8 + 1, ix) for k, ix in at]
    for e, v, s in pool:
        r = np.concatenate([np.unpackbits(np.frombuffer((v[k] & (1 << 8 * m) - 1).to_bytes(m, "little"), dtype=np.uint8), bitorder="little")[ix] for k, m, ix in size]).astype(bool)
        for f, q, z in ((e, r, s), (("not", e), ~r, s + 1)):
            key = q.tobytes()
            if key not in seen and q.any() and not (q.all() and lits):
                seen.add(key)
                lits.append((f, z))
                rows.append(q)
    X, sz = np.array(rows, dtype=np.float32).T.copy(), np.array([l[1] for l in lits])
    nb, off = (len(y) + 7) // 8, (~y).astype(np.float32)
    asint = lambda b: int.from_bytes(np.packbits(b, bitorder="little").tobytes(), "little")
    asbits = lambda vs: np.unpackbits(np.frombuffer(b"".join(v.to_bytes(nb, "little") for v in vs), dtype=np.uint8).reshape(-1, nb), axis=1, count=len(y), bitorder="little")
    bitrows, ones = [asint(r) for r in rows], (1 << len(y)) - 1       # the same rows as Python integers, for fast single steps
    left, terms = y.copy(), []
    worth = math.log2(len(y) / y.sum()) + 1.0                       # bits saved per explained positive
    while left.any():
        if len(terms) == max_or:
            return None
        states, best = [(ones, (), 0)], None
        for _ in range(max_and):
            new = {}
            cur = asbits([q[0] for q in states]).astype(np.float32)          # one row per state; all states are scored in one product (counts, so exact)
            curp, curn = cur * left, cur * off
            P1, N1, TP, TN = curp @ X, curn @ X, curp.sum(1).tolist(), curn.sum(1).tolist()
            base = np.array([math.log2(max(tp, 1e-9) / (tp + tn)) for tp, tn in zip(TP, TN)], dtype=np.float32)[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                PR = np.where(P1 > 0, np.log2(np.maximum(P1, 1e-9) / (P1 + N1 + 1e-9)), -np.inf)
                SC = np.where(P1 > 0, P1 * (PR - base + 0.05), -np.inf) - 0.3 * sz
            kth = np.partition(-SC, beam - 1, axis=1)[:, beam - 1] if SC.shape[1] > beam else np.full(len(states), np.inf)
            for (cur_, js, z), p1, n1, prec, sc, tn, lim in zip(states, P1, N1, PR, SC, TN, kth):
                top = np.flatnonzero(-sc <= lim)
                top = top[np.argsort(-sc[top], kind="stable")[:beam]]
                ln = z + sz[top] + (1 if js else 0)
                gain = p1[top] * worth - (bits * ln).astype(np.float32)
                val = p1[top] * np.maximum(prec[top], -99) + p1[top] * worth - (0.3 * ln).astype(np.float32)       # those without positives are skipped below
                for j, scj, nj, z2, g, vj in zip(top.tolist(), sc[top].tolist(), n1[top].tolist(), ln.tolist(), gain.tolist(), val.tolist()):
                    if scj == -math.inf or j in js or (nj == tn and js):
                        continue
                    c2 = cur_ & bitrows[j]
                    if nj == 0:
                        if best is None or g > best[0]:
                            best = (g, c2, js + (j,))
                    elif c2 not in new or new[c2][0] < scj:
                        new[c2] = (vj, c2, js + (j,), z2)
            states = [(c, js, z) for _, c, js, z in sorted(new.values(), key=lambda q: -q[0])[:beam]]
            if not states:
                break
        if best is None:
            return None
        e = lits[best[2][0]][0]
        for j in best[2][1:]:
            e = ("and", e, lits[j][0])
        terms.append(e)
        left &= asbits([best[1]])[0] == 0
    e = terms[0]
    for t in terms[1:]:
        e = ("or", e, t)
    return e


# ------------------------------------------------------------------------------------------------ the learner


@dataclass
class Op:
    name: str
    expr: tuple                                  # over atoms and earlier own rules
    born: str                                    # uid of the task it came from
    how: str                                     # solved | built
    episodes: list = field(default_factory=list)   # [(seg, [(input, labels)])]: evidence kept for revision, at most two tasks
    version: int = 1
    uses: int = 0


@dataclass
class Out:
    solved: bool = False                         # passes the demonstrations and every alternative support
    evals: int = 0                               # rule evaluations until solved, or the budget
    checks: int = 0                              # candidates tested against the alternative supports
    expr: tuple | None = None
    goal: Goal | None = None
    preds: list | None = None


class OpsLearner:
    """store / build / revise switch the parts on; with all off this is the count learner, with count_a = None the untrained search."""

    def __init__(self, count_a: float | None = 0.25, store=False, build=False, revise=True, tau: float = 0.25, pool: int = 600, permute: int | None = None,
                 max_ops: int = 200, retry: int = 0, domain=R):
        self.R = domain                          # the rule language: rules.py, or a sets.Domain
        self.count_a, self.store, self.do_build, self.do_revise, self.tau, self.pool = count_a, store, build, revise, tau, pool
        self.permute = permute                   # control: build from labels moved to random objects
        self.max_ops, self.retry = max_ops, retry
        self.open: list = []                     # failed cases no rule could be built for, least recently tried first
        self.ops: dict[str, Op] = {}
        self.F: list = []
        self.mem: list = []                      # (feats, symbol counts) of rules that solved or were built
        self.build_evals = 0
        self.log: list = []                      # revisions and adoptions, for traces

    # ---- reading
    @property
    def names(self) -> dict:
        return {n: o.expr for n, o in self.ops.items()}

    def weights(self, f) -> dict:
        w0 = {**self.R.INNATE}
        if self.count_a is None or not self.mem:
            return w0
        F = np.array(self.F)
        sd = F.std(0) if len(F) > 1 else np.ones(F.shape[1])
        sc = np.where(sd > 1e-3, 1.0 / np.maximum(sd, 1e-3), 0.0)
        k = np.exp(-(((np.array([m[0] for m in self.mem]) - f) * sc) ** 2).mean(1) / self.tau)
        ev: dict = {}
        for w, (_, c) in zip(k.tolist(), self.mem):
            for n, m in c.items():
                ev[n] = ev.get(n, 0.0) + w * m
        ps = list(self.R.ATOMS) + self.R.UNARY + self.R.BINARY + list(self.ops)
        p = np.array([math.exp(w0.get(n, 0.0) + (1.5 if n in self.R.ATOMS or n in self.ops else 0.0)) for n in ps])
        e = np.array([ev.get(n, 0.0) for n in ps])
        q = (e + self.count_a * p / p.sum()) / (e.sum() + self.count_a)
        return {n: float(math.log(x)) - (1.5 if n in self.R.ATOMS or n in self.ops else 0.0) for n, x in zip(ps, q)}       # costs() adds the 1.5 back

    # ---- solving
    def solve(self, c: Case, budget: int) -> Out:
        A = Out(evals=budget)
        if not c.goals:
            A.evals = 0
            return A
        segs, xs, nd = sorted({g.seg for g in c.goals}), c.demo_in + c.test_in, len(c.demo_in)
        views = [self.R.View(x, s) for s in segs for x in xs]
        off, names, AV = {s: i * len(xs) for i, s in enumerate(segs)}, self.names, {}

        def hit(e, vals, ev) -> bool:
            for g, L in zip(c.goals, c.alt):
                o = off[g.seg]
                if g.kind == "tally":
                    if any(_pc(vals[o + i]) != g.pos[i] for i in range(nd)):
                        continue
                elif any(vals[o + i] & g.neg[i] or g.pos[i] & ~vals[o + i] for i in range(nd)):
                    continue
                A.checks += 1
                if L is None:
                    continue
                if g.seg not in AV:
                    AV[g.seg] = [self.R.View(x, g.seg) for x, _ in c.pairs]
                ss = []
                for V, l in zip(AV[g.seg], L):
                    ss.append(self.R.value(e, V, names))
                    if not fits(g, ss[-1], l):
                        break
                else:
                    if all(_same(produce(g, x, s), y) for (x, y), s in zip(c.pairs, ss)) and \
                            all(_same(produce(g, x, vals[o + i]), c.demo_out[i]) for i, x in enumerate(c.demo_in)):
                        A.solved, A.evals, A.expr, A.goal = True, ev, e, g
                        A.preds = [produce(g, x, vals[o + nd + i]) for i, x in enumerate(c.test_in)]
                        return True
            return False
        self.R.search(views, self.R.costs(self.weights(c.feats), names), names, budget, hit)
        return A

    # ---- learning
    def observe(self, c: Case, A: Out) -> dict:
        self.F.append(c.feats)
        done = {}
        if self.count_a is None:
            return done
        if A.solved:
            for s in set(self.R.symbols(A.expr)) & set(self.ops):
                self.ops[s].uses += 1
            self.mem.append((c.feats, self._count(A.expr)))
            if self.store and len(self.R.symbols(A.expr)) > 1:
                lab = [(x, l) for (x, _), l in zip(c.pairs, c.alt[c.goals.index(A.goal)])]
                done = self._adopt(A.expr, c, "solved", None if A.goal.kind == "tally" else (A.goal.seg, lab))
        elif self.do_build:
            done = self._build(c)
            if self.retry and not done and any(l is not None and g.kind != "tally" for g, l in zip(c.goals, c.alt)):
                self.open.append(c)
        new, left = done, self.retry
        while left and self.open and ("new" in new or "revised" in new):          # something was learned: look at old failures again
            new = {}
            for q in self.open[:left]:
                left -= 1
                self.open.remove(q)
                new = self._build(q)
                if new:
                    done = {**done, "retried": done.get("retried", []) + [new]}
                    self.log.append({"after retry": q.uid, "at": len(self.F)})
                    break
                self.open.append(q)
        return done

    @staticmethod
    def _count(e) -> dict:
        d: dict = {}
        for s in R.symbols(e):
            d[s] = d.get(s, 0) + 1
        return d

    def _build(self, c: Case) -> dict:
        """A rule from the labels of a failed task: fitted on the demonstrations and five sevenths of the supports, kept only if it holds on the rest."""
        cand, names = [], self.names
        k = len(c.demo_in) + len(c.pairs) * 5 // 7
        W = {n: v for n, v in self.R.costs(self.weights(c.feats), names).items() if n not in ("and", "or", "not")}
        seen: set = set()
        for g, L in zip(c.goals, c.alt):
            if L is None or g.kind == "tally":
                continue
            lab = list(zip(g.pos, g.neg)) + L
            key = (g.seg, tuple(lab))
            if key in seen or len(seen) == 4:
                continue
            seen.add(key)
            xs = c.demo_in + [x for x, _ in c.pairs]
            if self.permute is not None:
                lab = self._permuted(lab, xs, g.seg, len(self.F))
            views, pool = [self.R.View(x, g.seg) for x in xs[:k]], []
            n, _ = self.R.search(views, W, names, self.pool, lambda e, v, ev: pool.append((e, v, len(self.R.symbols(e)))))       # W has no connectives: grow adds them
            self.build_evals += n * k // len(c.demo_in)                  # one evaluation = one rule on three pairs, as in solving
            e = grow([l[0] for l in lab[:k]], [l[1] for l in lab[:k]], pool)
            if e is not None and all(fits(g, self.R.value(e, self.R.View(x, g.seg), names), l) for x, l in zip(xs[k:], lab[k:])):
                cand.append((self.R.size(e, names), len(cand), e, (g.seg, list(zip(xs, lab)))))
        if not cand:
            return {}
        _, _, e, ep = min(cand, key=lambda z: z[:2])
        return self._adopt(e, c, "built", ep)

    @staticmethod
    def _permuted(lab, xs, seg, seed):
        """Control: the same numbers of positive and negative objects per pair, on random objects."""
        rng, out = np.random.default_rng([11, seed]), []
        for (p, n), x in zip(lab, xs):
            m = len(segment(x, seg).objs)
            o = rng.permutation(m).tolist()
            a, b = _pc(p), _pc(n)
            out.append((sum(1 << i for i in o[:a]), sum(1 << i for i in o[a:a + b])))
        return out

    def _adopt(self, e, c: Case, how: str, episode) -> dict:
        names, table, done = self.names, {}, {}
        full, me = _Text(self.R, e, names), _key(e, names, table, done)
        for o in self.ops.values():
            if _key(o.expr, names, table, done) == me:
                self.mem.append((c.feats, {o.name: 1}))
                return {"known": o.name}
        parents = [s for s in dict.fromkeys(self.R.symbols(e)) if s in self.ops]
        if self.do_revise and episode is not None:
            for s in parents:
                o = self.ops[s]
                if o.episodes and e != (s,) and all((lambda v: not v & l[1] and not l[0] & ~v)(self.R.value(e, self.R.View(x, sg), names)) for sg, xs in o.episodes for x, l in xs):
                    new, old = _inline(e, s, o.expr), o.expr
                    for q in self.ops.values():                                   # rules built on the old version keep the old meaning
                        if q is not o:
                            q.expr = _inline(q.expr, s, old)
                    self.log.append({"revised": s, "from": str(_Text(self.R, o.expr, names)), "to": str(full), "at": len(self.F), "why": how})
                    o.expr, o.version = new, o.version + 1
                    o.episodes = (o.episodes + [episode])[-2:]
                    self.mem.append((c.feats, {s: 1}))
                    return {"revised": s}
        if len(self.ops) >= self.max_ops:
            return {}
        n = f"r{len(self.ops) + 1}"
        self.ops[n] = Op(n, e, c.uid, how, [episode] if episode is not None else [])
        self.mem.append((c.feats, {n: 1}))
        self.log.append({"new": n, "how": how, "rule": str(full), "at": len(self.F), "uses": parents})
        return {"new": n, "how": how}


def _key(e, names: dict, table: dict, done: dict) -> int:
    """A number that is equal for two rules exactly if they are the same when written out; long chains of own rules are never written out."""
    if len(e) == 1 and e[0] in names:
        if e[0] not in done:
            done[e[0]] = _key(names[e[0]], names, table, done)
        return done[e[0]]
    k = (e[0],) + tuple(_key(q, names, table, done) for q in e[1:])
    return table.setdefault(k, len(table))


class _Text:
    """A rule written out for the log, unless that would be very long."""

    def __init__(self, dom, e, names):
        self.a = dom, e, names

    def __str__(self) -> str:
        dom, e, names = self.a
        n: dict = {}

        def size(q):
            if len(q) == 1:
                if q[0] not in names:
                    return 1
                if q[0] not in n:
                    n[q[0]] = size(names[q[0]])
                return n[q[0]]
            return 1 + sum(map(size, q[1:]))
        return repr(dom.expand(e, names)) if size(e) <= 5000 else repr(e)


def _inline(e, s, body):
    return body if e == (s,) else (e[0],) + tuple(_inline(k, s, body) for k in e[1:])


def _same(a, b) -> bool:
    return a is not None and a.shape == b.shape and bool((a == b).all())
