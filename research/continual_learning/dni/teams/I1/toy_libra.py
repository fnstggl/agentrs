"""LIBRA toy: does MDL library learning make capabilities COMPOUND under a fixed per-decision compute budget?

World: 8x8 binary-grid transformation tasks. A hidden generator composes 16 base primitives into level-1 concepts
(3 primitives), level-2 concepts (2-3 level-1 concepts, 6-9 primitives) and level-3 concepts (2 level-2 concepts,
12-18 primitives). Each stream task = one concept, optionally with one random "nuisance" primitive before or after,
shown as 3 train pairs; it is scored on 5 held-out test inputs (exact match of all 5 grids = solved).

Every method solves a task by uniform-cost (prior-ordered, Levin-style) search over pipelines of its current
library tokens, with observational-equivalence pruning and a budget counted in PRIMITIVE applications (a library
token of inlined length k costs k), so a bigger library buys no free compute.

Methods
  frozen    base primitives, uniform prior, never learns                      ("frozen model")
  rawmem    frozen searcher + perfect raw memory of every past task's examples, ORACLE retrieval of the past tasks
            whose hidden concept is a component of the current one; at decision time it re-solves them (recursively)
            and uses their solutions and all their sub-fragments as macros.   ("frozen + perfect memory")
            rawmem_eq: whole decision capped at the same budget B; rawmem_inf: each sub-search gets B (compute logged)
  prior     learns only a unigram prior over the 16 primitives
  macro     OOPS-style: every solved program is frozen as a whole macro token, no MDL gate
  libra     MDL library learning: frontier of solutions per task, sleep-time refactoring that admits a fragment only
            if it lowers L(library) + L(corpus | library) by more than log2(#candidates tested) bits; entries are
            immutable; prior = Dirichlet-multinomial over token usage.
"""
import argparse
import heapq
import json
import math
import os
import time
from collections import Counter, defaultdict

import numpy as np

import grids as g

C3, C5, CP = g.Ctx(3), g.Ctx(5), g.Ctx(24)
NTR, NTE, NPROBE = 3, 5, 24
LN2 = math.log(2)


# ============================================================== world / stream generation
class Task:
    __slots__ = ('cid', 'level', 'inl', 'xtr', 'ytr', 'xte', 'yte', 'tag')

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def make_task(rng, inl, cid, level, tag):
    for _ in range(200):
        xs = [g.rand_grid(rng) for _ in range(NTR + NTE)]
        xtr, xte = g.encode(xs[:NTR]), g.encode(xs[NTR:])
        ytr, yte = g.run(inl, xtr, C3), g.run(inl, xte, C5)
        outs = g.decode(ytr, NTR)
        if ytr == xtr or len({o.tobytes() for o in outs}) < NTR or any(o.sum() in (0, 64) for o in outs):
            continue
        return Task(cid=cid, level=level, inl=tuple(inl), xtr=xtr, ytr=ytr, xte=xte, yte=yte, tag=tag)
    return None


def short_signatures(px, depth):
    sig, front = {px}, [px]
    out = {}
    for d in range(1, depth + 1):
        nxt = []
        for x in front:
            for o in range(g.NOPS):
                y = g.OPS[o](x, CP)
                if y not in sig:
                    sig.add(y)
                    nxt.append(y)
        front = nxt
        out[d] = set(sig)
    return out


def nondegenerate(inl, px, pxa):
    y = g.run(inl, px, CP)
    arr = g.decode(y, NPROBE)
    dens = arr.reshape(NPROBE, -1).mean(1)
    ok = ((dens > 0.03) & (dens < 0.97)).mean() >= 0.8
    distinct = len({a.tobytes() for a in arr}) >= 0.8 * NPROBE
    differs = sum(not np.array_equal(a, b) for a, b in zip(arr, pxa)) >= NPROBE // 2
    return (ok and distinct and differs), y


class World:
    """Hidden concept hierarchy. concepts[cid] = dict(level, inl, comps)."""

    def __init__(self, seed, K1=6, K2=5, K3=4, NOV2=4, NOV3=3):
        rng = np.random.default_rng(1000 + seed)
        self.rng = rng
        pxa = [g.rand_grid(rng) for _ in range(NPROBE)]
        px = g.encode(pxa)
        self.px, self.pxa = px, np.stack(pxa)
        sh = short_signatures(px, 3)
        self.short2, self.short3 = sh[2], sh[3]
        self.sigs = set()
        self.concepts = []
        self.novel = []
        self._gen_level1(K1)
        self._gen_level(2, K2, from_level=1, arity=(2, 3))
        self._gen_level(3, K3, from_level=2, arity=(2,))
        used2 = {tuple(c['comps']) for c in self.concepts if c['level'] == 2}
        used3 = {tuple(c['comps']) for c in self.concepts if c['level'] == 3}
        self._gen_level(2, NOV2, from_level=1, arity=(3,), novel=True, forbid=used2)
        self._gen_level(3, NOV3, from_level=2, arity=(2,), novel=True, forbid=used3)

    def _accept(self, inl, level, comps, short, novel=False):
        ok, y = nondegenerate(inl, self.px, self.pxa)
        if not ok or y in self.sigs or y in short:
            return False
        self.sigs.add(y)
        rec = dict(cid=len(self.concepts) + len(self.novel) * 0, level=level, inl=tuple(inl), comps=list(comps),
                   novel=novel)
        if novel:
            rec['cid'] = 1000 + len(self.novel)
            self.novel.append(rec)
        else:
            rec['cid'] = len(self.concepts)
            self.concepts.append(rec)
        return True

    def _gen_level1(self, K):
        n = 0
        while n < K:
            inl = tuple(int(o) for o in self.rng.integers(0, g.NOPS, size=3))
            n += self._accept(inl, 1, [], self.short2)

    def _gen_level(self, level, K, from_level, arity, novel=False, forbid=()):
        pool = [c['cid'] for c in self.concepts if c['level'] == from_level]
        n, tries = 0, 0
        while n < K and tries < 20000:
            tries += 1
            k = int(self.rng.choice(arity))
            if k > len(pool):
                break
            comps = tuple(int(c) for c in self.rng.choice(pool, size=k, replace=False))
            if comps in forbid:
                continue
            inl = tuple(o for c in comps for o in self.concepts[c]['inl'])
            n += self._accept(inl, level, comps, self.short3, novel)
        if n < K and not novel:  # novel probes: keep however many valid unseen compositions exist
            raise RuntimeError(f'could not generate level {level} concepts')

    def concept(self, cid):
        return self.concepts[cid] if cid < 1000 else self.novel[cid - 1000]

    def components(self, cid):
        return self.concept(cid)['comps']


def noisy_task(world, rng, cid, p_noise, tag):
    c = world.concept(cid)
    for _ in range(50):
        inl = list(c['inl'])
        if rng.random() < p_noise:
            o = int(rng.integers(0, g.NOPS))
            inl = [o] + inl if rng.random() < 0.5 else inl + [o]
        t = make_task(rng, inl, cid, c['level'], tag)
        if t is not None:
            return t
    raise RuntimeError('task generation failed')


def make_stream(world, kind, seed, reps=4, p_noise=0.5):
    rng = np.random.default_rng(2000 + seed)
    by_level = defaultdict(list)
    for c in world.concepts:
        by_level[c['level']].append(c['cid'])

    def phase(levels):
        ids = [cid for l in levels for cid in by_level[l] for _ in range(reps)]
        rng.shuffle(ids)
        return [noisy_task(world, rng, cid, p_noise, 'stream') for cid in ids]

    if kind == 'curriculum':
        stream = phase([1]) + phase([2]) + phase([3])
    elif kind == 'shuffled':
        stream = phase([1, 2, 3])
    elif kind == 'nocurr':
        stream = phase([2]) + phase([3])
    elif kind == 'flat':  # adversarial: no shared structure; every task is a fresh random 3-4 primitive program
        stream = []
        while len(stream) < 60:
            inl = tuple(int(o) for o in rng.integers(0, g.NOPS, size=int(rng.integers(3, 5))))
            ok, y = nondegenerate(inl, world.px, world.pxa)
            if not ok or y in world.short2:
                continue
            t = make_task(rng, inl, 5000 + len(stream), 1, 'stream')
            if t is not None:
                stream.append(t)
    else:
        raise ValueError(kind)
    probes = [noisy_task(world, rng, c['cid'], 0.0, 'retention') for c in world.concepts] if kind != 'flat' else []
    novel = [noisy_task(world, rng, c['cid'], 0.0, 'novel') for c in world.novel] if kind != 'flat' else []
    return stream, probes, novel


# ============================================================== search
def search(x0, target, toks, costs, budget, C, max_sols=5, slack=4.0, maxlen=12):
    """Uniform-cost search over token pipelines in order of prior code length (bits).

    Children are generated lazily in cost order (sibling pointers), each popped node is executed (cost = inlined
    primitive count), states already reached more cheaply are pruned. Returns (solutions, used, used_at_first).
    """
    order = sorted(range(len(toks)), key=costs.__getitem__)
    oc = [costs[t] for t in order]
    oi = [toks[t] for t in order]
    L = len(order)
    OPS = g.OPS
    heap = [(oc[0], 0, 0.0, (), x0, 0)]
    cnt, used, first = 1, 0, None
    seen = {x0}
    sols, best = [], None
    while heap and used < budget:
        cc, _, pc, prog, xs, k = heapq.heappop(heap)
        if best is not None and cc > best + slack:
            break
        if k + 1 < L:
            heapq.heappush(heap, (pc + oc[k + 1], cnt, pc, prog, xs, k + 1))
            cnt += 1
        x = xs
        for o in oi[k]:
            x = OPS[o](x, C)
        used += len(oi[k])
        p2 = prog + (order[k],)
        if x == target:
            sols.append((cc, p2))
            if best is None:
                best, first = cc, used
            if len(sols) >= max_sols:
                break
            continue
        if x in seen:
            continue
        seen.add(x)
        if len(p2) < maxlen:
            heapq.heappush(heap, (cc + oc[0], cnt, cc, p2, x, 0))
            cnt += 1
    return sols, used, (first if first is not None else used)


def score(task, inl):
    pred = g.run(inl, task.xte, C5)
    return pred == task.yte, 1.0 - (pred ^ task.yte).bit_count() / (64 * NTE)


# ============================================================== MDL machinery
def dm_bits(counts, alpha):
    """Code length (bits) of a token sequence with these counts under a Dirichlet(alpha)-multinomial (adaptive code)."""
    K, N = len(counts), sum(counts)
    v = math.lgamma(N + K * alpha) - math.lgamma(K * alpha)
    v -= sum(math.lgamma(n + alpha) - math.lgamma(alpha) for n in counts)
    return v / LN2


def segment(seq, inl2tok, lens, cost):
    n = len(seq)
    best = [0.0] + [math.inf] * n
    back = [None] * (n + 1)
    for j in range(1, n + 1):
        for l in lens:
            if l > j:
                break
            t = inl2tok.get(seq[j - l:j])
            if t is not None:
                v = best[j - l] + cost[t]
                if v < best[j]:
                    best[j], back[j] = v, (j - l, t)
    toks, j = [], n
    while j > 0:
        i, t = back[j]
        toks.append(t)
        j = i
    return best[n], tuple(reversed(toks))


class Fingerprinter:
    """Behavioural fingerprint of a primitive sequence = its outputs on probe inputs taken from the learner's OWN
    experience (train inputs of the first tasks it saw). Two fragments with equal fingerprints are treated as the
    same function (observational equivalence), which lets refactoring see reuse through algebraic rewrites."""

    def __init__(self, probe_int, n):
        self.px, self.C, self.memo = probe_int, g.Ctx(n), {}

    def __call__(self, seq):
        v = self.memo.get(seq)
        if v is None:
            v = self.memo[seq] = g.run(seq, self.px, self.C)
        return v


def segment_sem(seq, fp2tok, fpf, lmax, cost):
    n = len(seq)
    best = [0.0] + [math.inf] * n
    back = [None] * (n + 1)
    for j in range(1, n + 1):
        for l in range(1, min(j, lmax) + 1):
            t = fp2tok.get(fpf(seq[j - l:j]))
            if t is not None:
                v = best[j - l] + cost[t]
                if v < best[j]:
                    best[j], back[j] = v, (j - l, t)
    if best[n] == math.inf:  # cannot happen when all primitives are tokens; keep a guard
        return math.inf, ()
    toks, j = [], n
    while j > 0:
        i, t = back[j]
        toks.append(t)
        j = i
    return best[n], tuple(reversed(toks))


def fit_corpus(corpus, inl, alpha=1.0, iters=2, fpf=None):
    """Hard-EM: choose for each task the frontier program + segmentation of least code length; return
    (DM code length of all tokens + END markers, counts, costs, per-task segmentations of every frontier program).
    fpf=None: syntactic segmentation (a span matches a token iff it equals its inlined sequence);
    fpf=Fingerprinter: semantic segmentation (a span matches iff it has the token's fingerprint)."""
    L = len(inl)
    if fpf is None:
        inl2tok = {s: i for i, s in enumerate(inl)}
        lens = sorted({len(s) for s in inl})
        seg = lambda s, cost: segment(s, inl2tok, lens, cost)
    else:
        fp2tok = {}
        for i, s in enumerate(inl):
            fp2tok.setdefault(fpf(s), i)
        lmax = min(20, max(len(s) for s in inl) + 2)
        seg = lambda s, cost: segment_sem(s, fp2tok, fpf, lmax, cost)
    cost = [math.log2(L + 1)] * L
    counts = [0] * L
    allsegs = []
    for _ in range(iters):
        counts = [0] * L
        allsegs = []
        for frontier in corpus:
            segs = [seg(s, cost) for s in frontier]
            allsegs.append(segs)
            c, toks = min(segs)
            for t in toks:
                counts[t] += 1
        N, T = sum(counts), len(corpus)
        cost = [-math.log2((counts[t] + alpha) / (N + T + alpha * (L + 1))) for t in range(L)]
    dl = dm_bits(counts + [len(corpus)], alpha) if corpus else 0.0
    return dl, counts, cost, allsegs


def lib_bits(defs, L):
    return sum((len(d) + 1) * math.log2(L + 1) for d in defs if d is not None)


# ============================================================== learners
class Learner:
    """method in {frozen, prior, macro, libra_syn, libra, libra_c}.

    libra_syn : base primitives + MDL-admitted abstractions found by SYNTACTIC refactoring (immutable entries),
                Dirichlet-multinomial prior over token usage.
    libra     : same, but refactoring is modulo observational equivalence (behavioural fingerprints on probe
                inputs drawn from the learner's own experience).
    libra_c   : libra + an episodic cache of solved programs, weighted by empirical-Bayes REUSE frequency:
                  lam = (#cache-token uses in MAP solutions + 1) / (#tokens in MAP solutions + 2)
                  P(cached i) = lam * (reuses_i + 0.5) / sum_j (reuses_j + 0.5);  P(library t) = (1-lam) P_DM(t)
                so caching costs the base grammar almost nothing until cached programs are actually reused.
    macro     : OOPS-style naive caching; every solved MAP program becomes a token in one DM grammar, no gate.
    """

    def __init__(self, method, alpha=1.0, sleep_every=3, n_cand=20, max_accept=3, retry=3, budget=50000,
                 beta=0.5, n_probe_tasks=8):
        # '<x>_g' / 'libra_cg': same learner, but every decision first searches under the learned prior with half
        # the budget and then under the frozen (uniform-primitive) prior with the rest: a program-level mixture
        # that bounds accessibility loss on base-reachable tasks.
        self.guard = method in ('libra_cg', 'macro_g')
        method = {'libra_cg': 'libra_c', 'macro_g': 'macro'}.get(method, method)
        self.method = method
        self.alpha, self.beta = alpha, beta
        self.inl = [(o,) for o in range(g.NOPS)]
        self.defs = [None] * g.NOPS
        self.born = [0] * g.NOPS
        self.cache, self.cache_uses = [], []
        self.tok_total, self.tok_cache = 0, 0
        self.corpus = []
        self.unsolved = []
        self.costs = [math.log2(g.NOPS)] * g.NOPS
        self.sleep_every, self.n_cand, self.max_accept, self.retry = sleep_every, n_cand, max_accept, retry
        self.budget = budget
        self.t = 0
        self.offline_compute = 0
        self.retro_solved = 0
        self.dl_trace = []
        self.semantic = method in ('libra', 'libra_c')
        self.n_probe_tasks = n_probe_tasks
        self.probe_x = []
        self.fpf = None

    def tokens(self):
        return self.inl + self.cache

    # ---------------------------------------------------------- wake
    def solve(self, task, budget):
        if len(self.costs) != len(self.inl) + len(self.cache):
            self.refit()
        if not self.guard:
            return search(task.xtr, task.ytr, self.tokens(), self.costs, budget, C3)
        sols, used, first = search(task.xtr, task.ytr, self.tokens(), self.costs, budget // 2, C3)
        if sols:
            return sols, used, first
        # fallback: frozen prior over the 16 primitives (token ids 0..15 are the primitives in every learner)
        sols2, used2, first2 = search(task.xtr, task.ytr, self.tokens()[:g.NOPS], [math.log2(g.NOPS)] * g.NOPS,
                                      budget - used, C3)
        return sols2, used + used2, used + first2

    def expand(self, prog):
        toks = self.tokens()
        return tuple(o for t in prog for o in toks[t])

    def observe(self, task, sols):
        if self.method == 'frozen':
            return
        self.t += 1
        if self.semantic and self.fpf is None:
            self.probe_x.append(task.xtr)
            if len(self.probe_x) >= self.n_probe_tasks:
                px = 0
                for k, x in enumerate(self.probe_x):
                    px |= x << (64 * NTR * k)
                self.fpf = Fingerprinter(px, NTR * len(self.probe_x))
        if sols:
            self._add_solution(sols)
        else:
            self.unsolved.append(task)
        if self.t % self.sleep_every == 0:
            self.sleep()

    def _add_solution(self, sols):
        frontier = list(dict.fromkeys(self.expand(p) for _, p in sols))
        self.corpus.append(frontier)
        m = frontier[0]
        if self.method == 'macro':
            if len(m) >= 2 and m not in set(self.inl):
                self.inl.append(m)
                self.defs.append(sols[0][1])
                self.born.append(self.t)
        elif self.method == 'libra_c':
            nl = len(self.inl)
            prog = sols[0][1]
            self.tok_total += len(prog)
            for t in prog:
                if t >= nl:
                    self.cache_uses[t - nl] += 1
                    self.tok_cache += 1
            if len(m) >= 2 and len(prog) >= 2 and m not in set(self.cache) and m not in set(self.inl):
                self.cache.append(m)
                self.cache_uses.append(0)
            self.refit()

    # ---------------------------------------------------------- sleep
    def sleep(self):
        if self.method in ('libra', 'libra_c', 'libra_syn'):
            self.compress()
        self.refit()
        keep = []
        for task in self.unsolved[-self.retry:]:  # DreamCoder-style re-waking on recent failures (offline compute)
            sols, used, _ = self.solve(task, self.budget)
            self.offline_compute += used
            if sols:
                self.retro_solved += 1
                self._add_solution(sols)
            else:
                keep.append(task)
        self.unsolved = self.unsolved[:-self.retry] + keep if len(self.unsolved) > self.retry else keep
        self.refit()

    def _fit(self, inl):
        return fit_corpus(self.corpus, inl, self.alpha, fpf=self.fpf if self.semantic else None)

    def refit(self):
        if not self.corpus:
            self.costs = [math.log2(g.NOPS)] * len(self.inl) + [math.log2(g.NOPS) + 3] * len(self.cache)
            return
        if self.method == 'prior':
            counts = [0] * g.NOPS
            for fr in self.corpus:
                for o in fr[0]:
                    counts[o] += 1
            N, T, L = sum(counts), len(self.corpus), g.NOPS
            self.costs = [-math.log2((counts[o] + self.alpha) / (N + T + self.alpha * (L + 1))) for o in range(L)]
            return
        if self.semantic and self.fpf is None:
            dl, counts, cost, _ = fit_corpus(self.corpus, self.inl, self.alpha)
        else:
            dl, counts, cost, _ = self._fit(self.inl)
        if self.cache:
            lam = (self.tok_cache + 1) / (self.tok_total + 2)
            W = sum(u + self.beta for u in self.cache_uses)
            cost = [c - math.log2(1 - lam) for c in cost] + \
                   [-math.log2(lam * (u + self.beta) / W) for u in self.cache_uses]
        self.costs = cost
        self.dl_trace.append((self.t, len(self.inl), dl + lib_bits(self.defs, len(self.inl))))

    def total_dl(self, inl, defs):
        dl, counts, cost, segs = self._fit(inl)
        return dl + lib_bits(defs, len(inl)), cost, segs

    def expand_lib(self, f):
        return tuple(o for t in f for o in self.inl[t])

    def compress(self):
        if self.semantic and self.fpf is None:
            return
        for _ in range(self.max_accept):
            if len(self.corpus) < 2:
                return
            tot0, cost, segs = self.total_dl(self.inl, self.defs)
            L = len(self.inl)
            key = (lambda inl: self.fpf(inl)) if self.semantic else (lambda inl: inl)
            have = {key(e) for e in self.inl}
            cnt, rep = Counter(), {}
            for task_segs in segs:
                fs = set()
                for _, toks in task_segs:
                    for l in (2, 3, 4):
                        for i in range(len(toks) - l + 1):
                            f = toks[i:i + l]
                            inl = self.expand_lib(f)
                            k = key(inl)
                            if k in have:
                                continue
                            fs.add(k)
                            if k not in rep or len(inl) < len(rep[k][1]):
                                rep[k] = (f, inl)
                cnt.update(fs)
            cands = [(rep[k][0], rep[k][1], c) for k, c in cnt.items() if c >= 2]
            if not cands:
                return
            cands.sort(key=lambda x: (x[2] - 1) * sum(cost[t] for t in x[0]) - (len(x[0]) + 1) * math.log2(L + 2),
                       reverse=True)
            best, ne = None, 0
            for f, inl, c in cands[:self.n_cand]:
                ne += 1
                dl1, _, _ = self.total_dl(self.inl + [inl], self.defs + [f])
                if best is None or dl1 < best[0]:
                    best = (dl1, f, inl)
            if best is None or best[0] >= tot0 - math.log2(max(ne, 1)):
                return
            self.inl.append(best[2])
            self.defs.append(best[1])
            self.born.append(self.t)
            k = key(best[2])
            for j in [j for j, c in enumerate(self.cache) if key(c) == k][::-1]:  # abstraction supersedes cache
                self.tok_cache -= self.cache_uses[j]
                del self.cache[j]
                del self.cache_uses[j]


# ============================================================== frozen + perfect raw memory (oracle retrieval)
def rawmem_solve(task, memory, world, per_search, cap, m=1):
    """Re-derive structure from raw memory at decision time. Returns (inlined program or None, compute used).

    Prior over tokens: 1/2 mass on the complete re-derived solutions of the retrieved tasks, 1/2 spread uniformly
    over primitives and all their contiguous sub-fragments (a generous prior for this baseline)."""
    used, full, frags = 0, set(), set()
    for comp in world.components(task.cid):
        for rt in memory.get(comp, [])[-m:]:
            if used >= cap:
                return None, used
            p, u = rawmem_solve(rt, memory, world, per_search, cap - used, m)
            used += u
            if p is not None:
                full.add(p)
                for l in range(2, len(p)):
                    for i in range(len(p) - l + 1):
                        frags.add(p[i:i + l])
    frags -= full
    rest = [(o,) for o in range(g.NOPS)] + sorted(frags)
    toks = sorted(full) + rest
    costs = ([1 + math.log2(len(full))] * len(full) if full else []) + \
            [(1 if full else 0) + math.log2(len(rest))] * len(rest)
    b = min(per_search, cap - used)
    if b <= 0:
        return None, used
    sols, u, first = search(task.xtr, task.ytr, toks, costs, b, C3, max_sols=1)
    used += first if sols else u
    if not sols:
        return None, used
    return tuple(o for t in sols[0][1] for o in toks[t]), used


# ============================================================== experiment
def run(seed, kind, budget, methods, out_dir, m_ret=1, p_noise=0.5):
    t0 = time.time()
    world = World(seed)
    stream, probes, novel = make_stream(world, kind, seed, p_noise=p_noise)
    learners = {m: Learner(m, budget=budget) for m in methods if m not in ('rawmem_eq', 'rawmem_inf')}
    recs = []
    memory = defaultdict(list)
    timing = defaultdict(float)
    for i, task in enumerate(stream):
        for m, lr in learners.items():
            ts = time.time()
            sols, used, first = lr.solve(task, budget)
            if sols:
                c, prog = sols[0]
                ok, pix = score(task, lr.expand(prog))
                rec = dict(map_bits=c, map_tokens=len(prog), map_inl=len(lr.expand(prog)))
            else:
                ok, rec = False, {}
                pix = 1.0 - (task.xte ^ task.yte).bit_count() / (64 * NTE)  # copy-input fallback
            rec.update(i=i, method=m, level=task.level, cid=task.cid, tag='stream', solved=bool(ok), pix=pix,
                       decision_compute=first if sols else used, found=bool(sols), lib=len(lr.inl) + len(lr.cache))
            recs.append(rec)
            lr.observe(task, sols)
            timing[m] += time.time() - ts
        for m in ('rawmem_eq', 'rawmem_inf'):
            if m in methods and kind != 'flat':
                ts = time.time()
                cap = budget if m == 'rawmem_eq' else 10 ** 12
                p, used = rawmem_solve(task, memory, world, budget, cap, m_ret)
                ok, pix = score(task, p) if p is not None else (False, 1.0 - (task.xte ^ task.yte).bit_count() / 320)
                recs.append(dict(i=i, method=m, level=task.level, cid=task.cid, tag='stream', solved=bool(ok),
                                 pix=pix, decision_compute=used, found=p is not None, lib=g.NOPS))
                timing[m] += time.time() - ts
        memory[task.cid].append(task)
    # ---------------- final probes: retention of every concept + novel compositions (no learning during probes)
    for task in probes + novel:
        for m, lr in learners.items():
            sols, used, first = lr.solve(task, budget)
            ok, pix = score(task, lr.expand(sols[0][1])) if sols else (False, 0.0)
            recs.append(dict(i=-1, method=m, level=task.level, cid=task.cid, tag=task.tag, solved=bool(ok), pix=pix,
                             decision_compute=first if sols else used, found=bool(sols), lib=len(lr.inl) + len(lr.cache)))
        for m in ('rawmem_eq', 'rawmem_inf'):
            if m in methods:
                cap = budget if m == 'rawmem_eq' else 10 ** 12
                p, used = rawmem_solve(task, memory, world, budget, cap, m_ret)
                ok, pix = score(task, p) if p is not None else (False, 0.0)
                recs.append(dict(i=-1, method=m, level=task.level, cid=task.cid, tag=task.tag, solved=bool(ok),
                                 pix=pix, decision_compute=used, found=p is not None, lib=g.NOPS))
    libinfo = {m: dict(size=len(lr.inl), cache=len(lr.cache), offline_compute=lr.offline_compute,
                       retro_solved=lr.retro_solved,
                       entries=[dict(inl=[g.OP_NAMES[o] for o in lr.inl[k]], born=lr.born[k])
                                for k in range(g.NOPS, len(lr.inl))],
                       dl_trace=lr.dl_trace[-1:] if lr.dl_trace else [])
               for m, lr in learners.items()}
    hidden = [dict(cid=c['cid'], level=c['level'], comps=c['comps'], inl=[g.OP_NAMES[o] for o in c['inl']])
              for c in world.concepts + world.novel]
    res = dict(seed=seed, kind=kind, p_noise=p_noise, budget=budget, recs=recs, lib=libinfo, hidden=hidden,
               timing=dict(timing), wall=time.time() - t0)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f'{kind}_p{p_noise}_s{seed}_B{budget}.json'), 'w') as f:
        json.dump(res, f)
    return res


def summarize(res):
    recs = res['recs']
    methods = list(dict.fromkeys(r['method'] for r in recs))
    lines = [f"seed={res['seed']} kind={res['kind']} p_noise={res.get('p_noise')} B={res['budget']} wall={res['wall']:.0f}s"]
    for tag in ('stream', 'retention', 'novel'):
        levels = sorted({r['level'] for r in recs if r['tag'] == tag})
        if not levels:
            continue
        lines.append(f'  [{tag}] solve rate by level ' + ' '.join(f'L{l}' for l in levels) +
                     '   | median decision compute by level')
        for m in methods:
            rs = [r for r in recs if r['tag'] == tag and r['method'] == m]
            if not rs:
                continue
            sr = []
            dc = []
            for l in levels:
                x = [r for r in rs if r['level'] == l]
                sr.append(f"{np.mean([r['solved'] for r in x]):.2f}" if x else '  - ')
                dc.append(f"{np.median([r['decision_compute'] for r in x]):.0f}" if x else '-')
            lines.append(f'    {m:11s} ' + ' '.join(sr) + '   | ' + ' '.join(dc))
    for m, li in res['lib'].items():
        lines.append(f"  lib[{m}] size={li['size']} cache={li.get('cache', 0)} offline={li['offline_compute']} "
                     f"retro={li['retro_solved']}")
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--kind', default='curriculum')
    ap.add_argument('--budget', type=int, default=50000)
    ap.add_argument('--methods', nargs='+', default=['frozen', 'prior', 'macro', 'libra_syn', 'libra', 'libra_c', 'rawmem_eq', 'rawmem_inf'])
    ap.add_argument('--out', default='results')
    ap.add_argument('--p_noise', type=float, default=0.5)
    ap.add_argument('--m_ret', type=int, default=1)
    a = ap.parse_args()
    for s in a.seeds:
        r = run(s, a.kind, a.budget, a.methods, a.out, a.m_ret, a.p_noise)
        print(summarize(r), flush=True)
