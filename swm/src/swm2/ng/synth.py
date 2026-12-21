"""Controlled task families over the base DSL (next-generation track): environments where useful shared latent
structure provably exists and DSL reach is not the limit, plus a negative control where earlier tasks carry nothing.

Family kinds (every task: 3 demonstration pairs, 2 alternative support sets of 3 pairs for verification, 3 test
inputs whose outputs are for scoring only; inputs of one task all come from ONE real EXPERIENCE task, different
tasks of a family use different EXPERIENCE tasks):

  template   one sampled base-DSL program (size 4-9, depth >= 3); its colour literals, directions and integer
             constants ("slots") are re-sampled per task. Shared latent rule, novel parameters and inputs.
  compose    a pool of 3-4 sampled grid->grid operations (fragments with one `x`, size 2-5); each task is a
             DIFFERENT composition (length 2-3, repetition allowed, distinct within the family) of pool operations,
             colour literals re-sampled per task. Shared vocabulary, novel compositions.
  negative   every task's program sampled independently by the template sampler (same size/depth/slot/difficulty
             filters, so matched in size and difficulty): earlier tasks carry no family-specific information.

(The pool has 3-4 operations, not 2: 13 distinct compositions of length 2-3 are needed per family.)

Degeneracy filters, per task: every output defined (2-D grid <= 30x30), not uniform (one colour), not equal to its
input on ANY pair, demo outputs not all equal, test outputs not all equal, >= 3 distinct outputs over the task's 12
pairs, every colour literal of the program present in the task's grids (else the searcher could not express it), and
(template / negative) every re-sampled slot matters: some other value of that slot changes a demo output.

Difficulty (cfg.check = "task", the default): every task must be (a) innate-hard: the innate grammar at
cfg.check_budget evaluations finds no program whose test predictions are correct, and (b) identifiable: the
self-oracle grammar (Dirichlet posterior around the innate prior with the task's own true program counts as evidence,
concentration cfg.oracle_a) selects a correct program at cfg.check_budget. Template families must also be reachable
from the family: the family oracle (evidence = summed counts of the family's support programs, tasks 0..n_support-1)
selects a correct program on >= cfg.min_family_reach of the query tasks at cfg.check_budget. Before any search, the
innate description length of each task's program must lie in [bits_lo, bits_hi].

The learner only ever gets `SynthTask.task` (a swm2.ws.data.Task: opaque uid, demo pairs, test inputs, alternative
supports). True programs, family ids, source task ids and test outputs live beside it for analysis/scoring only.
Deterministic given the config (numpy Generator seeded from (seed, kind, family index, attempt)).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from ..ws import dsl
from ..ws.data import Task, TaskStore, opaque
from ..ws.dreams import sample_expr
from ..ws.grid import EvalError, clear_cache, gkey
from ..ws.program import Grammar, Registry, enumerate_programs, parse, run, size, depth, to_str
from . import prior as PR

KINDS = ("template", "compose", "negative")
COLS = [f"c{i}" for i in range(10)]
DIRS = [f"d_{d}" for d in dsl.DIRS]
INTS = ["i1", "i2", "i3"]
SLOT_DOM = {**{c: COLS for c in COLS}, **{d: DIRS for d in DIRS}, **{i: INTS for i in INTS}}
LN2 = math.log(2)


@dataclass
class SynthConfig:
    seed: int = 0
    n_support: int = 8
    n_query: int = 5
    n_demo: int = 3
    n_alt: int = 2
    n_test: int = 3
    size_lo: int = 4
    size_hi: int = 9
    min_depth: int = 3
    bits_lo: float = 21.0          # innate description length window (bits, with the task's palette)
    bits_hi: float = 34.0
    gen_temp: float = 1.0
    max_depth: int = 4
    frag_lo: int = 2
    frag_hi: int = 5
    pool_sizes: tuple = (3, 4)
    p_palette: float = 0.75        # a re-sampled colour comes from the source inputs' palette with this probability
    check: str = "task"            # task | none
    check_budget: int = 5000
    oracle_a: float = 2.0
    min_family_reach: float = 0.6  # template: family-oracle correct on >= this share of the query tasks
    task_tries: int = 6            # parameter draws per source input set
    family_tries: int = 40         # candidate templates / pools per family slot
    src_tries: int = 60            # source input sets tried per family

    @property
    def n_tasks(self) -> int:
        return self.n_support + self.n_query

    @property
    def n_inputs(self) -> int:
        return self.n_demo * (1 + self.n_alt) + self.n_test


@dataclass
class SynthTask:
    task: Task                     # the ONLY thing a learner may receive
    test_out: list                 # scoring only
    program: str                   # analysis only
    src: str                       # EXPERIENCE task the inputs came from (analysis only)
    bits_innate: float
    checks: dict = field(default_factory=dict)

    def query_task(self) -> Task:
        """The task as a query (no alternative supports, as in the L1 evaluation protocol)."""
        t = self.task
        return Task(t.uid, t.demo_in, t.demo_out, t.test_in, [])


@dataclass
class Family:
    fid: str
    kind: str
    tasks: list
    info: dict = field(default_factory=dict)

    @property
    def support(self) -> list:
        return self.tasks[:self.info["n_support"]]

    @property
    def queries(self) -> list:
        return self.tasks[self.info["n_support"]:]


# ----------------------------------------------------------------------------------------------- inputs

_POOL: list | None = None


def input_pool(store: TaskStore | None = None) -> list:
    """[(tid, [distinct input grids])] for every EXPERIENCE task: its demo inputs, test inputs and the inputs of its
    alternative support sets. Inputs only: no outputs, no metadata. Never touches VAL splits."""
    global _POOL
    if _POOL is not None and store is None:
        return _POOL
    S = store or TaskStore()
    out = []
    for tid in S.split["EXPERIENCE"]:
        r = S._raw[tid]
        gs = [np.asarray(i, dtype=np.int8) for i, _ in r["train"]] + [np.asarray(i, dtype=np.int8) for i, _ in r["test"]]
        for sup in S._alt.get(tid, []):
            gs += [np.asarray(i, dtype=np.int8) for i, _ in sup]
        seen, uniq = set(), []
        for g in gs:
            k = gkey(g)
            if k not in seen:
                seen.add(k)
                uniq.append(g)
        out.append((tid, uniq))
    if store is None:
        _POOL = out
    return out


# ----------------------------------------------------------------------------------------------- programs

_REG = Registry()
INNATE_G = Grammar(_REG, dict(dsl.INNATE_LOGW))
_PRODS = INNATE_G.productions(range(10))


def innate_bits(e, colors) -> float:
    return -INNATE_G.logprior(e, colors) / LN2


def slots(e, kinds=("C", "D", "I"), path=()) -> list:
    """Paths of re-samplable nullary constants: colour literals (C), directions (D), integer constants (I)."""
    out = []
    n = e[0]
    if len(e) == 1:
        if ("C" in kinds and dsl.is_color_lit(n)) or ("D" in kinds and n in DIRS) or ("I" in kinds and n in INTS):
            out.append(path)
        return out
    for j, c in enumerate(e[1:]):
        out += slots(c, kinds, path + (j,))
    return out


def get_at(e, path):
    for j in path:
        e = e[1 + j]
    return e


def set_at(e, path, leaf: str):
    if not path:
        return (leaf,)
    j = path[0]
    kids = list(e[1:])
    kids[j] = set_at(kids[j], path[1:], leaf)
    return (e[0],) + tuple(kids)


def subst_x(e, r):
    if e == ("x",):
        return r
    return (e[0],) + tuple(subst_x(c, r) for c in e[1:])


def n_x(e) -> int:
    return (1 if e == ("x",) else 0) + sum(n_x(c) for c in e[1:])


def sample_program(rng, lo: int, hi: int, min_depth: int, cfg: SynthConfig, one_x: bool = False, tries: int = 400):
    for _ in range(tries):
        try:
            e = sample_expr(INNATE_G, _PRODS, rng, "G", 0, cfg.max_depth, cfg.gen_temp)
        except (EvalError, RecursionError):
            continue
        if not (lo <= size(e) <= hi) or depth(e) < min_depth:
            continue
        if one_x and n_x(e) != 1:
            continue
        return e
    return None


def _run(e, x):
    try:
        y = run(e, x, _REG)
    except (EvalError, RecursionError):
        return None
    if not isinstance(y, np.ndarray) or y.ndim != 2:
        return None
    return y


def _ok_pair(x, y) -> bool:
    if y is None or y.size < 2:
        return False
    if (y == y.flat[0]).all():                          # uniform output
        return False
    if x.shape == y.shape and bool((x == y).all()):     # identity on this pair
        return False
    return True


def _colors(grids) -> set:
    s = set()
    for g in grids:
        s |= set(np.unique(g).tolist())
    return s


def _resample(e, paths, rng, palette, cfg: SynthConfig):
    for p in paths:
        cur = get_at(e, p)[0]
        if dsl.is_color_lit(cur):
            if palette and rng.random() < cfg.p_palette:
                v = f"c{int(rng.choice(sorted(palette)))}"
            else:
                v = f"c{int(rng.integers(10))}"
        else:
            dom = SLOT_DOM[cur]
            v = dom[int(rng.integers(len(dom)))]
        e = set_at(e, p, v)
    return e


def _slots_matter(e, paths, xs, ys) -> bool:
    """Every slot matters: some other value of it changes (or invalidates) the output on some demo input."""
    for p in paths:
        cur = get_at(e, p)[0]
        hit = False
        for v in SLOT_DOM[cur]:
            if v == cur:
                continue
            e2 = set_at(e, p, v)
            for x, y in zip(xs, ys):
                y2 = _run(e2, x)
                if y2 is None or y2.shape != y.shape or not bool((y2 == y).all()):
                    hit = True
                    break
            if hit:
                break
        if not hit:
            return False
    return True


def build_task(e, grids, rng, cfg: SynthConfig, paths=()) -> tuple | None:
    """Run e on the source grids, keep valid non-identity pairs, split into demo / alt supports / test. Returns
    (demo_in, demo_out, alt, test_in, test_out) or None if degenerate."""
    pairs = []
    for x in grids:
        y = _run(e, x)
        if _ok_pair(x, y):
            pairs.append((x, y))
    need = cfg.n_inputs
    if len(pairs) < need:
        return None
    idx = rng.permutation(len(pairs))[:need]
    sel = [pairs[int(i)] for i in idx]
    nd = cfg.n_demo
    demo = sel[:nd]
    alt = [sel[nd * (1 + j): nd * (2 + j)] for j in range(cfg.n_alt)]
    test = sel[nd * (1 + cfg.n_alt):]
    if len({gkey(y) for _, y in demo}) == 1 or len({gkey(y) for _, y in test}) == 1:
        return None
    if len({gkey(y) for _, y in sel}) < 3:
        return None
    din, dout = [x for x, _ in demo], [y for _, y in demo]
    tin, tout = [x for x, _ in test], [y for _, y in test]
    cols = _colors(din + dout + tin)
    for n in _names(e):
        if dsl.is_color_lit(n) and int(n[1]) not in cols:
            return None
    if paths and not _slots_matter(e, paths, din, dout):
        return None
    return din, dout, alt, tin, tout


def _names(e, acc=None):
    acc = [] if acc is None else acc
    acc.append(e[0])
    for c in e[1:]:
        _names(c, acc)
    return acc


# ----------------------------------------------------------------------------------------------- grammars / checks


def oracle_grammar(programs: list, a: float) -> Grammar:
    """Dirichlet posterior around the innate prior with the summed production counts of `programs` as evidence."""
    ev: dict = {}
    for p in programs:
        e = parse(p) if isinstance(p, str) else p
        for n, k in PR.counts(e).items():
            ev[n] = ev.get(n, 0.0) + k
    return Grammar(_REG, PR.logw(PR.posterior(ev, PR.innate(), a)))


def search_outcome(task: Task, test_out: list, G: Grammar, budget: int, patience: int | None = None) -> dict:
    """Search as the learner's wake does with one grammar: select by log prior, score the selected program's test
    predictions (correct) and whether any found program is correct (reach). `patience` (evals after the first
    consistent program) is only used for oracle checks, where the selected program is found first."""
    clear_cache()
    res = enumerate_programs(task.demo_in, task.demo_out, task.test_in, G, budget, colors=task.colors(),
                             max_found=200, patience=patience)
    order = sorted(range(len(res.found)), key=lambda i: (-res.found[i].lp, i))

    def ok(f):
        return all(p is not None and p.shape == o.shape and bool((p == o).all()) for p, o in zip(f.preds, test_out))
    correct = bool(order) and ok(res.found[order[0]])
    reach = any(ok(f) for f in res.found)
    return {"solved": bool(res.found), "correct": correct, "reach": reach, "first": res.first_evals,
            "n_found": len(res.found), "evals": res.evals}


# ----------------------------------------------------------------------------------------------- families


def _uid(cfg, kind, fi, ti) -> str:
    return opaque(f"synth|{cfg.seed}|{kind}|{fi}|{ti}")


def _precandidate(cfg, e, paths, grids, src, rng):
    """Execution-only screen (no search): a few parameter draws of e on one source input set. Returns
    (program, built, src) passing the degeneracy filters and the innate-bits window, or None."""
    palette = _colors(grids)
    for _ in range(cfg.task_tries):
        e_t = _resample(e, paths, rng, palette, cfg) if paths else e
        built = build_task(e_t, grids, rng, cfg, paths)
        if built is None:
            continue
        din, dout, alt, tin, tout = built
        bits = innate_bits(e_t, _colors(din + dout + tin))
        if cfg.bits_lo <= bits <= cfg.bits_hi:
            return e_t, built, src
    return None


def _check(pc, cfg) -> dict | None:
    """Per-task difficulty filter: innate-hard (no correct program within cfg.check_budget under the innate grammar)
    and identifiable (the self-oracle grammar selects a correct program within cfg.check_budget)."""
    if cfg.check == "none":
        return {}
    e, (din, dout, alt, tin, tout), _ = pc
    t = Task("probe", din, dout, tin, [])
    inn = search_outcome(t, tout, INNATE_G, cfg.check_budget)
    if inn["reach"]:
        return {"fail": "innate_reach"}
    so = search_outcome(t, tout, oracle_grammar([e], cfg.oracle_a), cfg.check_budget, patience=1000)
    if not so["correct"]:
        return {"fail": "self_oracle"}
    return {"innate": inn, "self_oracle": so}


def _finish(cfg, kind, fi, ti, pc, checks) -> SynthTask:
    e, (din, dout, alt, tin, tout), src = pc
    t = Task(_uid(cfg, kind, fi, ti), din, dout, tin, [[(x, y) for x, y in a] for a in alt])
    return SynthTask(t, tout, to_str(e), src, innate_bits(e, t.colors()), checks)


FAILS: dict = {}       # per-process check-failure counts of the family being built (copied into Family.info)


def _rng(cfg, kind, fi, attempt):
    return np.random.default_rng([cfg.seed, KINDS.index(kind), fi, attempt])


def _family_reach(fam_tasks, cfg) -> dict:
    sup = [t.program for t in fam_tasks[:cfg.n_support]]
    G = oracle_grammar(sup, cfg.oracle_a)
    out = [search_outcome(t.query_task(), t.test_out, G, cfg.check_budget, patience=1000)
           for t in fam_tasks[cfg.n_support:]]
    return {"correct": sum(o["correct"] for o in out), "reach": sum(o["reach"] for o in out), "n": len(out)}


def _accept(cfg, kind, fi, pcs, max_checks: int, probe: int = 2) -> tuple:
    """Check pre-screened candidates in order until n_tasks pass. Abandon early if none of the first `probe` pass
    (the program/pool is innate-easy or unidentifiable) or after max_checks searches."""
    tasks, n_checked = [], 0
    for pc in pcs:
        if n_checked >= max_checks or (n_checked >= probe and not tasks):
            break
        n_checked += cfg.check != "none"
        chk = _check(pc, cfg)
        if "fail" in chk:
            FAILS[chk["fail"]] = FAILS.get(chk["fail"], 0) + 1
            continue
        tasks.append((pc, chk))
        if len(tasks) == cfg.n_tasks:
            break
    return [_finish(cfg, kind, fi, i, pc, chk) for i, (pc, chk) in enumerate(tasks)], n_checked


def _template_family(cfg, fi, pool) -> Family | None:
    kind = "template"
    n_checked = 0
    for attempt in range(cfg.family_tries):
        rng = _rng(cfg, kind, fi, attempt)
        e = sample_program(rng, cfg.size_lo, cfg.size_hi, cfg.min_depth, cfg)
        if e is None:
            continue
        paths = slots(e)
        if not paths:
            continue
        pcs, misses = [], 0
        for k in rng.permutation(len(pool))[:cfg.src_tries]:
            src, grids = pool[int(k)]
            pc = _precandidate(cfg, e, paths, grids, src, rng)
            if pc is None:
                misses += 1
                if not pcs and misses >= 8:
                    break
                continue
            pcs.append(pc)
            if len(pcs) == cfg.n_tasks + 8:
                break
        if len(pcs) < cfg.n_tasks:
            continue
        tasks, nc = _accept(cfg, kind, fi, pcs, cfg.n_tasks + 8)
        n_checked += nc
        if len(tasks) < cfg.n_tasks:
            continue
        info = {"n_support": cfg.n_support, "attempt": attempt, "template": to_str(e), "n_slots": len(paths),
                "n_checked": n_checked}
        if cfg.check != "none":
            fr = _family_reach(tasks, cfg)
            info["family_oracle"] = fr
            if fr["correct"] < cfg.min_family_reach * fr["n"]:
                continue
        return Family(f"template-{fi:02d}", kind, tasks, info)
    return None


def _negative_family(cfg, fi, pool) -> Family | None:
    kind = "negative"
    rng = _rng(cfg, kind, fi, 0)
    tasks: list = []
    n_checked = 0
    for k in rng.permutation(len(pool)):
        src, grids = pool[int(k)]
        for _ in range(4):                              # a few independent programs per source input set
            e = sample_program(rng, cfg.size_lo, cfg.size_hi, cfg.min_depth, cfg)
            if e is None:
                continue
            paths = slots(e)
            if not paths:
                continue
            pc = _precandidate(cfg, e, paths, grids, src, rng)
            if pc is None:
                continue
            n_checked += cfg.check != "none"
            chk = _check(pc, cfg)
            if "fail" in chk:
                FAILS[chk["fail"]] = FAILS.get(chk["fail"], 0) + 1
                continue
            tasks.append(_finish(cfg, kind, fi, len(tasks), pc, chk))
            break
        if len(tasks) == cfg.n_tasks:
            break
    if len(tasks) < cfg.n_tasks:
        return None
    info = {"n_support": cfg.n_support, "attempt": 0, "n_checked": n_checked}
    if cfg.check != "none":
        info["family_oracle"] = _family_reach(tasks, cfg)
    return Family(f"negative-{fi:02d}", kind, tasks, info)


def _frag_ok(f, ref_sets) -> bool:
    """A pool operation must be defined and non-identity on most reference inputs and not constant."""
    outs, good, tot = [], 0, 0
    for grids in ref_sets:
        for x in grids[:6]:
            tot += 1
            y = _run(f, x)
            if y is not None and _ok_pair(x, y):
                good += 1
                outs.append(gkey(y))
    return tot > 0 and good >= 0.5 * tot and len(set(outs)) >= 3


def _redundant_pairs(ops, ref_sets) -> set:
    """(i, j) such that applying op i then op j behaves like the identity, like op i alone or like op j alone on
    every reference input where all are defined (involutions, idempotent repeats, absorbing pairs)."""
    xs = [x for grids in ref_sets for x in grids[:6]]
    red = set()
    for i, a in enumerate(ops):
        for j, b in enumerate(ops):
            ab = subst_x(b, a)
            same = {"id": True, "a": True, "b": True}
            n = 0
            for x in xs:
                y = _run(ab, x)
                if y is None:
                    continue
                n += 1
                for k, z in (("id", x), ("a", _run(a, x)), ("b", _run(b, x))):
                    if z is None or z.shape != y.shape or not bool((z == y).all()):
                        same[k] = False
            if n and any(same.values()):
                red.add((i, j))
    return red


def _compose_family(cfg, fi, pool) -> Family | None:
    kind = "compose"
    n_checked = 0
    for attempt in range(cfg.family_tries):
        rng = _rng(cfg, kind, fi, attempt)
        ref = [pool[int(k)][1] for k in rng.permutation(len(pool))[:4]]
        npool = int(rng.choice(cfg.pool_sizes))
        ops, sigs = [], set()
        for _ in range(200):
            f = sample_program(rng, cfg.frag_lo, cfg.frag_hi, 2, cfg, one_x=True)
            if f is None or f in ops or not _frag_ok(f, ref):
                continue
            sig = b"".join(gkey(y) if (y := _run(f, x)) is not None else b"-" for x in ref[0][:6])
            if sig in sigs:
                continue
            sigs.add(sig)
            ops.append(f)
            if len(ops) == npool:
                break
        if len(ops) < npool:
            continue
        redundant = _redundant_pairs(ops, ref)
        seqs = []
        for L in (2, 3):
            for t in np.ndindex(*([npool] * L)):
                if any((t[j], t[j + 1]) in redundant for j in range(L - 1)):
                    continue
                e = ("x",)
                for j in t:
                    e = subst_x(ops[j], e)
                if cfg.size_lo <= size(e) <= cfg.size_hi and depth(e) >= cfg.min_depth:
                    seqs.append((tuple(int(j) for j in t), e))
        if len(seqs) < cfg.n_tasks:
            continue
        seq_order = [seqs[int(i)] for i in rng.permutation(len(seqs))]
        pcs, seq_of = [], []
        src_order = list(rng.permutation(len(pool)))
        si = 0
        for seq, e in seq_order:
            paths = slots(e, kinds=("C",))
            for _ in range(4):                          # a few source input sets per composition
                if si >= len(src_order):
                    break
                src, grids = pool[int(src_order[si])]
                si += 1
                pc = _precandidate(cfg, e, paths, grids, src, rng)
                if pc is not None:
                    pcs.append(pc)
                    seq_of.append(list(seq))
                    break
        if len(pcs) < cfg.n_tasks:
            continue
        # _accept keeps candidate order, so map accepted programs back to their compositions
        tasks, nc = _accept(cfg, kind, fi, pcs, cfg.n_tasks + 10, probe=4)
        n_checked += nc
        if len(tasks) < cfg.n_tasks:
            continue
        by_prog = {to_str(pc[0]): sq for pc, sq in zip(pcs, seq_of)}
        for t in tasks:
            t.checks["seq"] = by_prog[t.program]
        info = {"n_support": cfg.n_support, "attempt": attempt, "pool": [to_str(f) for f in ops],
                "seqs": [t.checks["seq"] for t in tasks], "n_checked": n_checked}
        if cfg.check != "none":
            info["family_oracle"] = _family_reach(tasks, cfg)
        return Family(f"compose-{fi:02d}", kind, tasks, info)
    return None


MAKERS = {"template": _template_family, "compose": _compose_family, "negative": _negative_family}


def make_family(kind: str, fi: int, cfg: SynthConfig | None = None, pool: list | None = None) -> Family | None:
    cfg = cfg or SynthConfig()
    FAILS.clear()
    fam = MAKERS[kind](cfg, fi, pool if pool is not None else input_pool())
    if fam is not None:
        fam.info["check_fails"] = dict(FAILS)
    return fam


def _mf(args):
    kind, fi, cfg = args
    return make_family(kind, fi, cfg)


def make_families(kinds=KINDS, n: int = 12, cfg: SynthConfig | None = None, workers: int = 1) -> list:
    cfg = cfg or SynthConfig()
    jobs = [(k, i, cfg) for k in kinds for i in range(n)]
    input_pool()
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as p:
            fams = p.map(_mf, jobs, chunksize=1)
    else:
        fams = [_mf(j) for j in jobs]
    return [f for f in fams if f is not None]


def config_dict(cfg: SynthConfig) -> dict:
    return asdict(cfg)
