"""Generated foundations FG (contract v4 5.2; ruling N9: scope label "generated-theory mathematics").

`foundation(seed, FormalBudget())` draws, from counter-based streams (formal.rand, STREAM_FORMAL), a multi-sorted
signature (sorts, constants, operators with arities) and **a finite model M first**: every sort gets a carrier
{0..n-1} with n >= 2 and every operator a table (affine maps mod n or random tables). Axioms are then drawn as
candidate equations `s = t` and one-premise Horn rules `s1 = t1 => s = t` and **kept only if valid in M** (checked
on every assignment). The database also has, per sort, the equality rules (reflexivity, symmetry, transitivity)
and, per operator, a congruence rule, all valid in any model where `=` is identity. Some equations carry a `$d`
pair (a restriction of a valid axiom, still valid).

Consequences, by soundness of these rules in M: every theorem of the foundation is true in M, so `|- x = y` for
distinct variables of one sort is **not** derivable (M has >= 2 elements); the theory is consistent and
non-trivial by construction. (The initial term model of the Horn theory also exists, as for any Horn theory.)
The contract's bounded check is run as well: admission requires that the trivial prover (provers.Saturation at
`beta_triv`) does not derive `x = y`. Notation is fully parenthesised prefix, so the grammar is unambiguous:
`( o2 a0 ( o1 c0 ) )`. Symbol names carry no human meaning (strict track: s<k>, o<k>, c<k>, a<i>/b<i>).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from .kernel import PROVABLE, Axiom, Foundation, format_foundation
from .rand import PH_GEN, PH_GEN_WALK, Draws, STREAM_FORMAL, hash4

SCOPE_FG = "generated-theory mathematics"
_VAR_LETTERS = "abde"          # sort k variables: letter k + index (no 'c': constants are c<k>)


@dataclass(frozen=True)
class FormalBudget:
    n_sorts: tuple = (1, 2)
    n_ops: tuple = (2, 4)            # operators of arity >= 1
    n_consts: tuple = (1, 2)
    arity_max: int = 2
    carrier: tuple = (2, 4)          # model carrier size per sort
    n_vars: int = 6                  # variables per sort (>= 2 * arity_max)
    n_eqs: tuple = (2, 5)            # generated equation axioms
    n_horn: tuple = (0, 2)           # generated one-premise Horn rules
    term_depth: int = 2
    axiom_vars: int = 3              # variables usable in a generated axiom, per sort
    p_affine: int = 768              # /1024: operator interpreted by an affine map (else a random table)
    p_dv: int = 256                  # /1024: an equation with >= 2 variables of one sort gets a $d pair
    beta_triv: int = 200             # admission: the trivial prover must not derive x = y at this cost
    max_cands: int = 3000            # candidate draws for all generated axioms together
    max_walk: int = 16               # admitted seed walk


@dataclass
class Model:
    carriers: tuple                  # carrier size per sort
    consts: dict                     # name -> (sort, value)
    ops: dict                        # name -> (argsorts, sort, table: dict args -> value)
    label_op: dict = field(default_factory=dict)   # syntax label -> (op/const name, child index per argument)

    def eval(self, t, env: dict) -> int:
        if not isinstance(t, tuple):
            return env[t]
        name, perm = self.label_op[t[0]]
        if name in self.consts:
            return self.consts[name][1]
        return self.ops[name][2][tuple(self.eval(t[1 + i], env) for i in perm)]


@dataclass(frozen=True)
class Generated:
    foundation: Foundation
    model: Model
    seed: int
    seed_used: int
    tries: int
    scope: str = SCOPE_FG
    meta: dict = field(default_factory=dict)


def _vars(sort: int, n: int) -> list:
    return [f"{_VAR_LETTERS[sort]}{i}" for i in range(n)]


def _draw(seed: int, b: FormalBudget):
    d = Draws(seed, PH_GEN)
    ns = d.between(b.n_sorts)
    carriers = tuple(d.between(b.carrier) for _ in range(ns))
    consts = {}
    for i in range(d.between(b.n_consts)):
        s = d.below(ns)
        consts[f"c{i}"] = (s, d.below(carriers[s]))
    ops = {}
    for i in range(d.between(b.n_ops)):
        ar = 1 + d.below(b.arity_max)
        args = tuple(d.below(ns) for _ in range(ar))
        s = d.below(ns)
        dom = list(itertools.product(*[range(carriers[a]) for a in args]))
        if d.chance(b.p_affine):
            co = [d.below(carriers[s]) for _ in args]
            k = d.below(carriers[s])
            table = {x: (sum(c * v for c, v in zip(co, x)) + k) % carriers[s] for x in dom}
        else:
            table = {x: d.below(carriers[s]) for x in dom}
        ops[f"o{i}"] = (args, s, table)
    return d, ns, carriers, consts, ops


def _term(d: Draws, sort, depth, b, consts, ops):
    """Random term tree over (kind, name, children) with variables ('v', sort, i)."""
    leaves = [("c", n) for n, (s, _v) in consts.items() if s == sort]
    nodes = [n for n, (_a, s, _t) in ops.items() if s == sort]
    if depth > 0 and nodes and d.below(3) != 0:
        n = nodes[d.below(len(nodes))]
        return ("o", n, tuple(_term(d, a, depth - 1, b, consts, ops) for a in ops[n][0]))
    if leaves and d.below(4) == 0:
        return leaves[d.below(len(leaves))]
    return ("v", sort, d.below(b.axiom_vars))


def _tvars(t, out):
    if t[0] == "v":
        if t not in out:
            out.append(t)
    elif t[0] == "o":
        for c in t[2]:
            _tvars(c, out)
    return out


def _teval(t, env, consts, ops):
    if t[0] == "v":
        return env[t]
    if t[0] == "c":
        return consts[t[1]][1]
    return ops[t[1]][2][tuple(_teval(c, env, consts, ops) for c in t[2])]


def _envs(vs, carriers):
    for vals in itertools.product(*[range(carriers[v[1]]) for v in vs]):
        yield dict(zip(vs, vals))


def _tsyms(t) -> list:
    if t[0] == "v":
        return [f"{_VAR_LETTERS[t[1]]}{t[2]}"]
    if t[0] == "c":
        return [t[1]]
    return ["(", t[1]] + [s for c in t[2] for s in _tsyms(c)] + [")"]


def _canon_eq(s, t):
    """Key of an equation up to variable renaming (first occurrence) and orientation."""
    def key(a, b):
        ren = {}
        for v in _tvars(a, []) + _tvars(b, []):
            ren.setdefault(v, ("v", v[1], len([1 for w in ren if w[1] == v[1]])))

        def r(x):
            return ren[x] if x[0] == "v" else (x if x[0] == "c" else ("o", x[1], tuple(r(c) for c in x[2])))
        return (r(a), r(b))
    return min(key(s, t), key(t, s))


def _sort_of(t, consts, ops):
    return t[1] if t[0] == "v" else (consts[t[1]][0] if t[0] == "c" else ops[t[1]][1])


def foundation_text(seed: int, b: FormalBudget = FormalBudget()):
    """(canonical foundation bytes, Model, meta) for one draw; meta['ok'] False if too few axioms were found."""
    d, ns, carriers, consts, ops = _draw(seed, b)
    n_eqs, n_horn = d.between(b.n_eqs), d.between(b.n_horn)
    eqs, horns, keys, cands = [], [], set(), 0
    while (len(eqs) < n_eqs or len(horns) < n_horn) and cands < b.max_cands:
        cands += 1
        horn = len(eqs) >= n_eqs
        s0 = d.below(ns)
        lhs, rhs = _term(d, s0, b.term_depth, b, consts, ops), _term(d, s0, b.term_depth, b, consts, ops)
        vs = _tvars(lhs, _tvars(rhs, []))
        if lhs == rhs or not vs or (lhs[0] == "v" and rhs[0] == "v"):
            continue
        if not horn:
            if not all(_teval(lhs, e, consts, ops) == _teval(rhs, e, consts, ops) for e in _envs(vs, carriers)):
                continue
            k = _canon_eq(lhs, rhs)
            if k in keys:
                continue
            keys.add(k)
            dvp = ()
            same = [(x, y) for x, y in itertools.combinations(vs, 2) if x[1] == y[1]]
            if same and d.chance(b.p_dv):
                dvp = (same[d.below(len(same))],)
            eqs.append((lhs, rhs, dvp))
            continue
        s1 = d.below(ns)
        p_l, p_r = _term(d, s1, b.term_depth - 1, b, consts, ops), _term(d, s1, b.term_depth - 1, b, consts, ops)
        allv = _tvars(p_l, _tvars(p_r, list(vs)))
        if p_l == p_r:
            continue
        env = list(_envs(allv, carriers))
        prem = [_teval(p_l, e, consts, ops) == _teval(p_r, e, consts, ops) for e in env]
        concl = [_teval(lhs, e, consts, ops) == _teval(rhs, e, consts, ops) for e in env]
        if all(prem) or not any(prem) or all(concl) or any(p and not c for p, c in zip(prem, concl)):
            continue
        horns.append((p_l, p_r, lhs, rhs))
    # ---- assemble the database
    vars_ = [v for s in range(ns) for v in _vars(s, b.n_vars)]
    sorts = [f"s{s}" for s in range(ns)]
    sym_consts = ["(", ")", "=", PROVABLE, "wff"] + sorts + sorted(ops, key=lambda x: int(x[1:])) + \
        sorted(consts, key=lambda x: int(x[1:]))
    floats = [(f"f{v}", f"s{s}", v) for s in range(ns) for v in _vars(s, b.n_vars)]
    vi = {v: i for i, v in enumerate(vars_)}

    def st(*syms):
        return tuple(syms)

    def eq(a, b2):
        return st(PROVABLE, *a, "=", *b2)
    axioms, label_op = [], {}
    for s in range(ns):
        x, y = _vars(s, 2)
        axioms.append(Axiom(f"weq{s}", (), (), st("wff", x, "=", y)))
    for name in sorted(consts, key=lambda x: int(x[1:])):
        axioms.append(Axiom(f"t{name}", (), (), st(f"s{consts[name][0]}", name)))
        label_op[f"t{name}"] = (name, ())
    arg_vars = {}
    for name in sorted(ops, key=lambda x: int(x[1:])):
        args, rs, _t = ops[name]
        used, xs, ys = {}, [], []
        for a in args:
            k = used.get(a, 0)
            xs.append(_vars(a, b.n_vars)[k])
            used[a] = k + 1
        for a in args:
            k = used.get(a, 0)
            ys.append(_vars(a, b.n_vars)[k])
            used[a] = k + 1
        arg_vars[name] = (xs, ys)
        axioms.append(Axiom(f"t{name}", (), (), st(f"s{rs}", "(", name, *xs, ")")))
        fl = sorted(xs, key=vi.__getitem__)          # tree children follow mandatory $f order
        label_op[f"t{name}"] = (name, tuple(fl.index(x) for x in xs))
    for s in range(ns):
        x, y, z = _vars(s, 3)
        axioms.append(Axiom(f"eqr{s}", (), (), eq([x], [x])))
        axioms.append(Axiom(f"eqs{s}", ((f"eqs{s}.1", eq([x], [y])),), (), eq([y], [x])))
        axioms.append(Axiom(f"eqt{s}", ((f"eqt{s}.1", eq([x], [y])), (f"eqt{s}.2", eq([y], [z]))), (),
                            eq([x], [z])))
    for name in sorted(ops, key=lambda x: int(x[1:])):
        xs, ys = arg_vars[name]
        hy = tuple((f"cg{name}.{i + 1}", eq([x], [y])) for i, (x, y) in enumerate(zip(xs, ys)))
        axioms.append(Axiom(f"cg{name}", hy, (), eq(["(", name, *xs, ")"], ["(", name, *ys, ")"])))
    for i, (lhs, rhs, dvp) in enumerate(eqs):
        dv = [(_tsyms(p)[0], _tsyms(q)[0]) for p, q in dvp]
        dv = tuple(sorted(((a, b2) if vi[a] < vi[b2] else (b2, a) for a, b2 in dv),
                          key=lambda p: (vi[p[0]], vi[p[1]])))
        axioms.append(Axiom(f"ax{i}", (), dv, eq(_tsyms(lhs), _tsyms(rhs))))
    for i, (p_l, p_r, lhs, rhs) in enumerate(horns):
        axioms.append(Axiom(f"hr{i}", ((f"hr{i}.1", eq(_tsyms(p_l), _tsyms(p_r))),), (),
                            eq(_tsyms(lhs), _tsyms(rhs))))
    text = format_foundation(sym_consts, vars_, floats, axioms)
    model = Model(carriers, dict(consts), {n: o for n, o in ops.items()}, label_op)
    meta = {"n_sorts": ns, "carriers": list(carriers), "n_ops": len(ops), "n_consts": len(consts),
            "n_eqs": len(eqs), "n_horn": len(horns), "n_dv_axioms": sum(1 for e in eqs if e[2]),
            "candidates": cands, "ok": len(eqs) == n_eqs and len(horns) == n_horn}
    return text, model, meta


def model_holds(g, model: Model, stmt) -> bool:
    """Is the |- statement (an equation) true in the model for every assignment? (Grammar g of the foundation.)
    Evaluated on all assignments at once: every subterm is a numpy table with one axis per variable (length 1 where
    it does not occur) and broadcasting enumerates the full product. Same semantics as model_holds_slow."""
    import numpy as np
    body = g.parse_stmt(tuple(stmt))
    if body is None or not isinstance(body, tuple) or not body[0].startswith("weq"):
        return False
    vs = []
    for c in body[1:]:
        _collect(c, vs)
    sizes = [model.carriers[int(g.fd.sort[v][1:])] for v in vs]
    axis = {v: i for i, v in enumerate(vs)}
    tabs = model.__dict__.setdefault("_np_tables", {})

    def table(name):
        if name not in tabs:
            args, _s, tab = model.ops[name]
            arr = np.zeros([model.carriers[a] for a in args], np.int8)
            for k, val in tab.items():
                arr[k] = val
            tabs[name] = arr
        return tabs[name]

    def ev(t):
        if not isinstance(t, tuple):
            shape = [1] * len(vs)
            shape[axis[t]] = sizes[axis[t]]
            return np.arange(sizes[axis[t]], dtype=np.int8).reshape(shape)
        name, perm = model.label_op[t[0]]
        if name in model.consts:
            return np.full([1] * len(vs), model.consts[name][1], np.int8)
        return table(name)[tuple(ev(t[1 + i]) for i in perm)]
    return bool(np.all(ev(body[1]) == ev(body[2])))


def parse_fg(g, tc: str, toks):
    """Linear-time parser for generated foundations (fully parenthesised prefix terms, `wff` = `term = term`), the
    semantic oracle's parser (R2 N12: logic.Grammar.parse is superlinear on long ill-typed strings). Returns the
    same tree as Grammar.parse, or None."""
    toks = tuple(toks)
    if not hasattr(g, "_fg_tables"):
        const, ops, weq = {}, {}, {}
        for r in g.by_label.values():
            if len(r.pattern) == 1 and not r.args:
                const[r.pattern[0]] = r
            elif len(r.pattern) >= 3 and r.pattern[0] == "(" and r.pattern[-1] == ")":
                ops[r.pattern[1]] = r
            elif r.tc == "wff" and len(r.pattern) == 3 and r.pattern[1] == "=":
                weq[r.argsorts[0]] = r
        g._fg_tables = (const, ops, weq)
    const, ops, weq = g._fg_tables
    sort = g.fd.sort

    def term(i):
        if i >= len(toks):
            return None, i
        t = toks[i]
        if t in sort:
            return t, i + 1
        if t in const:
            return (const[t].label,), i + 1
        if t != "(" or i + 1 >= len(toks) or toks[i + 1] not in ops:
            return None, i
        r = ops[toks[i + 1]]
        kids, j = {}, i + 2
        for v in r.pattern[2:-1]:
            k, j = term(j)
            if k is None or g.sort_of(k) != sort[v]:
                return None, i
            kids[v] = k
        if j >= len(toks) or toks[j] != ")":
            return None, i
        return (r.label,) + tuple(kids[v] for v in r.args), j + 1
    if tc == "wff":
        lhs, j = term(0)
        if lhs is None or j >= len(toks) or toks[j] != "=":
            return None
        rhs, k = term(j + 1)
        r = weq.get(g.sort_of(lhs)) if rhs is not None else None
        if r is None or k != len(toks) or g.sort_of(rhs) != r.argsorts[1]:
            return None
        return (r.label, lhs, rhs)
    t, j = term(0)
    return t if t is not None and j == len(toks) and g.sort_of(t) == tc else None


def model_rule_holds(g, model: Model, stmt, ehyps=()) -> bool:
    """Is `ehyps => stmt` a valid local rule in the model (all hypotheses equations; vectorised like model_holds)?
    False if any statement does not parse as an equation."""
    import numpy as np
    bodies = [parse_fg(g, "wff", tuple(s)[1:]) if len(s) >= 2 and s[0] == PROVABLE else None
              for s in (stmt,) + tuple(ehyps)]
    if any(b is None or not isinstance(b, tuple) or not b[0].startswith("weq") for b in bodies):
        return False
    vs = []
    for b in bodies:
        for c in b[1:]:
            _collect(c, vs)
    sizes = [model.carriers[int(g.fd.sort[v][1:])] for v in vs]
    axis = {v: i for i, v in enumerate(vs)}
    tabs = model.__dict__.setdefault("_np_tables", {})

    def ev(t):
        if not isinstance(t, tuple):
            shape = [1] * len(vs)
            shape[axis[t]] = sizes[axis[t]]
            return np.arange(sizes[axis[t]], dtype=np.int8).reshape(shape)
        name, perm = model.label_op[t[0]]
        if name in model.consts:
            return np.full([1] * len(vs), model.consts[name][1], np.int8)
        if name not in tabs:
            args, _s, tab = model.ops[name]
            arr = np.zeros([model.carriers[a] for a in args], np.int8)
            for k, val in tab.items():
                arr[k] = val
            tabs[name] = arr
        return tabs[name][tuple(ev(t[1 + i]) for i in perm)]
    ok = ev(bodies[0][1]) == ev(bodies[0][2])
    for b in bodies[1:]:
        ok = np.logical_or(ok, ev(b[1]) != ev(b[2]))
    return bool(np.all(ok))


def model_holds_slow(g, model: Model, stmt) -> bool:
    """Reference definition of model_holds: enumerate every assignment (exponential; tests only)."""
    body = g.parse_stmt(tuple(stmt))
    if body is None or not isinstance(body, tuple) or not body[0].startswith("weq"):
        return False
    vs = []
    for c in body[1:]:
        _collect(c, vs)
    sorts = [int(g.fd.sort[v][1:]) for v in vs]
    for vals in itertools.product(*[range(model.carriers[s]) for s in sorts]):
        env = dict(zip(vs, vals))
        if model.eval(body[1], env) != model.eval(body[2], env):
            return False
    return True


def _collect(t, out):
    if isinstance(t, tuple):
        for c in t[1:]:
            _collect(c, out)
    elif t not in out:
        out.append(t)


def foundation(seed: int, b: FormalBudget = FormalBudget(), admit: bool = True) -> Generated:
    """An admitted generated foundation. Walks seed_used = seed, h(seed, 1), h(seed, 2), ... until the draw has
    its full axiom count and (admit=True) the trivial prover does not derive `x = y` at b.beta_triv."""
    from .logic import Grammar
    from .provers import Saturation
    for i in range(b.max_walk):
        su = seed if i == 0 else hash4(seed, PH_GEN_WALK, STREAM_FORMAL, i)
        text, model, meta = foundation_text(su, b)
        if not meta["ok"]:
            continue
        fd = Foundation(text)
        g = Grammar(fd)
        if not all(model_holds(g, model, ax.stmt) for ax in fd.axioms if ax.stmt[0] == PROVABLE and not ax.ehyps):
            raise AssertionError("generated axiom not valid in its model")          # cannot happen
        if admit:
            sat = Saturation(fd, b.beta_triv)
            trivial = [s for s in range(meta["n_sorts"])
                       if sat.find((PROVABLE, *_vars(s, 2)[:1], "=", _vars(s, 2)[1])) is not None]
            meta["admission"] = {"beta_triv": b.beta_triv, "sat_items": len(sat.items),
                                 "sat_complete": sat.complete, "x_eq_y_trivial": trivial}
            if trivial:
                continue
        return Generated(fd, model, seed, su, i + 1, SCOPE_FG, meta)
    raise ValueError(f"no admitted foundation within {b.max_walk} draws from seed {seed}")
