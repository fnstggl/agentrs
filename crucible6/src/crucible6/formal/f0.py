"""F0, the declared minimal logic (contract v4 5.2; ruling N8), and its reference corpus (E8 T1).

F0 = implicational propositional calculus plus equality over a small free term signature, 32 labels
(foundations/F0.mm, pinned by F0_SHA256):
* sorts `wff`, `term`; 8 wff variables (ph ps ch th ta et ze si) and 8 term variables (x y z w v u r q);
* syntax: `( ph -> ps )`, `x = y`, the constant `0`, `( f x )`, `( g x y )`;
* ax-1 `( ph -> ( ps -> ph ) )`, ax-2 (self-distributivity), ax-3 = Peirce's law `( ( ( ph -> ps ) -> ph ) -> ph )`
  (classical implicational calculus), ax-mp (modus ponens);
* equality: ax-eqr `x = x`, ax-eqe `( x = y -> ( x = z -> y = z ) )` (Euclid; with ax-eqr it gives symmetry and
  transitivity), and one congruence axiom per argument of f and g.
Soundness model: two-valued wffs, `=` identity on any non-empty domain with any f, g. So `|- ph` and `|- x = y` are
not derivable. Written by WS-H; to be reviewed by WS-R (N8).

`corpus()` builds the hand-written T1 corpus (CORPUS: name, hypotheses, statement, derivation) with
`logic.Builder`, submitting each theorem to a fresh registry in order so later theorems cite earlier ones as
thm.<k>. The canonical corpus text (all submissions concatenated) is pinned by CORPUS_SHA256.
"""
from __future__ import annotations

import hashlib
import itertools
import os

from .kernel import Budget, Foundation
from .logic import Builder
from .registry import Registry

F0_PATH = os.path.join(os.path.dirname(__file__), "foundations", "F0.mm")
F0_SHA256 = "935dc5aeb86eeae16e1c8fb14c6a0435c09becdf75839febc9b2c4b087541ca8"
SCOPE_F0 = "declared minimal logic F0"


def load_f0() -> Foundation:
    with open(F0_PATH, "rb") as fh:
        fd = Foundation(fh.read())
    if fd.hash != F0_SHA256:
        raise ValueError(f"F0 hash mismatch: {fd.hash}")
    return fd


def _mp(B, a, b):
    return B.app("ax-mp", a, b)


# Each derivation is a function (B, H, T) -> Node: B = Builder, H(i) = hypothesis i, T[name] = registry label.
CORPUS = [
    ("id", [], "( ph -> ph )", lambda B, H, T: _mp(
        B, B.app("ax-1", ph="ph", ps="ph"),
        _mp(B, B.app("ax-1", ph="ph", ps="( ph -> ph )"), B.app("ax-2", ph="ph", ps="( ph -> ph )", ch="ph")))),
    ("a1i", ["ph"], "( ps -> ph )", lambda B, H, T: _mp(B, H(0), B.app("ax-1", ph="ph", ps="ps"))),
    ("a2i", ["( ph -> ( ps -> ch ) )"], "( ( ph -> ps ) -> ( ph -> ch ) )",
     lambda B, H, T: _mp(B, H(0), B.app("ax-2", ph="ph", ps="ps", ch="ch"))),
    ("mpd", ["( ph -> ps )", "( ph -> ( ps -> ch ) )"], "( ph -> ch )",
     lambda B, H, T: _mp(B, H(0), B.app(T["a2i"], H(1)))),
    ("syl", ["( ph -> ps )", "( ps -> ch )"], "( ph -> ch )",
     lambda B, H, T: B.app(T["mpd"], H(0), B.app(T["a1i"], H(1), ps="ph"))),
    ("mpi", ["ps", "( ph -> ( ps -> ch ) )"], "( ph -> ch )",
     lambda B, H, T: B.app(T["mpd"], B.app(T["a1i"], H(0), ps="ph"), H(1))),
    ("com12", ["( ph -> ( ps -> ch ) )"], "( ps -> ( ph -> ch ) )",
     lambda B, H, T: B.app(T["syl"], B.app("ax-1", ph="ps", ps="ph"), B.app(T["a2i"], H(0)))),
    ("a1d", ["( ph -> ps )"], "( ph -> ( ch -> ps ) )",
     lambda B, H, T: B.app(T["syl"], H(0), B.app("ax-1", ph="ps", ps="ch"))),
    ("imim2i", ["( ph -> ps )"], "( ( ch -> ph ) -> ( ch -> ps ) )",
     lambda B, H, T: B.app(T["a2i"], B.app(T["a1i"], H(0), ps="ch"))),
    ("imim1i", ["( ph -> ps )"], "( ( ps -> ch ) -> ( ph -> ch ) )",
     lambda B, H, T: B.app(T["mpd"], B.app(T["a1i"], H(0), ps="( ps -> ch )"),
                           B.app(T["syl"], B.app("ax-1", ph="( ps -> ch )", ps="ph"),
                                 B.app("ax-2", ph="ph", ps="ps", ch="ch")))),
    ("pm2.43i", ["( ph -> ( ph -> ps ) )"], "( ph -> ps )",
     lambda B, H, T: B.app(T["mpd"], B.app(T["id"], ph="ph"), H(0))),
    ("peircei", ["( ( ph -> ps ) -> ph )"], "ph", lambda B, H, T: _mp(B, H(0), B.app("ax-3", ph="ph", ps="ps"))),
    ("eqcom", [], "( x = y -> y = x )",
     lambda B, H, T: B.app(T["mpi"], B.app("ax-eqr", x="x"), B.app("ax-eqe", x="x", y="y", z="x"))),
    ("eqcomi", ["x = y"], "y = x", lambda B, H, T: _mp(B, H(0), B.app(T["eqcom"], x="x", y="y"))),
    ("eqtr", [], "( x = y -> ( y = z -> x = z ) )",
     lambda B, H, T: B.app(T["syl"], B.app(T["eqcom"], x="x", y="y"), B.app("ax-eqe", x="y", y="x", z="z"))),
    ("eqtri", ["x = y", "y = z"], "x = z", lambda B, H, T: _mp(B, H(1), _mp(B, H(0), B.app(T["eqtr"], x="x", y="y", z="z")))),
    ("eqtr3i", ["x = y", "x = z"], "y = z", lambda B, H, T: _mp(B, H(1), _mp(B, H(0), B.app("ax-eqe", x="x", y="y", z="z")))),
    ("ffcong", [], "( x = y -> ( f ( f x ) ) = ( f ( f y ) ) )",
     lambda B, H, T: B.app(T["syl"], B.app("ax-cf", x="x", y="y"), B.app("ax-cf", x="( f x )", y="( f y )"))),
    ("gcongi", ["x = y", "z = w"], "( g x z ) = ( g y w )",
     lambda B, H, T: B.app(T["eqtri"], _mp(B, H(0), B.app("ax-cg1", x="x", y="y", z="z")),
                           _mp(B, H(1), B.app("ax-cg2", x="z", y="w", z="y")))),
    ("gfcong", [], "( x = y -> ( g ( f x ) z ) = ( g ( f y ) z ) )",
     lambda B, H, T: B.app(T["syl"], B.app("ax-cf", x="x", y="y"),
                           B.app("ax-cg1", x="( f x )", y="( f y )", z="z"))),
    ("eqcom2", [], "( ( f x ) = ( g y 0 ) -> ( g y 0 ) = ( f x ) )",
     lambda B, H, T: B.app(T["eqcom"], x="( f x )", y="( g y 0 )")),
]


def corpus(budget: Budget = Budget()):
    """[(name, Theorem, Verdict)] in registry order, plus the registry. Raises if any theorem is not ACCEPTed."""
    from .logic import node_theorem
    fd = load_f0()
    reg = Registry(fd, SCOPE_F0)
    B = Builder(fd, reg)
    T, out = {}, []
    for name, hyps, body, der in CORPUS:
        hyp_nodes = [B.hyp(i, h) for i, h in enumerate(hyps)]
        node = der(B, lambda i: hyp_nodes[i], T)
        if B.g.ser(node.stmt) != tuple(body.split()):
            raise ValueError(f"{name}: derived {' '.join(B.g.ser(node.stmt))}, declared {body}")
        thm = node_theorem(B.g, B.rules, node, tuple(n.stmt for n in hyp_nodes))
        v, idx = reg.submit(thm, budget, submitter="WS-H/F0-corpus")
        if not v.accepted or idx != len(out):
            raise ValueError(f"{name}: {v}")
        T[name] = f"thm.{idx}"
        out.append((name, thm, v))
        B.refresh()
    return out, reg


def corpus_text() -> str:
    from .kernel import format_theorem
    items, _reg = corpus()
    return "".join(f"# {name}\n{format_theorem(thm)}" for name, thm, _v in items)


CORPUS_SHA256 = "4b3f7356cf7339a3bacd13714ffa09e545d635bf9b62f9ad4bb08ea6f2d45145"


def f0_models(n: int = 6):
    """Finite test models of F0 (E8 T1(d)): two-valued wffs; term domain {0, 1, 2} with tables for f and g and a
    value for 0. Model k: 0 -> k mod 3, f(a) = (a (k + 1) + k) mod 3, g(a, b) = (2 a + b (k + 2) + k^2) mod 3."""
    out = []
    for k in range(n):
        f = {a: (a * (k + 1) + k) % 3 for a in range(3)}
        g = {(a, b): (a * 2 + b * (k + 2) + k * k) % 3 for a in range(3) for b in range(3)}
        out.append((k % 3, f, g))
    return out


def f0_holds(stmt, models=None) -> bool:
    """Is the F0 |- statement true for every assignment in every given model (default: f0_models())?"""
    from .logic import Grammar
    fd = load_f0()
    body = Grammar(fd).parse_stmt(tuple(stmt))
    if body is None:
        return False
    wv, tv = [], []

    def collect(t):
        if isinstance(t, tuple):
            for c in t[1:]:
                collect(c)
        elif t not in wv and t not in tv:
            (wv if fd.sort[t] == "wff" else tv).append(t)
    collect(body)
    for zero, f, gg in models or f0_models():
        def term(t, env):
            if not isinstance(t, tuple):
                return env[t]
            if t[0] == "t0":
                return zero
            if t[0] == "tf":
                return f[term(t[1], env)]
            return gg[(term(t[1], env), term(t[2], env))]

        def wff(t, env):
            if not isinstance(t, tuple):
                return env[t]
            if t[0] == "wi":
                return (not wff(t[1], env)) or wff(t[2], env)
            return term(t[1], env) == term(t[2], env)
        for wvals in itertools.product((False, True), repeat=len(wv)):
            for tvals in itertools.product(range(3), repeat=len(tv)):
                env = dict(zip(wv, wvals))
                env.update(zip(tv, tvals))
                if not wff(body, env):
                    return False
    return True


def f0_models_strong():
    """The E8/v2 semantic oracle for F0 (R2 G3): (n, zero, f, g) for every interpretation on 1- and 2-element
    domains (129 models), the six f0_models() (n = 3) and 16 + 16 deterministic random ones on 3 and 4 elements.
    Two-valued wffs, '=' is identity."""
    import itertools as it
    from .rand import Draws
    out = [(1, 0, (0,), ((0,),))]
    for zero in range(2):
        for f in it.product(range(2), repeat=2):
            for gv in it.product(range(2), repeat=4):
                out.append((2, zero, f, (gv[0:2], gv[2:4])))
    for zero, f, g in f0_models():
        out.append((3, zero, tuple(f[a] for a in range(3)), tuple(tuple(g[(a, b)] for b in range(3)) for a in range(3))))
    d = Draws(20_261_206, 9)                       # rand.PH_F0_MODELS
    for n in (3, 4):
        for _k in range(16):
            out.append((n, d.below(n), tuple(d.below(n) for _ in range(n)),
                        tuple(tuple(d.below(n) for _ in range(n)) for _ in range(n))))
    return out


def parse_f0(tc: str, toks):
    """Linear-time parser for F0 (one-token lookahead after "(": f / g start a term), the semantic oracle's parser
    (R2 N12). Returns the same tree as logic.Grammar.parse (labels wi, weq, t0, tf, tg), or None."""
    toks = tuple(toks)
    fd = load_f0()
    sort = fd.sort

    def term(i):
        if i >= len(toks):
            return None, i
        t = toks[i]
        if sort.get(t) == "term":
            return t, i + 1
        if t == "0":
            return ("t0",), i + 1
        if t == "(" and i + 1 < len(toks) and toks[i + 1] in ("f", "g"):
            n = 1 if toks[i + 1] == "f" else 2
            kids, j = [], i + 2
            for _ in range(n):
                k, j = term(j)
                if k is None:
                    return None, i
                kids.append(k)
            if j < len(toks) and toks[j] == ")":
                return ("tf" if n == 1 else "tg",) + tuple(kids), j + 1
        return None, i

    def wff(i):
        if i >= len(toks):
            return None, i
        t = toks[i]
        if sort.get(t) == "wff":
            return t, i + 1
        if t == "(" and not (i + 1 < len(toks) and toks[i + 1] in ("f", "g")):
            a, j = wff(i + 1)
            if a is None or j >= len(toks) or toks[j] != "->":
                return None, i
            b, k = wff(j + 1)
            if b is None or k >= len(toks) or toks[k] != ")":
                return None, i
            return ("wi", a, b), k + 1
        lhs, j = term(i)
        if lhs is None or j >= len(toks) or toks[j] != "=":
            return None, i
        rhs, k = term(j + 1)
        return (("weq", lhs, rhs), k) if rhs is not None else (None, i)
    t, j = (wff if tc == "wff" else term)(0)
    return t if t is not None and j == len(toks) else None


def f0_rule_holds(stmt, ehyps=(), models=None) -> bool:
    """Is `ehyps => stmt` a valid local rule of F0 (every assignment satisfying every hypothesis satisfies the
    statement) in every model of f0_models_strong() (or the given (n, zero, f, g) models)? Vectorised over all
    assignments; a statement or hypothesis that does not parse as a |- wff makes the answer False."""
    import numpy as np
    fd = load_f0()
    trees = [parse_f0("wff", tuple(s)[1:]) if len(s) >= 2 and s[0] == "|-" else None for s in (stmt,) + tuple(ehyps)]
    if any(t is None for t in trees):
        return False
    vs = []
    for t in trees:
        _collect_vars(t, vs)
    ax = {v: i for i, v in enumerate(vs)}
    for n, zero, f, gt in models or f0_models_strong():
        fa, ga = np.asarray(f, np.int8), np.asarray(gt, np.int8)

        def var(v, size):
            shape = [1] * len(vs)
            shape[ax[v]] = size
            return np.arange(size, dtype=np.int8).reshape(shape)

        def term(t):
            if not isinstance(t, tuple):
                return var(t, n)
            if t[0] == "t0":
                return np.full([1] * len(vs), zero, np.int8)
            if t[0] == "tf":
                return fa[term(t[1])]
            return ga[term(t[1]), term(t[2])]

        def wff(t):
            if not isinstance(t, tuple):
                return var(t, 2).astype(bool)
            if t[0] == "wi":
                return np.logical_or(np.logical_not(wff(t[1])), wff(t[2]))
            return term(t[1]) == term(t[2])
        ok = wff(trees[0])
        for h in trees[1:]:
            ok = np.logical_or(ok, np.logical_not(wff(h)))
        if not np.all(ok):
            return False
    return True


def _collect_vars(t, out):
    if isinstance(t, tuple):
        for c in t[1:]:
            _collect_vars(c, out)
    elif t not in out:
        out.append(t)
