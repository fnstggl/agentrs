"""T2-TAPE v1 — DNI Tier-2 benchmark: discovering and composing unknown nonlinear mechanisms without a layout.

World
-----
A tape x in {0..V-1}^L (cyclic). A library of K hidden *primitives*; primitive k is a radius-1 local rewrite rule
    y_i = T_k[x_{i-1}, x_i, x_{i+1}]            (all positions in parallel, cyclic boundary)
drawn at random from the PERMUTIVE rules: for a right-permutive rule, c -> T_k[a, b, c] is a random permutation of
the alphabet for every (a, b); for a left-permutive rule, a -> T_k[a, b, c] is a random permutation for every
(b, c); the rules are also balanced (output uniform given any single input token). Permutive rules are surjective and preserve the uniform i.i.d. measure on tapes, so every intermediate tape
inside any composition is locally i.i.d. uniform (every window of width <= L-2 is exactly uniform). Consequences:
  * a primitive learned in one context is valid in every other context (no coverage confound);
  * a primitive has no low-order structure: given any single input token the output is uniform (a "parity-like"
    3-way interaction), so linear / additive / pairwise models and random features get nothing for free;
  * a depth-d composition is a radius-d rule (a function of 2d+1 tokens, V^(2d+1) input patterns), with no
    lower-order structure either, so memorisers (kNN, random-feature ridge) need ~V^(2d+1) patterns while a
    learner that owns the primitives needs to identify only which d of K primitives, in which order.

Tasks are compositions (programs) prog = (p_1, ..., p_d), applied in that order: y = P_{p_d}(...P_{p_1}(x)).
The learner sees, per task, only an OPAQUE context code `ctx` (random integer; equal programs share the code when a
task recurs) and (x, y) pairs. It is never told the program, the depth, the number of primitives, which primitives
exist, or that tasks are compositions. ``oracle_program`` (ctx -> program) exists ONLY for the explicitly labelled
oracle-layout condition.

Stream (default ``order="curriculum"``), designed to test the six abilities of DIRECTIVE Part 7 §9:
  phase 1  depth-1 tasks for the *shown* base primitives                         (discover elementary mechanisms)
  phase 2  depth-2 tasks over all base primitives, including the *latent* ones   (discover mechanisms that never
           that never appear alone                                               appear alone; reuse)
  phase 3  depth-3 tasks; a recurring *macro* (one trained pair) appears in      (higher-level mechanisms)
           ``macro_uses`` of them
  phase 4  tasks containing *late* primitives never seen before                  (recognise that a new mechanism
                                                                                  is needed; keep old ones)
  phase 5  recurrences of earlier tasks (same ctx, fresh samples)                (retention / reuse)
Held-out capabilities (never trained; ``learned_at = -1``), each with a k-shot adaptation set (``adapt``) and a test set:
  h2       novel depth-2 programs over base primitives (half are reversals of trained pairs)
  h3       novel depth-3 programs over base primitives (not containing the macro)
  hmacro   novel depth-3 programs containing the macro in a new context
  hlate    novel programs containing a late primitive in a new context
  hprim    each latent and late primitive ALONE (a primitive that was only ever seen inside compositions)
  h4macro  depth-4 programs containing the macro (deeper than any trained task: higher-level reuse)
Held-out evaluation protocol: copy the learner, feed the k-shot set under the capability's fresh ctx, score on the
test set (the learner never receives a program). A fresh learner on the same k shots is the plasticity reference.

Geometry (``scramble``): by default the cyclic tape order is the declared data format (like an image grid) and is
public; ``scramble=True`` shows every tape through one fixed secret position permutation, so which positions a
mechanism reads must also be discovered (the strictest no-layout condition).

Rendering (``render``): "onehot" — x is the int token tape (n, L); "mnist" — every token is shown as an MNIST digit
image of that class (V <= 10): x is uint8 (n, L, 784); stream / adaptation images come from the MNIST *train* split,
val / test images from the fixed public *validation* hold-out (dni/lab/data.py; the official test set is never
loaded). In "mnist" mode ``block["tok"]`` (the token tape) is evaluator-only.

Score: per-token accuracy and its chance-normalised version  nacc = (acc - 1/V) / (1 - 1/V)  (0 = chance, 1 = exact).

Determinism: every random component draws from a named independent stream derived from (family, seed, name);
``make(cfg, seed)`` is a pure function. Dev seeds: DEV_SEEDS (public). Sealed seeds: the evalx range (>= 2**32),
drawn by an evaluator only; this module never derives them.
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

FAMILY, VERSION = "T2-TAPE", "1"
DEV_SEEDS = list(range(10))          # public dev / tuning seeds; calibration in TIER2.md uses 0-4
DEV_SEED_LIMIT = 2 ** 31

DEFAULTS = dict(
    V=6, L=12,                       # alphabet, tape length (L >= 2 * max_depth + 3 keeps windows exactly uniform)
    n_base=6, n_latent=2, n_late=2,  # base primitives (of which n_latent never appear alone), late novel primitives
    n_d2=10, n_d3=8, macro_uses=4,   # trained depth-2 / depth-3 programs; how many depth-3 programs use the macro
    n_late_tasks=3, n_recur=4,       # trained tasks per late primitive; recurrences at the end
    n_h2=6, n_h3=6, n_hmacro=3, n_hlate=4, n_h4macro=3,
    n_train=96, n_val=100, n_test=200, k_shot=8,
    rule_kinds="LR",                 # "R" right-permutive only, "L" left only, "LR" mixed (random per primitive)
    order="curriculum",              # "curriculum" | "shuffled" (phases 1-4 interleaved; recurrences still last)
    render="onehot",                 # "onehot" | "mnist"
    mnist_pool=0,                    # mnist: images per class in a FIXED seed-independent subset (train; val gets 1/3);
                                     # 0 = the full train / validation splits
    noise=0.0,                       # target-token corruption probability in training / adaptation data
    scramble=False,                  # True: tape positions shown through a fixed secret permutation (geometry hidden)
)

PRESETS = {
    "calib": {},
    "shuffled": dict(order="shuffled"),
    # big: V^3 = 512-entry primitives need ~3x the tapes of calib for one task to pin a primitive (n_train 256)
    "big": dict(V=8, L=16, n_base=8, n_latent=3, n_late=3, n_d2=16, n_d3=12, macro_uses=5, n_h2=8, n_h3=8,
                n_train=256),
    "big96": dict(V=8, L=16, n_base=8, n_latent=3, n_late=3, n_d2=16, n_d3=12, macro_uses=5, n_h2=8, n_h3=8),
    # mnist: tokens shown as digit images; a fixed pool of 300 train / 100 validation images per class (seed-independent)
    # keeps frozen-encoder baselines affordable on one CPU (every pool image embedded once)
    "mnist": dict(render="mnist", n_test=100, n_val=50, mnist_pool=300),
    "lowdata": dict(n_train=32, k_shot=4),
    "scrambled": dict(scramble=True),
    "noisy": dict(noise=0.05),
}


# ----------------------------------------------------------------------------------------------------------------------
# randomness
# ----------------------------------------------------------------------------------------------------------------------
def _rng(seed: int, name: str) -> np.random.Generator:
    tag = int.from_bytes(hashlib.sha256(f"{FAMILY}|{VERSION}|{name}".encode()).digest()[:4], "little")
    s = int(seed)
    return np.random.default_rng(np.random.SeedSequence([tag, s & 0xFFFFFFFF, (s >> 32) & 0xFFFFFFFF]))


def seed_role(seed: int) -> str:
    return "dev" if 0 <= int(seed) < DEV_SEED_LIMIT else "sealed"


# ----------------------------------------------------------------------------------------------------------------------
# primitives
# ----------------------------------------------------------------------------------------------------------------------
def _latin_square(rng: np.random.Generator, V: int) -> np.ndarray:
    sq = (np.arange(V)[:, None] + np.arange(V)[None, :]) % V
    return rng.permutation(V)[sq[rng.permutation(V)][:, rng.permutation(V)]]


def random_permutive_rule(rng: np.random.Generator, V: int, kind: str) -> np.ndarray:
    """T[a, b, c] (uint8, shape V x V x V). kind 'R': c -> T[a,b,c] is a permutation for every (a,b);
    kind 'L': a -> T[a,b,c] is a permutation for every (b,c). Balanced: the V^2 permutation rows are V stacked
    random Latin squares, so the output is uniform given ANY single input token (no first-order structure).
    Redrawn until it depends on all three neighbours (rejects pure shifts and other degenerate rules)."""
    while True:
        rows = np.concatenate([_latin_square(rng, V) for _ in range(V)], 0)[rng.permutation(V * V)]
        T = np.empty((V, V, V), np.uint8)
        for r, (u, v) in enumerate(itertools.product(range(V), range(V))):
            if kind == "R":
                T[u, v, :] = rows[r]
            else:
                T[:, u, v] = rows[r]
        dep = [np.any(T != T[[0], :, :]), np.any(T != T[:, [0], :]), np.any(T != T[:, :, [0]])]
        if all(dep):
            return T


def apply_rule(T: np.ndarray, X: np.ndarray) -> np.ndarray:
    """X int (..., L) -> (..., L); cyclic radius-1 rule."""
    return T[np.roll(X, 1, axis=-1), X, np.roll(X, -1, axis=-1)]


def apply_program(tables, prog, X: np.ndarray) -> np.ndarray:
    Y = X
    for p in prog:
        Y = apply_rule(tables[p], Y)
    return Y


def pname(prog) -> str:
    return "P" + ".".join(str(p) for p in prog)


# ----------------------------------------------------------------------------------------------------------------------
# episode containers
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Capability:
    name: str                 # e.g. "d2_3" / "h3_1"; evaluator-side name (never sent to a learner)
    ctx: int                  # opaque context code (public)
    group: str                # d1|d2|d3|late|h2|h3|hmacro|hlate|hprim|h4macro (evaluator-only)
    learned_at: int           # stream index of the FIRST task that trained it; -1 = held out
    val: dict                 # {"x", "y", "tok"}
    test: dict
    adapt: Optional[dict]     # held-out only: k-shot {"x", "y", "tok"}
    program: tuple            # evaluator-only (oracle)


@dataclass
class Episode:
    family: str
    version: str
    cfg: dict
    seed: int
    seed_role: str
    stream: list              # [{"ctx", "x", "y", "tok"}]  (x, y public; tok evaluator-only unless render=onehot)
    caps: list                # [Capability]
    eval_after: list          # stream indices after which trained capabilities are evaluated
    public_info: dict
    private: dict
    oracle_program: dict = field(default_factory=dict)   # ctx -> program: ONLY for the labelled oracle condition

    def trained(self):
        return [c for c in self.caps if c.learned_at >= 0]

    def heldout(self):
        return [c for c in self.caps if c.learned_at < 0]


# ----------------------------------------------------------------------------------------------------------------------
# structure (which programs are trained / held out)
# ----------------------------------------------------------------------------------------------------------------------
def _contains(prog, sub) -> bool:
    n = len(sub)
    return any(tuple(prog[i:i + n]) == tuple(sub) for i in range(len(prog) - n + 1))


def _no_adjacent_repeat(prog) -> bool:
    return all(prog[i] != prog[i + 1] for i in range(len(prog) - 1))


def _structure(cfg: dict, rs: np.random.Generator) -> dict:
    nb, nl, nlate = cfg["n_base"], cfg["n_latent"], cfg["n_late"]
    base = list(range(nb))
    shown, latent = base[:nb - nl], base[nb - nl:]
    late = list(range(nb, nb + nlate))
    d1 = [(p,) for p in shown]
    pairs = [(a, b) for a in base for b in base if a != b]
    # trained depth-2: every base primitive >= 2 uses; every latent in both positions; every latent paired with a
    # shown primitive at least once (otherwise it is not identifiable from the stream)
    for _ in range(100000):
        idx = rs.choice(len(pairs), cfg["n_d2"], replace=False)
        d2 = [pairs[i] for i in idx]
        cnt = {p: sum(p in q for q in d2) for p in base}
        ok = all(cnt[p] >= 2 for p in base)
        for l in latent:
            ok &= any(q[0] == l for q in d2) and any(q[1] == l for q in d2)
            ok &= any(l in q and (set(q) - {l}) <= set(shown) for q in d2)
        if ok:
            break
    else:
        raise RuntimeError("could not draw depth-2 training programs; relax n_d2 / n_latent")
    rest2 = [q for q in pairs if q not in d2]
    rev = [q for q in rest2 if (q[1], q[0]) in d2]
    oth = [q for q in rest2 if (q[1], q[0]) not in d2]
    nrev = min(len(rev), cfg["n_h2"] // 2)
    h2 = [rev[i] for i in rs.choice(len(rev), nrev, replace=False)] if nrev else []
    h2 += [oth[i] for i in rs.choice(len(oth), cfg["n_h2"] - nrev, replace=False)]
    macro = d2[int(rs.integers(len(d2)))]
    triples = [t for t in itertools.product(base, repeat=3) if _no_adjacent_repeat(t)]
    with_m = [t for t in triples if _contains(t, macro)]
    without_m = [t for t in triples if not _contains(t, macro)]
    d3 = [with_m[i] for i in rs.choice(len(with_m), cfg["macro_uses"], replace=False)]
    d3 += [without_m[i] for i in rs.choice(len(without_m), cfg["n_d3"] - cfg["macro_uses"], replace=False)]
    hm_pool = [t for t in with_m if t not in d3]
    hmacro = [hm_pool[i] for i in rs.choice(len(hm_pool), cfg["n_hmacro"], replace=False)]
    h3_pool = [t for t in without_m if t not in d3]
    h3 = [h3_pool[i] for i in rs.choice(len(h3_pool), cfg["n_h3"], replace=False)]
    # late primitives: trained in a few contexts with known base primitives, held out in new ones
    late_tr, hlate = [], []
    for q in late:
        forms = []
        for j in range(cfg["n_late_tasks"]):
            a, b = (int(v) for v in rs.choice(shown + latent, 2, replace=False))
            forms.append([(a, q), (q, b), (a, q, b)][j % 3])
        late_tr += forms
    for j in range(cfg["n_hlate"]):
        while True:
            q = late[j % len(late)]
            a, b = (int(v) for v in rs.choice(base, 2, replace=False))
            cand = [(b, q), (q, a), (q, a, b), (a, b, q)][int(rs.integers(4))]
            if cand not in late_tr and cand not in hlate:
                hlate.append(cand)
                break
    hprim = [(p,) for p in latent + late]
    # depth-4 programs over base primitives that contain the macro (higher-level reuse beyond the trained depth)
    h4m = []
    while len(h4m) < cfg["n_h4macro"]:
        a, b = (int(v) for v in rs.choice(base, 2))
        pos = int(rs.integers(3))
        cand = tuple([(macro + (a, b)), ((a,) + macro + (b,)), ((a, b) + macro)][pos])
        if _no_adjacent_repeat(cand) and cand not in h4m:
            h4m.append(cand)
    return dict(base=base, shown=shown, latent=latent, late=late, d1=d1, d2=d2, d3=d3, macro=macro,
                late_tr=late_tr, h2=h2, h3=h3, hmacro=hmacro, hlate=hlate, hprim=hprim, h4macro=h4m)


# ----------------------------------------------------------------------------------------------------------------------
# generator
# ----------------------------------------------------------------------------------------------------------------------
_MNIST = {}


def _mnist_pools():
    if not _MNIST:
        from dni.lab.data import load            # train / validation only; allow_test is never passed
        d = load("mnist")
        _MNIST["train"] = (d["x_train"], d["y_train"])
        _MNIST["val"] = (d["x_val"], d["y_val"])
    return _MNIST


def make(config: Optional[dict] = None, seed: int = 0) -> Episode:
    cfg = dict(DEFAULTS)
    for k, v in (config or {}).items():
        if k not in DEFAULTS:
            raise KeyError(f"unknown T2-TAPE knob {k!r}")
        cfg[k] = v
    V, L = cfg["V"], cfg["L"]
    if L < 2 * 3 + 3:
        raise ValueError("L must be >= 9 (depth-3 windows exactly uniform)")
    if cfg["render"] == "mnist" and V > 10:
        raise ValueError("mnist render needs V <= 10")
    rs = _rng(seed, "structure")
    K = cfg["n_base"] + cfg["n_late"]
    kinds = [str(rs.choice(list(cfg["rule_kinds"]))) for _ in range(K)]
    tables = [random_permutive_rule(rs, V, kinds[k]) for k in range(K)]
    S = _structure(cfg, rs)

    # opaque context codes for every distinct program (trained and held out)
    progs = S["d1"] + S["d2"] + S["d3"] + S["late_tr"] + S["h2"] + S["h3"] + S["hmacro"] + S["hlate"] + S["hprim"] + S["h4macro"]
    uniq = list(dict.fromkeys(progs))
    codes = _rng(seed, "ctx").choice(10 ** 6, len(uniq), replace=False)
    ctx_of = {p: int(c) for p, c in zip(uniq, codes)}

    pools = _mnist_pools() if cfg["render"] == "mnist" else None
    if pools is not None:
        by_class = {s: [np.flatnonzero(pools[s][1] == v) for v in range(V)] for s in ("train", "val")}
        if cfg["mnist_pool"]:
            rp = np.random.default_rng(20261211)          # fixed: the same pool for every seed
            by_class = {s: [np.sort(rp.permutation(ix)[:cfg["mnist_pool"] // (1 if s == "train" else 3)])
                            for ix in by_class[s]] for s in ("train", "val")}

    perm = _rng(seed, "scramble").permutation(L) if cfg["scramble"] else np.arange(L)

    def block(rng, prog, n, pool="train", noisy=False):
        tok = rng.integers(0, V, (n, L)).astype(np.int64)
        y = apply_program(tables, prog, tok).astype(np.int64)
        if noisy and cfg["noise"] > 0:
            m = rng.random(y.shape) < cfg["noise"]
            y = np.where(m, rng.integers(0, V, y.shape), y)
        tok, y = tok[:, perm], y[:, perm]       # identity unless scramble (then the tape geometry is hidden)
        if pools is None:
            x = tok
        else:
            imgs, _ = pools[pool]
            x = np.empty((n, L, 784), np.uint8)
            for v in range(V):
                ii = np.nonzero(tok == v)
                x[ii] = imgs[by_class[pool][v][rng.integers(0, len(by_class[pool][v]), len(ii[0]))]]
        return {"x": x, "y": y, "tok": tok}

    # stream order
    rtr = _rng(seed, "train")
    groups = [("d1", S["d1"]), ("d2", S["d2"]), ("d3", S["d3"]), ("late", S["late_tr"])]
    if cfg["order"] == "curriculum":
        seq = []
        for g, lst in groups:
            seq += [(g, lst[i]) for i in rtr.permutation(len(lst))]
    elif cfg["order"] == "shuffled":
        allt = [(g, p) for g, lst in groups for p in lst]
        # late primitives keep their place after the base primitives exist (otherwise "late" is meaningless)
        early = [t for t in allt if t[0] != "late"]
        seq = [early[i] for i in rtr.permutation(len(early))] + [t for t in allt if t[0] == "late"]
    else:
        raise ValueError(cfg["order"])
    first_part = [t for t in seq if t[0] in ("d1", "d2")]
    rec = [first_part[i] for i in rtr.choice(len(first_part), min(cfg["n_recur"], len(first_part)), replace=False)]
    seq += [("recur", p) for _, p in rec]

    stream, first = [], {}
    for i, (g, prog) in enumerate(seq):
        b = block(rtr, prog, cfg["n_train"], "train", noisy=True)
        stream.append({"ctx": ctx_of[prog], **b})
        first.setdefault(prog, (i, g))

    rv, rt, ra = _rng(seed, "val"), _rng(seed, "test"), _rng(seed, "adapt")
    caps = []
    gcount = {}
    for prog, (i, g) in first.items():
        gcount[g] = gcount.get(g, 0) + 1
        caps.append(Capability(f"{g}_{gcount[g] - 1}", ctx_of[prog], g, i,
                               block(rv, prog, cfg["n_val"], "val"), block(rt, prog, cfg["n_test"], "val"),
                               None, tuple(prog)))
    for g in ("h2", "h3", "hmacro", "hlate", "hprim", "h4macro"):
        for j, prog in enumerate(S[g]):
            caps.append(Capability(f"{g}_{j}", ctx_of[prog], g, -1,
                                   block(rv, prog, cfg["n_val"], "val"), block(rt, prog, cfg["n_test"], "val"),
                                   block(ra, prog, cfg["k_shot"], "train", noisy=True), tuple(prog)))
    # sanity: held-out programs never appear in the stream
    trained_progs = {p for _, p in seq}
    assert not any(c.program in trained_progs for c in caps if c.learned_at < 0)

    public = {"V": V, "L": L, "render": cfg["render"],
              "x": "int tokens (n, L)" if cfg["render"] == "onehot" else "uint8 images (n, L, 784)",
              "y": "int tokens (n, L)", "ctx": "opaque integer context code per task (no structure)",
              "tape": "cyclic 1-D tape (declared data format, not the mechanism layout)"}
    if cfg["scramble"]:
        public["tape"] = "positions shown through a fixed unknown permutation (geometry hidden)"
    private = {"tables": tables, "kinds": kinds, "structure": S, "sequence": [(g, p) for g, p in seq],
               "scramble_perm": perm,
               "ctx_of": {pname(p): c for p, c in ctx_of.items()}}
    return Episode(FAMILY, VERSION, cfg, int(seed), seed_role(seed), stream, caps, list(range(len(stream))),
                   public, private, {c: p for p, c in ctx_of.items()})


# ----------------------------------------------------------------------------------------------------------------------
# scoring helpers
# ----------------------------------------------------------------------------------------------------------------------
def nacc(pred: np.ndarray, y: np.ndarray, V: int) -> float:
    acc = float((np.asarray(pred) == np.asarray(y)).mean())
    return (acc - 1.0 / V) / (1.0 - 1.0 / V)


def describe(ep: Episode) -> str:
    S = ep.private["structure"]
    lines = [f"{ep.family} v{ep.version} seed {ep.seed} ({ep.seed_role}); V={ep.cfg['V']} L={ep.cfg['L']} "
             f"K={len(ep.private['tables'])} kinds={''.join(ep.private['kinds'])}",
             f"  shown {S['shown']} latent {S['latent']} late {S['late']} macro {S['macro']}",
             f"  stream ({len(ep.stream)} tasks): " + " ".join(f"{g}:{pname(p)}" for g, p in ep.private['sequence'])]
    for g in ("h2", "h3", "hmacro", "hlate", "hprim", "h4macro"):
        lines.append(f"  {g}: " + " ".join(pname(p) for p in S[g]))
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    sd = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    e = make({}, sd)
    print(describe(e))
