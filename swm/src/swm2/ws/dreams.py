"""Dreams: programs sampled from the current grammar (base primitives + learned abstractions, learned weights),
executed on the inputs of real experience tasks, kept only if the resulting input->output pairs are non-degenerate
(not identity on every input, not constant across inputs, every input defined). Each dream is a synthetic task
labelled by the productions its program uses — supervision for the recognition model that costs no search."""
from __future__ import annotations

import numpy as np

from .grid import EvalError, gkey
from .program import Grammar, run


def sample_expr(grammar: Grammar, prods: dict, rng: np.random.Generator, t: str = "G", depth: int = 0,
                max_depth: int = 4, temp: float = 1.0):
    """Top-down sample of a type-t expression (probabilities ~ P^temp). At depth >= max_depth only leaves (nullary
    productions or x) are allowed where the type has any."""
    lst = prods.get(t, [])
    if not lst:
        raise EvalError("no production")
    if depth >= max_depth:
        leaves = [p for p in lst if not p[1]]
        if leaves:
            lst = leaves
        elif depth > max_depth + 3:
            raise EvalError("too deep")
    lp = np.array([p[2] for p in lst]) * temp
    pr = np.exp(lp - lp.max())
    pr /= pr.sum()
    name, args, _ = lst[int(rng.choice(len(lst), p=pr))]
    return (name,) + tuple(sample_expr(grammar, prods, rng, a, depth + 1, max_depth, temp) for a in args)


def make_dreams(grammar: Grammar, input_sets: list, n: int, seed: int = 0, max_tries: int | None = None,
                n_demo: int = 3, temp: float = 0.7, max_depth: int = 4) -> list:
    """input_sets: list of lists of input grids (each from one real task). Returns [(expr, demo_in, demo_out)]."""
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    tries = 0
    max_tries = max_tries or n * 60
    reg = grammar.reg
    prods_cache: dict = {}
    while len(out) < n and tries < max_tries:
        tries += 1
        ins = input_sets[int(rng.integers(len(input_sets)))]
        if len(ins) < 2:
            continue
        cols = set()
        for g in ins:
            cols |= set(np.unique(g).tolist())
        extra = int(rng.integers(10))
        cols.add(extra)
        key = tuple(sorted(cols))
        prods = prods_cache.get(key)
        if prods is None:
            prods = grammar.productions(cols)
            prods_cache[key] = prods
        try:
            e = sample_expr(grammar, prods, rng, "G", 0, max_depth, temp)
        except (EvalError, RecursionError):
            continue
        if e == ("x",):
            continue
        k = min(len(ins), n_demo)
        xs = ins[:k]
        try:
            ys = [run(e, x, reg) for x in xs]
        except (EvalError, RecursionError):
            continue
        if not all(isinstance(y, np.ndarray) for y in ys):
            continue
        if all(x.shape == y.shape and bool((x == y).all()) for x, y in zip(xs, ys)):
            continue                                      # identity
        if len({gkey(y) for y in ys}) == 1:
            continue                                      # constant output
        if any(y.size == 1 for y in ys):
            continue
        sig = b"".join(gkey(y) for y in ys)
        if sig in seen:
            continue
        seen.add(sig)
        out.append((e, xs, ys))
    return out
