"""Shared fixtures for the crucible6.formal tests (workstream H)."""
from __future__ import annotations

import functools
import itertools

from crucible6.formal import f0, kernel
from crucible6.formal.logic import Grammar
from crucible6.formal.registry import Registry, RegistryView

# A tiny foundation with a $d-restricted axiom (dv tests): |- ( P x y ) holds for distinct x, y.
DV_TEXT = b"""$c ( ) |- wff term P Q $.
$v x y z $.
vx $f term x $.
vy $f term y $.
vz $f term z $.
wp $a wff ( P x y ) $.
tq $a term ( Q x ) $.
${
$d x y $.
ax-d $a |- ( P x y ) $.
$}
"""


@functools.lru_cache(maxsize=None)
def f0fd():
    return f0.load_f0()


@functools.lru_cache(maxsize=None)
def corpus():
    return f0.corpus()


def empty(fd):
    return RegistryView(fd.hash, ())


def thm(fd, stmt, proof, ehyps=(), dv=()):
    return kernel.Theorem(fd.hash, tuple(stmt.split()), tuple(tuple(h.split()) for h in ehyps), tuple(dv),
                          tuple(proof.split()))


def f0_models(n=6):
    """Finite models for F0: two-valued wffs; term domain {0,1,2} with tables for f, g and a value for 0."""
    out = []
    for k in range(n):
        f = {a: (a * (k + 1) + k) % 3 for a in range(3)}
        g = {(a, b): (a * 2 + b * (k + 2) + k * k) % 3 for a in range(3) for b in range(3)}
        out.append((k % 3, f, g))
    return out


def f0_valid(stmt, models=None) -> bool:
    """Semantic check of an F0 |- statement in all two-valued assignments and the given term models."""
    g = Grammar(f0fd())
    body = g.parse_stmt(tuple(stmt))
    if body is None:
        return False
    wv, tv = [], []

    def collect(t):
        if isinstance(t, tuple):
            for c in t[1:]:
                collect(c)
        elif f0fd().sort[t] == "wff":
            wv.append(t) if t not in wv else None
        else:
            tv.append(t) if t not in tv else None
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


def fresh_registry(fd, scope=""):
    return Registry(fd, scope)
