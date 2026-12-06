"""Shared fixtures for the crucible6.formal tests (workstream H)."""
from __future__ import annotations

import functools

from crucible6.formal import f0, kernel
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


f0_models = f0.f0_models                # moved to crucible6.formal.f0 (the E8 runner uses them); same models
f0_valid = f0.f0_holds


def fresh_registry(fd, scope=""):
    return Registry(fd, scope)
