"""Learner-side goal handling for crucible6.formal.FormalEnv (review M4_E8v2_PREREG N11).

FormalEnv's kernel accepts only exact builtin types at its trust boundary (C6-FORM-1): a goal whose symbols are numpy
strings (np.str_, a str subclass) is REJECTed as malformed/structure. Goal samplers on the learner side often hold
symbols in numpy arrays; every goal they hand to FormalEnv.reset must go through `plain_goal`, which returns
(tuple[str, ...], tuple[tuple[str, ...], ...]) of exact builtin str / tuple objects (or None for self-generated
conjectures). Pure Python: no import of crucible6.formal (learner bundle closure unchanged).

    env.reset(goal=plain_goal(sampler()))
    sampler = PlainGoals(sampler)           # wraps any goal sampler (callable or iterator)
"""
from __future__ import annotations


def plain_symbol(x) -> str:
    if isinstance(x, bytes):
        x = x.decode("ascii")
    if not isinstance(x, str):
        raise TypeError(f"goal symbol {x!r} is not a string")
    s = str.__new__(str, x)                          # exact builtin str (np.str_ and other subclasses converted)
    assert type(s) is str
    return s


def plain_expr(xs) -> tuple:
    return tuple(plain_symbol(x) for x in xs)


def plain_goal(goal):
    """(stmt, ehyps) -> (tuple[str], tuple[tuple[str]]) of exact builtin types; None stays None."""
    if goal is None:
        return None
    stmt, ehyps = goal
    return plain_expr(stmt), tuple(plain_expr(h) for h in ehyps)


class PlainGoals:
    """Wrap a goal sampler (a callable returning a goal, or an iterator of goals) so it yields plain_goal(...)."""

    def __init__(self, sampler):
        self.sampler = sampler

    def __call__(self, *a, **k):
        return plain_goal(self.sampler(*a, **k))

    def __iter__(self):
        for g in self.sampler:
            yield plain_goal(g)
