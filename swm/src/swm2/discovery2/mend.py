"""Jobs of the frozen E18 that crashed in single-precision rounding, repeated with ``fields.rounding``. It adds a ten-millionth of the mean diagonal to a matrix that cannot be factorised and to no other, so where nothing fails the result is the
same to the last bit. Written at 05:10 on 2026-12-28 after ``E18.c.tune.sorter`` had crashed and before any exam of E18 had run."""
from __future__ import annotations

from . import encounters
from .fields import rounding


def tune(**kw):
    with rounding():
        return encounters.tune(**kw)


def exam(**kw):
    with rounding():
        return encounters.exam(**kw)


JOBS = {"E18.c.tune.sorter": "mend.tune"}


def through(add):
    """The same registration, except for the jobs named above."""
    return lambda name, fn, modules, *a, **k: add(name, JOBS.get(name, fn), (*modules, "fields", "mend") if name in JOBS else modules, *a, **k)
