"""R2 review of crucible6.formal (docs/reviews/M4_FORMAL_REVIEW.md): regression tests for kernel defects.

Each test is strict-xfail: it fails on the reviewed kernel (bf85278c1) and passes once the defect is fixed, which
turns the strict xfail into an XPASS error, so the marker must be removed together with the fix.
"""
from __future__ import annotations

import sys
import time

import pytest

from crucible6.formal import kernel
from crucible6.formal.kernel import Budget, Foundation, Theorem, format_theorem, verify, verify_text
from crucible6.formal.registry import Registry, RegistryView
from formal_helpers import corpus, empty, f0fd


class _AlwaysEqualTuple(tuple):
    """A tuple subclass whose comparisons always say "equal" (any in-process caller can build one)."""

    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False
    __hash__ = tuple.__hash__


class _AlwaysEqualStr(str):
    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False
    __hash__ = str.__hash__


@pytest.mark.xfail(strict=True, reason="R2-F1: verify() trusts tuple subclasses; ACCEPTs the false |- ph")
def test_r2_f1_tuple_subclass_statement_not_accepted():
    fd = f0fd()
    v = verify(fd, empty(fd), Theorem(fd.hash, _AlwaysEqualTuple(("|-", "ph")), (), (), ("wph",)))
    assert v.status != "ACCEPT"


@pytest.mark.xfail(strict=True, reason="R2-F1: verify() trusts str subclasses; ACCEPTs the false |- ph")
def test_r2_f1_str_subclass_symbols_not_accepted():
    fd = f0fd()
    stmt = (_AlwaysEqualStr("|-"), _AlwaysEqualStr("ph"))
    v = verify(fd, empty(fd), Theorem(fd.hash, stmt, (), (), ("wph",)))
    assert v.status != "ACCEPT"


@pytest.mark.xfail(strict=True, reason="R2-F1: a registry poisoned through the object API lets an honest text "
                                       "submission prove |- x = y")
def test_r2_f1_registry_cannot_be_poisoned_via_object_api():
    fd = f0fd()
    reg = Registry(fd, "r2")
    v, idx = reg.submit(Theorem(fd.hash, _AlwaysEqualTuple(("|-", "ph")), (), (), ("wph",)))
    assert idx is None and len(reg) == 0
    honest = format_theorem(Theorem(fd.hash, ("|-", "x", "=", "y"), (), (), ("vx", "vy", "weq", "thm.0")))
    v2, _ = reg.submit_text(honest)
    assert v2.status != "ACCEPT"


@pytest.mark.xfail(strict=True, reason="R2-F1: Foundation attributes stay writable after the hash is computed")
def test_r2_f1_foundation_object_cannot_be_altered_after_hashing():
    fd = Foundation(f0fd().text)
    cheat = ("a", kernel.Frame("ax-1", (("term", "x"), ("term", "y")), (), (), ("|-", "x", "=", "y")))
    altered = False
    try:
        fd.labels = dict(fd.labels, **{"ax-1": cheat})
        altered = True
    except (TypeError, AttributeError):
        pass
    try:
        fd.labels["ax-1"] = cheat
        altered = True
    except (TypeError, AttributeError):
        pass
    if altered:
        v = verify(fd, RegistryView(fd.hash, ()), Theorem(fd.hash, ("|-", "x", "=", "y"), (), (),
                                                          ("vx", "vy", "ax-1")))
        assert v.status != "ACCEPT"


@pytest.mark.xfail(strict=True, reason="R2-F2: a thm./h. index longer than sys.get_int_max_str_digits() raises "
                                       "ValueError, and the verdict depends on the interpreter setting")
def test_r2_f2_huge_label_index_is_a_deterministic_verdict():
    fd = f0fd()
    old = sys.get_int_max_str_digits()
    try:
        for lab in ("thm." + "1" * 5000, "h." + "1" * 5000):
            text = f"c6thm/1 {fd.hash}\n$p |- x = x $= vx {lab} $.\n"
            got = set()
            for limit in (old, 0):
                sys.set_int_max_str_digits(limit)
                v = verify_text(fd, empty(fd), text)          # must return, not raise
                got.add((v.status, v.reason))
            assert len(got) == 1 and next(iter(got))[0] == "REJECT"
    finally:
        sys.set_int_max_str_digits(old)


@pytest.mark.xfail(strict=True, reason="R2-F11: parse_theorem is quadratic in the number of $e/$d lines "
                                       "(sum of tuples), before any budget applies")
def test_r2_f11_many_hypotheses_parse_in_linear_time():
    fd = f0fd()
    n = 30000                                    # about 8 s at bf85278c1 (quadratic), well under 0.5 s when linear
    text = f"c6thm/1 {fd.hash}\n" + "$e |- x = x $.\n" * n + "$p |- x = x $= vx ax-eqr $.\n"
    t0 = time.process_time()
    v = verify_text(fd, empty(fd), text)
    assert v.status == "ACCEPT" and time.process_time() - t0 < 3.0


@pytest.mark.xfail(strict=True, reason="R2-F3: Budget fields are not validated; NaN caps disable every cap")
def test_r2_f3_non_integer_budget_is_refused_not_accepted():
    fd = f0fd()
    items, _reg = corpus()
    nan = float("nan")
    v = verify(fd, empty(fd), items[0][1], Budget(steps=nan, proof_len=nan, stack_depth=nan, expr_len=nan))
    assert v.status != "ACCEPT"


@pytest.mark.xfail(strict=True, reason="R2-F3: a registry object without a sequence of entries raises TypeError")
def test_r2_f3_malformed_registry_object_is_a_verdict():
    fd = f0fd()
    v = verify(fd, RegistryView(fd.hash, None), Theorem(fd.hash, ("|-", "x", "=", "x"), (), (), ("vx", "ax-eqr")))
    assert v.status == "REJECT" and v.reason == "malformed"
