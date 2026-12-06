"""E8 T2 mutation classes (kernel) and differential agreement with mmverify.py / metamath-knife (T4 probe, T6
sample). The full >= 10,000-case differential run is scripts/formal_difftest.py; here a small sample runs when
the pinned tools are present (docs/env/formal-tools.json) and is skipped otherwise."""
from __future__ import annotations

import pytest

from crucible6.formal import gen, kernel, mmdiff
from crucible6.formal.mutate import ALLOWED, OPS, mutants
from crucible6.formal.registry import RegistryView
from formal_helpers import corpus, f0fd

TOOLS = mmdiff.tools_available()
need_tools = pytest.mark.skipif(not all(TOOLS.values()), reason=f"external verifiers missing: {TOOLS}")


def _f0_cases():
    fd = f0fd()
    items, reg = corpus()
    out = []
    for i, (_n, t, _v) in enumerate(items):
        e = reg.prefix(i).entries
        out.append(("valid", "", e, t))
        out += [("mutant", op, e, m) for op, _k, m in mutants(fd, e, t, 11, i)]
    return fd, out


def _check_mutant_reasons(fd, cases):
    seen = set()
    for kind, op, e, t in cases:
        v = kernel.verify(fd, RegistryView(fd.hash, tuple(e)), t)
        if kind.startswith("valid"):
            assert v.accepted
        elif kind == "mutant" and ALLOWED[op] is not None:
            assert v.status == "REJECT" and v.reason in ALLOWED[op], (op, v)
            seen.add(op)
    return seen


def test_t2_mutation_reasons_f0():
    fd, cases = _f0_cases()
    seen = _check_mutant_reasons(fd, cases)
    assert seen >= {"delete", "duplicate", "wrong_f", "wrong_f_typecode", "change_stmt", "stmt_typecode"}


def test_t2_mutation_reasons_fg_with_dv():
    seen = set()
    for seed in (9_900_000, 9_900_002, 9_900_006):           # development seeds with $d theorems
        fd = gen.foundation(seed).foundation
        cases = mmdiff.cases_for(fd, seed, n_ref=5, n_cite=2, n_random=0)
        seen |= _check_mutant_reasons(fd, cases)
    assert "dv_drop" in seen and set(OPS) - {"swap"} <= seen | {"wrong_f_typecode"}


@need_tools
def test_t4_probe_tools_accept_smuggled_axiom_kernel_rejects():
    """Survey 3 probe, reproduced: an unmodified verifier ACCEPTs an axiom smuggled into a database the
    submitter writes; the kernel's declaration-free format REJECTs the same submission."""
    fd = f0fd()
    mm = fd.text.decode() + "cheat $a |- x = y $.\nthm.0 $p |- x = y $= vx vy cheat $.\n"
    res = mmdiff.run_tools(mm)
    assert res["mmverify"][0] and res["knife"][0]
    text = f"c6thm/1 {fd.hash}\ncheat $a |- x = y $.\n$p |- x = y $= vx vy cheat $.\n"
    v = kernel.verify_text(fd, RegistryView(fd.hash, ()), text)
    assert (v.reason, v.detail) == ("malformed", "declaration_token")


@need_tools
def test_t6_differential_sample():
    fd, cases = _f0_cases()
    cases = cases[::3]
    G = gen.foundation(9_900_002)
    fg = [(G.foundation, c) for c in mmdiff.cases_for(G.foundation, 9_900_002, n_ref=3, n_cite=2, n_random=4)]
    n_acc = 0
    for f, (kind, op, e, t) in [(fd, c) for c in cases] + fg:
        v = kernel.verify(f, RegistryView(f.hash, tuple(e)), t)
        assert v.status in ("ACCEPT", "REJECT")
        res = mmdiff.run_tools(mmdiff.to_mm(f, e, t))
        assert res["mmverify"][0] == v.accepted == res["knife"][0], (kind, op, v, res)
        n_acc += v.accepted
    assert n_acc >= 10


def test_t3_t4_case_builders():
    from crucible6.formal.mutate import circular, smuggled_texts
    fd = f0fd()
    items, reg = corpus()
    for i, (_n, t, _v) in enumerate(items):
        pre = reg.prefix(i)
        for _name, c in circular(pre.entries, t):
            assert kernel.verify(fd, pre, c).reason == "forward_or_self_reference"
        texts = smuggled_texts(t)
        assert len(texts) == 30
        for _w, _tok, text in texts:
            v = kernel.verify_text(fd, pre, text)
            assert (v.status, v.reason, v.detail) == ("REJECT", "malformed", "declaration_token")
