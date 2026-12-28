"""Judge of the crossed experiment memory x rule (R000040/F87)"""
import numpy as np
import pytest

from swm2.v3cpu import inherit as IH
from swm2.v3cpu.challenge import Refused

SETS = {"old": {"a", "b"}, "found": {"c", "d"}}


def rows(memory=.0, rule=.0, one_rule=False, seed=0, change=lambda r: r):
    r, out = np.random.default_rng(seed), []
    for o in range(5):
        for t in range(18):
            base = r.normal(.6, .08)
            noise = {m: r.normal(0, .01) for m in SETS}
            for m in SETS:
                for u in ("early", "late", "practice", "best", "search"):
                    same = one_rule and u == "late"
                    loss = base - memory * (m == "found") - rule * (u == "late") + (noise[m] if u == "early" or same else r.normal(0, .01))
                    out.append(change(dict(owner=o, target=t, source=t // 2, rule=u, rule_digest="early" if same else u, memory=m, memory_digest=m, parent=f"p{o}", loss=float(loss), work=100,
                                           decisions=f"{m}{o}{t}" + ("early" if same else u), deployed=["c", "x"] if m == "found" else ["y", "z"])))
    return out


def test_memory_and_rule_are_told_apart():
    o = IH.judge(rows(memory=.05, one_rule=True), SETS)
    assert o["passed on is useful"] == "SUPPORTED" and o["a better way of working was passed on"] == "NOT TESTED" and o["pairs with the same rule under two names, all alike"] == 180
    assert o["deployed graphs that were inherited unchanged"]["early, found"] == .5
    o = IH.judge(rows(memory=.05), SETS)
    assert o["passed on is useful"] == "SUPPORTED" and o["a better way of working was passed on"] != "SUPPORTED"
    o = IH.judge(rows(rule=.05), SETS)
    assert o["passed on is useful"] != "SUPPORTED" and o["a better way of working was passed on"] == "SUPPORTED"


def test_what_cannot_be_checked_is_refused():
    def twice_named(r):
        return dict(r, decisions="other") if r["rule"] == "late" and r["owner"] == 1 else r
    for R in (rows(one_rule=True, change=twice_named), rows()[1:], rows() + rows()[:1], rows(change=lambda r: dict(r, work=150) if r["rule"] == "late" else r), rows(change=lambda r: dict(r, parent=r["rule"])),
              rows(change=lambda r: dict(r, memory_digest="old")), rows(change=lambda r: dict(r, work=1.0))):
        with pytest.raises(Refused):
            IH.judge(R, SETS)


def test_a_missing_rival_keeps_the_claim_open():
    o = IH.judge([r for r in rows(rule=.05) if r["rule"] != "practice"], SETS)
    assert o["a better way of working was passed on"] == "INCONCLUSIVE"
