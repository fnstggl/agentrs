"""Immutable versions, validity intervals, reactivation of a recurring regime, rollback."""
import dataclasses

import pytest

from swm2.revision.hypotheses import Threshold
from swm2.revision.registry import Registry


def rule(thr):
    return Threshold("amount", thr, 1, widths=(5.0,))


def test_versions_are_immutable_snapshots():
    reg = Registry()
    m = rule(500)
    v0 = reg.add(m, parent=None, kind="initial", t=0, cause="H0", activate_from=0)
    m.thr = 1.0  # mutating the caller's object does not touch the stored version
    assert reg.get(v0).snapshot.thr == 500
    work = reg.get(v0).mechanism()
    work.thr = 2.0  # nor does mutating a handed-out copy
    assert reg.get(v0).snapshot.thr == 500
    with pytest.raises(dataclasses.FrozenInstanceError):
        reg.get(v0).parent = "x"


def test_reactivation_of_a_recurring_regime():
    reg = Registry()
    v0 = reg.add(rule(500), parent=None, kind="initial", t=0, cause="H0", activate_from=0)
    v1 = reg.add(rule(300), parent=v0, kind="regime", t=120, cause="H3", activate_from=100)
    assert reg.active().vid == v1
    reg.reactivate(v0, t_from=200, t_now=215)
    assert reg.active().vid == v0
    assert reg.version_at(50).vid == v0
    assert reg.version_at(150).vid == v1
    assert reg.version_at(250).vid == v0
    assert reg.validity(v0, 300) == [(0, 100), (200, 300)]
    assert reg.validity(v1, 300) == [(100, 200)]
    assert len(reg.versions()) == 2  # reactivation creates no new version, nothing is deleted
    assert reg.get(v1).regime != reg.get(v0).regime
    assert reg.lineage(v1) == [v1, v0]


def test_exception_child_keeps_parent_and_regime():
    reg = Registry()
    v0 = reg.add(rule(500), parent=None, kind="initial", t=0, cause="H0", activate_from=0)
    v1 = reg.add(rule(500), parent=v0, kind="exception", t=90, cause="H2", activate_from=0)
    assert reg.get(v1).regime == reg.get(v0).regime
    assert reg.get(v1).parent == v0
    assert {v.vid for v in reg.archived()} == {v0}


def test_rollback():
    reg = Registry()
    v0 = reg.add(rule(500), parent=None, kind="initial", t=0, cause="H0", activate_from=0)
    reg.add(rule(300), parent=v0, kind="regime", t=120, cause="H3", activate_from=100)
    reg.rollback(v0, t_now=130, reason="revision withdrawn")
    assert reg.active().vid == v0
    assert any(e["op"] == "activate" and "rollback" in e["reason"] for e in reg.events())
