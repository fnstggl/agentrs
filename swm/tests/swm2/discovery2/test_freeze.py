"""Freeze first, draw afterwards: refusals, and whether the plan of the confirmation can be run at all."""
import importlib
import inspect

import pytest

from swm2.discovery2 import freeze as F
from swm2.discovery2 import jobs as J
from swm2.discovery2 import labs as L
from swm2.discovery2 import rec as R


def calls(table):
    for k, v in table.items():
        mod, f = v["fn"].rsplit(".", 1)
        yield k, v, getattr(importlib.import_module("swm2.discovery2." + mod), f)


@pytest.mark.parametrize("what", ["development", "rehearsal", "confirmation"])
def test_every_job_can_be_called(what):
    T = F.table() if what == "development" else F.plan(12345, dry=what == "rehearsal")
    for k, v, f in calls(T):
        inspect.signature(f).bind(**v["kw"])
        for m in v["modules"]:
            assert m in F.modules() or "d1." + m in F.modules() or m.startswith("d1."), (k, m)


def test_everything_read_is_written_by_someone():
    dev, P = F.table(), F.plan(12345)
    made = {w for v in dev.values() for w in v.get("writes", ())}
    own = {w for v in P.values() for w in v["writes"]}
    assert {a for v in P.values() for a in v["reads"]} <= made | own
    for k, v in P.items():
        for a in v["reads"]:
            if a in own:                                                                     # what the confirmation makes itself must be waited for
                assert any(a in P[q]["writes"] for q in v["needs"]), (k, a)


def test_the_draw_moves_every_world():
    a, b = F.plan(5_000_000), F.plan(6_000_000)
    assert list(a) == list(b)
    blind = {k for k in a if a[k]["kw"] == b[k]["kw"]}
    own = {w for v in a.values() for w in v["writes"]}
    for k in blind:                                                                          # a job that does not know the draw may only judge what a drawn job has made
        assert set(a[k]["reads"]) & own or any(set(a[q]["reads"]) & own or "start" in a[q]["kw"] for q in a[k]["needs"]), k


def test_kinds_of_worlds_do_not_overlap():
    S = {s: set(L.families(s)) for s in ("train", "dev", "surprise", "confirm", "surprise_confirm")}
    new = S["confirm"] | S["surprise_confirm"]
    assert len(new) == len(S["confirm"]) + len(S["surprise_confirm"]) and not new & (S["train"] | S["dev"] | S["surprise"])


@pytest.fixture
def desk(tmp_path, monkeypatch):
    for n in ("FREEZE", "DRAW", "CONTRACT"):
        monkeypatch.setattr(F, n, str(tmp_path / f"{n}.json"))
    f = {"at": "x", "commit": "x", "code": {"rec": R.code_hash("rec")}, "artifacts": {}, "packages": {}, "claims": {}}
    f["seal"] = R.digest(f)
    R.write_json(F.FREEZE, f)
    return f


def test_draw_once_and_only_from_the_frozen_state(desk, monkeypatch):
    real = R.code_hash
    monkeypatch.setattr(R, "code_hash", lambda m: "changed")
    with pytest.raises(SystemExit, match="not the frozen state"):
        F.draw()
    monkeypatch.setattr(R, "code_hash", real)
    R.write_json(F.FREEZE, {**desk, "claims": {"1": "easier"}})
    with pytest.raises(SystemExit, match="freeze was changed"):
        F.draw()
    R.write_json(F.FREEZE, desk)
    F.draw()
    c, d = R.read_json(F.CONTRACT), R.read_json(F.DRAW)
    assert c["frozen"]["start"] == d["start"] >= 10 ** 6 and any(j["job"].startswith("C1.") for j in c["experiments"]["C1"]["jobs"])
    with pytest.raises(SystemExit, match="already drawn"):
        F.draw()
    with pytest.raises(SystemExit, match="already drawn"):
        F.freeze()


def test_development_records_used_by_the_confirmation_are_frozen(desk, tmp_path, monkeypatch):
    """The rehearsal of 2026-12-27 found that tuned numbers and found programs were read from records nobody had checked."""
    dev = F.table()
    b = F.borrowed(F.plan(12345), dev)
    assert "E1.revision.tune.0" in b and any("taught.programs" in j for j in b) and set(b) <= set(dev)
    monkeypatch.setattr(R, "RUNS", str(tmp_path))
    R.write_json(R.path("one"), {"a": 1})
    f = {**{k: v for k, v in desk.items() if k != "seal"}, "records": {"one": R.file_hash(R.path("one"))}}
    f["seal"] = R.digest(f)
    R.write_json(F.FREEZE, f)
    R.write_json(R.path("one"), {"a": 2})
    with pytest.raises(SystemExit, match="not the frozen state.*one"):
        F.draw()
    from swm2.discovery2 import audit
    assert any("record" in q for q in audit.contract_problems({"frozen": {"records": f["records"]}}))
