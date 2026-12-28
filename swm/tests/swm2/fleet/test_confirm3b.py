import copy
import json
import os
import sys

import pytest

HERE = os.path.join(os.path.dirname(__file__), "..", "..", "..")
sys.path.insert(0, os.path.join(HERE, "experiments", "swm3", "fleet"))
import confirm3 as W  # noqa: E402
import confirm3b as Q  # noqa: E402
from confirm import Refused, digest, sealed  # noqa: E402

OLD = json.load(open(os.path.join(HERE, "results", "swm3", "fleet", "manifests", "confirm_r3.json")))


def new(**bank):
    m = copy.deepcopy(OLD)
    m.update(name="r4", bank=dict(m["bank"], kind=Q.BANK, digest="d", plan="p", origins="o", **bank), again={"instead of": "r3", "manifest of it": sealed(OLD), "why": Q.WHY, "code": digest(Q.ME)})
    return m


def test_only_name_and_bank_may_differ():
    Q.unchanged(new(), OLD)
    with Q.instead(Q.BANK):
        W.check_manifest(new())                                                              # the frozen reader accepts the plan with the new bank
        with pytest.raises(Refused):
            W.check_manifest(OLD)
    assert W.BANK == "bank_third"
    with pytest.raises(Refused):
        W.check_manifest(new())
    for f in (lambda m: m["factors"].update(changed=0.3), lambda m: m["who"]["writes, sees"]["rows"].reverse(), lambda m: m.pop("again"), lambda m: m["again"].update(code="x"), lambda m: m.update(bank=OLD["bank"]),
              lambda m: m["claims"].popitem(), lambda m: m["files"].update({"confirm3.py": "x"}), lambda m: m["bank"].update(each=240), lambda m: m.update(margin=0.001), lambda m: m.update(more=1)):
        m = new()
        f(m)
        with pytest.raises(Refused):
            Q.unchanged(m, OLD)


def test_nothing_is_used_up_when_the_rehearsal_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(Q.V, "MANIFESTS", str(tmp_path))
    monkeypatch.setattr(W, "TAKEN", str(tmp_path))
    for n, m in (("r3", OLD), ("r4", new())):
        json.dump(m, open(tmp_path / f"confirm_{n}.json", "w"))
    done = []
    monkeypatch.setattr(W, "preflight", lambda m: done.append("preflight"))
    monkeypatch.setattr(W, "run", lambda n: done.append(W.BANK))

    def broken(m):
        raise MemoryError
    monkeypatch.setattr(Q, "rehearse", broken)
    with pytest.raises(MemoryError):
        Q.main("run", "r4")
    assert done == ["preflight"] and not (tmp_path / "bank_fourth.taken.json").exists() and not (tmp_path / "looks.json").exists() and W.BANK == "bank_third"
    monkeypatch.setattr(Q, "rehearse", lambda m: done.append("rehearsed"))
    Q.main("run", "r4")
    assert done[1:] == ["preflight", "rehearsed", "bank_fourth"]
    json.dump({"bank_fourth": "x"}, open(tmp_path / "looks.json", "w"))
    with pytest.raises(Refused):
        Q.main("run", "r4")
