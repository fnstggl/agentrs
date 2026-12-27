"""The reader of the confirmation on made-up records: a planted lead is found, and the review's counterexamples (R000007/F21) are refused."""
import copy
import importlib.util
import json
import os

import numpy as np
import pytest

P = os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet", "confirm.py")
spec = importlib.util.spec_from_file_location("confirm", P)
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)


RULES = {"tuned AdamW": [0.0] * 12, "searched rule": [0.1] * 12}
V.RULES = V.sealed(RULES)                                                                    # stands for the registered rules


def seal(d, m):
    d["manifest"] = V.sealed(m)
    return d, m


def made(lead=0.02, look=0.02, seed=0):
    r, U, E = np.random.default_rng(seed), V.UNITS, V.EACH
    one = dict(tag="a", **V.RECIPE, seeds=list(V.SEEDS), sees=True, made_by="x", target_steps=5, checkpoint="c1")
    ids, org = np.random.default_rng(1).permutation(U * E + 500)[:U * E].reshape(U, E), np.arange(U * E).reshape(U, E) % 22
    bank = {"kind": V.BANK, "digest": "d", "plan": V.same(ids), "origins": V.same(org), "tables and kinds": 22, "units": U, "each": E, "grid": [[1, 32]]}
    m = dict(rules=RULES, bank=bank, files=dict.fromkeys(V.FILES, "f"), engine="e", observing=one, blind=dict(one, tag="b", sees=False, checkpoint="c2"), units=U, each=E, arms=list(V.ARMS), grid=list(V.GRID))
    base, n = r.uniform(0.6, 1.0, (U, E)), lambda x: (base + x + r.normal(0, 0.03, (U, E))).tolist()
    ids = ids.tolist()
    d = dict(loss=dict(zip(V.ARMS, (n(0), n(0.05), n(lead), n(look), n(lead + 0.02), n(lead)))), grid=[n(lead + 0.02) for _ in V.GRID], grid_rates=list(V.GRID), problems={k: ids for k in (*V.ARMS, *(f"grid {x}" for x in V.GRID))},
             origin=org.tolist(), names=[str(i) for i in range(22)])
    return seal(d, m)


def test_finds_the_planted_lead_and_only_that():
    r = V.report(*made())
    assert r["conclusion"].startswith("SUPPORTED") and abs(r["claims"]["researcher against searched rule"]["mean"] - 0.02) < 0.002
    assert all(r[f"by origin, against {k}"]["verdict"] == "SUPPORTED" and r[f"by origin, against {k}"]["units"] == 22 for k in ("searched rule", "one that never observed"))
    assert r["lead over the searched rule that remains when it sees another training"]["nothing_left"]
    assert V.report(*made(look=0.0))["conclusion"].startswith("a better schedule")
    assert V.report(*made(lead=0.0))["conclusion"].startswith("NOT SUPPORTED")


def alias(d, m):
    m["blind"] = dict(m["observing"])


def masked(d, m):
    m["blind"] = dict(m["observing"], tag="b", sees=True, checkpoint="c2")


BROKEN = {"control is an alias": alias, "control was trained observing": masked, "control practised less": lambda d, m: m["blind"].__setitem__("steps", 128), "a seed twice": lambda d, m: [m[k]["seeds"].__setitem__(1, 1000) for k in ("observing", "blind")],
          "seeds 0-63 instead": lambda d, m: [m[k].__setitem__("seeds", list(range(64))) for k in ("observing", "blind")], "no bank in the manifest": lambda d, m: m.pop("bank"), "no rules in the manifest": lambda d, m: m.pop("rules"),
          "code not bound": lambda d, m: m.pop("files"), "another searched rule": lambda d, m: m["rules"].__setitem__("searched rule", [0.2] * 12), "another recipe": lambda d, m: [m[k].__setitem__("steps", 512) for k in ("observing", "blind")],
          "all arms permuted alike": lambda d, m: [v.__setitem__(slice(None), v[::-1]) for v in d["problems"].values()], "fewer origins": lambda d, m: d["origin"].__setitem__(0, [0] * V.EACH),
          "control missing": lambda d, m: (d["loss"].pop("one that never observed"), d["problems"].pop("one that never observed")), "shorter grid": lambda d, m: (d["grid"].pop(), d["grid_rates"].pop()),
          "problems shared by two seeds": lambda d, m: ([v.__setitem__(1, v[0][::-1]) for v in d["problems"].values()], m["bank"].__setitem__("plan", V.same(d["problems"]["researcher"]))), "an arm on other problems": lambda d, m: d["problems"].__setitem__("tuned AdamW", d["problems"]["tuned AdamW"][::-1]),
          "fewer problems": lambda d, m: [v.__setitem__(0, v[0][:-1] + v[0][:1]) for v in d["problems"].values()], "number missing": lambda d, m: d["loss"]["searched rule"][3].__setitem__(5, float("nan")),
          "control repeats the researcher": lambda d, m: d["loss"].__setitem__("one that never observed", d["loss"]["researcher"])}


@pytest.mark.parametrize("what", BROKEN)
def test_refuses(what):
    d, m = copy.deepcopy(made())
    m = copy.deepcopy(m)
    BROKEN[what](d, m)
    with pytest.raises(V.Refused):
        V.report(*seal(d, m))


def test_refuses_another_manifest():
    d, m = made()
    m["margin"] = 0.001
    with pytest.raises(V.Refused):
        V.report(d, m)


def test_the_code_of_a_helper_is_bound(tmp_path, monkeypatch):
    """R000008/F23: probe.other as identity must change the digest the runner compares."""
    for f in V.FILES:
        (tmp_path / f).write_bytes(open(os.path.join(V.HERE, f), "rb").read())
    a = V.code()
    monkeypatch.setattr(V, "HERE", str(tmp_path))
    assert V.code() == a
    (tmp_path / "probe.py").write_text((tmp_path / "probe.py").read_text().replace("torch.roll(y, 1, 1)", "y"))
    assert V.code() != a


def test_a_bank_without_its_mask_of_new_rows_is_refused(tmp_path, monkeypatch):
    import torch
    from swm2.fleet import banks as BK, pool as PO
    d = torch.load(PO.DIR + "/bank_trial.pt", weights_only=True)
    a = BK.full(d)
    x = dict(d, fresh=torch.ones_like(d["fresh"]))
    assert BK.full(x) != a
    monkeypatch.setattr(PO, "DIR", str(tmp_path))
    for bad in (x, {k: v for k, v in d.items() if k != "fresh"}):
        torch.save(bad, tmp_path / "bank_trial.pt")
        with pytest.raises(RuntimeError):
            BK.Bank("bank_trial", "cpu")


def test_a_spent_bank_is_refused_from_an_empty_output_folder(tmp_path, monkeypatch):
    """R000009/F28: the same, valid manifest a second time, with nothing in the folder for results."""
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(os.path.dirname(V.__file__))
    real = os.path.join(os.path.dirname(V.__file__), "..", "..", "..", "results", "swm3", "fleet", "manifests")
    m = json.load(open(os.path.join(real, "confirm_r1.json")))
    json.dump(m, open(tmp_path / "confirm_r1.json", "w"))
    json.dump({V.BANK: V.sealed(m)}, open(tmp_path / "looks.json", "w"))
    monkeypatch.setattr(V, "MANIFESTS", str(tmp_path))
    monkeypatch.setattr(V, "RULES", V.sealed(m["rules"]))
    from swm2.fleet import records as RD
    monkeypatch.setattr(RD, "RUNS", str(tmp_path / "empty"))
    with pytest.raises(V.Refused, match="spent"):
        V.run("r1")
