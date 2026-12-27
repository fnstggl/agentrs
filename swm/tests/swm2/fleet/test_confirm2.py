"""The second reader on made-up records: planted worths of seeing are found where they are, broken records are refused."""
import copy
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet")
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("confirm2", os.path.join(HERE, "confirm2.py"))
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)
RULES = {"tuned AdamW": [0.0] * 12, "searched rule": [0.1] * 12}


@pytest.fixture(autouse=True)
def rules(monkeypatch):
    monkeypatch.setattr(W.V, "RULES", W.sealed(RULES))


def made(worth, seed=0):
    r, U, E = np.random.default_rng(seed), W.UNITS, W.EACH
    ids, org = np.random.default_rng(1).permutation(U * E + 500)[:U * E].reshape(U, E), np.arange(U * E).reshape(U, E) % 22
    one = dict(tag="a", **W.V.RECIPE, seeds=list(W.SEEDS), sees=True, made_by="x", target_steps=5, checkpoint="c1")
    bank = {"kind": W.BANK, "digest": "d", "plan": W.same(ids), "origins": W.same(org), "tables and kinds": 22, "units": U, "each": E}
    m = W.plain(dict(rules=RULES, bank=bank, files=dict.fromkeys(W.FILES, "f"), engine="e", observing=one, blind=dict(one, tag="b", sees=False, checkpoint="c2"), arms=W.ARMS, grid=W.GRID, conditions=W.CONDITIONS, sets=W.SETS))
    loss, grid = {}, {}
    for c in W.CONDITIONS:
        base = r.uniform(0.6, 1.0, (U, E))
        n = lambda x: (base + x + r.normal(0, 0.03, (U, E))).round(5).tolist()
        loss[c], grid[c] = dict(zip(W.ARMS, (n(0), n(worth[c]), n(0.01), n(0.08), n(0.02)))), [n(0.03) for _ in W.GRID]
    d = dict(manifest=W.sealed(m), problems=ids.tolist(), origin=org.tolist(), names=[str(i) for i in range(22)], loss=loss, grid=grid, **{"same problems": {f"{c}: {a}": True for c in W.CONDITIONS for a in (*W.ARMS, *(f"grid {x}" for x in W.GRID))}})
    return d, m


@pytest.mark.parametrize("home,changed,other,says", [(0.003, 0.02, 0.02, "SUPPORTED: "), (0.003, 0.02, 0.0, "SUPPORTED ONLY WHERE"), (0.02, 0.0, 0.02, "NOT CONFIRMED where"), (0.02, 0.0, 0.003, "NOT CONFIRMED: ")])
def test_the_sentence_follows_the_planted_worths(home, changed, other, says):
    r = W.report(*made(dict(home=home, changed=changed, other=other)))
    assert r["conclusion"].startswith(says)
    for c, x in (("home", home), ("changed", changed), ("other", other)):
        assert abs(r[c]["lead of the one that sees over"]["never saw any"]["mean"] - x) < 0.002 and r[c]["worth of seeing, tables and kinds as units"]["units"] == 22
    assert abs(r["more worth when changed than at home"]["mean"] - (changed - home)) < 0.002


def reseal(d, m):
    d["manifest"] = W.sealed(m)


BROKEN = {"seeds of the first look": lambda d, m: [m[k].__setitem__("seeds", list(range(1000, 1064))) for k in ("observing", "blind")], "control observed": lambda d, m: m["blind"].__setitem__("sees", True),
          "control is the researcher": lambda d, m: m.__setitem__("blind", dict(m["observing"], sees=False)), "control practised less": lambda d, m: m["blind"].__setitem__("target_steps", 4),
          "the first bank": lambda d, m: m["bank"].__setitem__("kind", "bank_confirm"), "an easier condition": lambda d, m: m["conditions"]["other"].__setitem__("scale", 0.5), "another rule": lambda d, m: m["rules"].__setitem__("searched rule", [0.2] * 12),
          "a condition missing": lambda d, m: d["loss"].pop("other"), "an arm on other problems": lambda d, m: d["same problems"].__setitem__("changed: never saw any", False), "an arm not checked": lambda d, m: d["same problems"].pop("changed: grid 0.01"),
          "problems exchanged between units": lambda d, m: d["problems"].reverse(), "a problem twice": lambda d, m: d["problems"][0].__setitem__(0, d["problems"][1][0]), "a number missing": lambda d, m: d["loss"]["changed"]["sees"][3].__setitem__(4, float("nan")),
          "the control's numbers are the researcher's": lambda d, m: d["loss"]["changed"].__setitem__("never saw any", d["loss"]["changed"]["sees"]), "a shorter grid": lambda d, m: d["grid"]["home"].pop(), "other origins": lambda d, m: d["origin"][0].reverse()}
GOOD = {}


@pytest.mark.parametrize("what", list(BROKEN))
def test_broken_records_are_refused(what):
    if not GOOD:
        GOOD["x"] = made(dict(home=0.003, changed=0.02, other=0.02))
    d, m = copy.deepcopy(GOOD["x"])
    BROKEN[what](d, m)
    reseal(d, m)
    with pytest.raises(W.Refused):
        W.report(d, m)


def test_another_manifest_is_refused():
    d, m = GOOD.get("x") or made(dict(home=0.003, changed=0.02, other=0.02))
    with pytest.raises(W.Refused, match="another manifest"):
        W.report(dict(d, manifest="z"), m)


def test_a_spent_bank_is_refused_before_anything_else(tmp_path, monkeypatch):
    d, m = GOOD.get("x") or made(dict(home=0.003, changed=0.02, other=0.02))
    monkeypatch.setattr(W.V, "MANIFESTS", str(tmp_path))
    json.dump(m, open(tmp_path / "confirm_z.json", "w"))
    json.dump({W.BANK: "earlier"}, open(tmp_path / "looks.json", "w"))
    with pytest.raises(W.Refused, match="spent"):
        W.run("z")


# the audit asks what the frozen reader does not (R000013/F38)
spec = importlib.util.spec_from_file_location("audit_confirm2", os.path.join(HERE, "audit_confirm2.py"))
Q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q)


def look():
    if "audit" not in GOOD:
        d, m = made(dict(home=0.003, changed=0.02, other=0.02))
        for c in W.CONDITIONS:                                                               # an untrained researcher writes AdamW 0.001
            d["loss"][c]["before practice"] = d["grid"][c][W.GRID.index(1e-3)]
        GOOD["audit"] = (dict(d, updates=183500800), m)
    return copy.deepcopy(GOOD["audit"])


def test_the_audit_takes_a_clean_record_and_counts_the_registered_work():
    d, m = look()
    r = Q.records(d, m)
    assert Q.UPDATES == r["updates"] == 183500800 and len(r["digests"]) == 42 and len(r["unavailable"]) == 2


FAKES = {"one condition's results used for another": lambda d: (d["loss"].__setitem__("other", d["loss"]["changed"]), d["grid"].__setitem__("other", d["grid"]["changed"])), "one step size not run": lambda d: d["grid"]["home"].__setitem__(4, d["grid"]["home"][3]),
         "one unit's row used twice": lambda d: d["loss"]["other"]["sees"].__setitem__(5, d["loss"]["other"]["sees"][6]), "less work": lambda d: d.__setitem__("updates", 183500800 - 80 * 48), "no count": lambda d: d.pop("updates"), "an untrained researcher that is not AdamW 0.001": lambda d: d["loss"]["home"].__setitem__("before practice", d["loss"]["home"]["never saw any"]),
         "only the seeing arm has its pairs exchanged": lambda d: d["loss"]["changed"].__setitem__("sees", [*d["loss"]["changed"]["sees"][1:], d["loss"]["changed"]["sees"][0]]), "two pairs of one arm exchanged": lambda d: d["loss"]["home"].__setitem__("never saw any", [d["loss"]["home"]["never saw any"][i] for i in (1, 0, *range(2, 64))]),
         "arms of a condition on other draws": lambda d: d["grid"]["changed"].__setitem__(4, d["grid"]["changed"][4][::-1])}


@pytest.mark.parametrize("what", list(FAKES))
def test_the_audit_refuses(what):
    d, m = look()
    FAKES[what](d)
    with pytest.raises(Q.Failed):
        Q.records(d, m)


def test_the_audit_notices_exchanged_seeds():
    x = np.random.default_rng(0).uniform(0.7, 0.9, (64, 4)).round(5)
    assert Q.compare(x, x, "")["rows"] == 64
    with pytest.raises(Q.Failed, match="differs"):
        Q.compare(x[[1, 0, *range(2, 64)]], x, "")
    with pytest.raises(Q.Failed, match="told apart"):
        Q.compare(x[[0, 0, *range(2, 64)]], x[[0, 0, *range(2, 64)]], "")


def test_the_replay_notices_whole_arms_that_were_exchanged():
    """R000014: the arrays of the two arms exchanged pass every check of the record alone and turn the result round."""
    d, m = look()
    units = [0, 1, 2, 3]
    new = {c: {a: np.array(d["loss"][c][a])[units] for a in ("sees", "never saw any")} for c in W.CONDITIONS}
    assert all(x["equal to the record"] == 1 for x in Q.identity(new, d, units).values())
    x = d["loss"]["changed"]
    x["sees"], x["never saw any"] = x["never saw any"], x["sees"]
    Q.records(d, m)
    with pytest.raises(Q.Failed, match="not those of the record"):
        Q.identity(new, d, units)
