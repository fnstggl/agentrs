"""Recipients that agree on what is given and differ on what has to be bought."""
import numpy as np
import pytest

from swm2.investigation import episodes as E
from swm2.v3cpu import revise as RV


def test_the_group():
    telling = []
    for i in range(12):
        pub, host, prv = RV.group(("test", i), E.TRAIN_FAM)
        X, k = RV.inputs(pub["seed"], pub["d"], RV.DONOR + 2048), int(pub["k"])
        z = prv["side"] * X[:, prv["column"]] < 0
        t, at = int(prv["telling"]), {RV.KINDS[j]: i for i, j in enumerate(prv["kind"])}
        assert z[pub["first"]].all() and not z[pub["lots"][t]].any() and z[pub["lots"][1 - t]].all()
        assert (host[:, 1 - t] == host[0, 1 - t]).all()                                      # the placebo says the same to all
        a, b = host[at["holds"], t], host[at["reversed"], t]
        assert (a != b).mean() > .4 and (host[at["no value"], t] == b).all() and not set(pub["first"]) & set(pub["lots"].ravel())
        q = pub["asked"]
        assert z[q[at["no value"]]].all() and .7 < (~z[q[at["holds"]]]).mean() < .8 and (q[at["holds"]] == q[at["other"]]).all()
        assert set(pub) == {"seed", "d", "k", "donor_y", "first", "first_y", "lots", "asked"} and pub["donor_y"].max() < k
        assert not set(q.ravel()) & (set(pub["lots"].ravel()) | set(pub["first"]) | set(range(RV.DONOR)))
        telling.append(t)
    assert set(telling) == {0, 1}


def test_the_host_sells_and_counts():
    pub, host, prv = RV.group(("test", 3), E.HELD_FAM)
    src = RV.crossed(prv["kind"])
    h, x, t = RV.Host(host), RV.Host(host, src), int(prv["telling"])
    assert (src != np.arange(4)).all() and all((host[i, t] != host[src[i], t]).any() for i in range(4))   # whoever is heard has another law
    assert (h.buy(2, 1) == host[2, 1, :4]).all() and (h.buy(2, 1) == host[2, 1, 4:8]).all() and h.bought.sum() == 2 and (x.buy(2, 1) == host[src[2], 1, :4]).all()
    for _ in range(4):
        h.buy(2, 1)
    with pytest.raises(RV.Refused):
        h.buy(2, 1)


def test_price_and_groups():
    L, n = {"a": np.full((5, 4), .5), "b": np.full((5, 4), .6)}, {"a": np.full((5, 4), 2), "b": np.zeros((5, 4))}
    L["b"][:, 0] += np.arange(5) * .01
    o = RV.compare(L, n, "a", "b")
    assert abs(o["all"][0] - .085) < 1e-6 and o["reversed"] == [.08, .08, .08] and o["all"][1] > 0


def test_a_policy_that_does_not_listen_gains_nothing_from_its_own_answers():
    """R000047/F94: zero purchases, zero effect of crossing; the pair is chosen on practice groups and only applied elsewhere"""
    import importlib.util
    import json
    import os
    here = os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu", "revise.py")
    spec = importlib.util.spec_from_file_location("revise_room", here)
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    r = [M.group(("test", i), E.TRAIN_FAM) for i in range(2)]
    for g in r:
        for kind, a in g["policies"].items():
            v = a["diagnostic 0"]
            assert v[0] == v[2] and v[1] == v[3] == v[4] == 0 and a["diagnostic placebo 4"][0] == a["diagnostic placebo 4"][2]
            assert a["diagnostic 4"][4] > 0                                                  # crossed replies are other ones, for every kind
        assert g["policies"]["no value"]["diagnostic as the first lot says"][1] == 0
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        f = os.path.join(t, "a.jsonl")
        open(f, "w").write("".join(json.dumps(g) + "\n" for g in r))
        k = M.lock(f)
        assert k["diagnostic"].startswith("diagnostic") and not k["cheap"].startswith(("diagnostic", "told"))
        o = M.read(f, {"cheap": k["cheap"], "diagnostic": "diagnostic 0"})
        assert o["diagnostic over itself with crossed feedback"]["all"] == [0, 0, 0] and not o["room"]["listening is needed (lead over cheap gone when the same rule hears another recipient)"]


def test_the_packet_is_judged_by_kind():
    pub, rep, prv = RV.pack(b"x", 3, E.HELD_FAM)
    assert set(pub) == {"seed", "d", "k", "donor_y", "first", "first_y", "lots", "asked"} and rep["replies"].shape == rep["crossed"].shape == (3, 4, 2, RV.LOT * RV.LOTS)
    lp = np.full((2, 3, 4, RV.ASKED, 4), -np.inf)
    for g in range(3):
        k = int(pub["k"][g])
        lp[:, g, :, :, :k] = -np.log(k)
        for i in range(4):
            if prv["kind"][g, i] == 1:                                                       # the second arm knows the reversed recipient
                lp[1, g, i, :, :k] = np.log(.02 / max(k - 1, 1))
                lp[1, g, i, np.arange(RV.ASKED), prv["yq"][g, i]] = np.log(.98)
    lots = np.zeros((2, 3, 4, 2), int)
    lots[1, ..., 0] = 2
    o = RV.judged(pub, prv, lp, lots, ["none", "knows"], ["none"])
    c = o["over"]["knows over none"]
    assert c["reversed"][0] > .4 and c["holds"] == [-.02] * 3 and o["lots by kind"]["knows"] == [2] * 4
    with pytest.raises(RV.Refused):
        RV.judged(pub, prv, lp + .1, lots, ["none", "knows"], ["none"])


def test_the_second_packet_changes_inputs_and_leaves_the_first_as_it_was():
    import hashlib
    a = RV.group(("test", 5), E.HELD_FAM)
    h = hashlib.sha256(b"".join(np.ascontiguousarray(d[q]).tobytes() for d in (a[0], a[2]) for q in sorted(d)) + a[1].tobytes()).hexdigest()
    assert h[:16] == "573208fbfc0d36b9"
    for i in range(8):
        pub, host, prv = RV.group(("test", i), E.HELD_FAM, RV.INPUTS)
        at, t = {RV.INPUTS[j]: q for q, j in enumerate(prv["kind"])}, int(prv["telling"])
        assert (host[:, 1 - t] == host[0, 1 - t]).all() and (host[at["no value"]] == host[at["column swapped"]]).all()
        src = RV.crossed(prv["kind"], RV.INPUTS)
        assert src[at["column swapped"]] == at["merged"] and src[at["merged"]] == at["holds"] == src[at["no value"]] and src[at["holds"]] == at["column swapped"]
        X = RV.inputs(pub["seed"], pub["d"], RV.DONOR + 2048)
        out = prv["side"] * X[pub["asked"][at["holds"]], prv["column"]] > 0
        d = lambda q: (prv["yq"][at[q]] != prv["yq"][at["holds"]])
        assert not d("column swapped")[~out].any() and not d("merged")[~out].any() and d("column swapped")[out].mean() > .08 and d("merged")[out].mean() > .05
