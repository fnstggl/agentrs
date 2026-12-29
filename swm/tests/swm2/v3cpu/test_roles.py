"""An exchange of two active inputs: same mask, other law; the symmetric pair is a null by construction."""
import numpy as np

from swm2.investigation import episodes as E
from swm2.v3cpu import revise as RV, roles as RO


def test_roles():
    for i in range(6):
        pub, host, prv = RO.group(("t", i), E.HELD_FAM)
        at, t = {RO.ROLES[j]: q for q, j in enumerate(prv["kind"])}, int(prv["telling"])
        assert (host[:, 1 - t] == host[0, 1 - t]).all() and (host[at["no value"]] == host[at["roles exchanged"]]).all()
        X = RV.inputs(pub["seed"], pub["d"], RV.DONOR + 2048).astype(float)
        q = RO.quantities(X, pub["tables"], pub["slots"])
        assert np.allclose(q, RO.quantities(X, pub["tables"], pub["slots"], (0, 1)), atol=1e-5) and np.abs(q - RO.quantities(X, pub["tables"], pub["slots"], (1, 0)))[:, 0].mean() > .1
        assert int(prv["column"]) not in pub["slots"] and not {"op", "column", "side", "kind", "telling"} & set(pub)
        out = prv["side"] * X[pub["asked"][at["holds"]], prv["column"]] > 0
        d = prv["yq"][at["holds"]] != prv["yq"][at["roles exchanged"]]
        assert not d[~out].any() and d[out].mean() > .08


def test_the_exchanged_law_is_the_donors_law_at_exchanged_inputs():
    pub, host, prv = RO.group(("t", 1), E.HELD_FAM)
    X, k = RV.inputs(pub["seed"], pub["d"], RV.DONOR + 2048).astype(float), int(pub["k"])
    from sklearn.neighbors import KNeighborsClassifier
    q = RO.quantities(X, pub["tables"], pub["slots"])
    z = (q[:RV.DONOR] - q[:RV.DONOR].mean(0)) / q[:RV.DONOR].std(0)
    m = KNeighborsClassifier(7).fit(z, pub["donor_y"])
    r, t = [RO.ROLES[j] for j in prv["kind"]].index("roles exchanged"), int(prv["telling"])
    at = pub["lots"][t]
    s = lambda o: (m.predict((RO.quantities(X[at], pub["tables"], pub["slots"], o) - q[:RV.DONOR].mean(0)) / q[:RV.DONOR].std(0)) == host[r, t]).mean()
    assert s((1, 0)) > s((0, 0)) + .1 and s((1, 0)) > .6
