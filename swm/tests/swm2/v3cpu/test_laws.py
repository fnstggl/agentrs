import numpy as np

from swm2.v3cpu import formulas as FM, laws as LA


def test_every_law_has_a_value_on_its_whole_range_and_is_asked_like_a_formula():
    before, r = list(FM.F), np.random.default_rng(3)
    for n, (m, f) in LA.L.items():
        assert f.__code__.co_argcount == m, n
        assert np.isfinite(f(*r.uniform(1, 5, (4000, m)).T)).all(), n
    X, y, k, t, at = FM.problem("chemistry/nernst", ("t",), law=LA.L["chemistry/nernst"], cuts="varied")
    assert X.shape[0] == len(y) == 1536 and len(at) == 4 and set(y) == set(range(k))
    fresh = LA.fresh()
    assert len(fresh) == 50 and "engineering/three resistors" in fresh and "economics/two goods" not in fresh and list(FM.F) == before
