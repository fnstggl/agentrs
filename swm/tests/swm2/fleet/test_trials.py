import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import trials as T  # noqa: E402

from swm2.fleet import engine as F  # noqa: E402


def test_the_protocol_takes_the_factor_whose_trial_went_better():
    tried = np.array([[[.5, .9, np.nan], [.6, .2, .7]]])
    final = np.array([[[1., 2., 3.], [10., 20., 30.]]])
    assert T.paired(tried, final, (0, 1)).tolist() == [[1., 20., 30.]]
    r = np.random.default_rng(0)
    need = r.integers(0, 2, (3, 500))                                                        # every problem needs one of two factors, and the trial tells which
    whole = np.stack([np.where(need == 0, .7, 1.), np.where(need == 1, .7, 1.), np.full((3, 500), .8)], 1)
    tried = whole + r.normal(0, .01, whole.shape)
    one, two = T.choose(tried, whole, whole)
    assert one[1] == 2 and two[1] == (0, 1) and abs(two[0] - .7) < 1e-9


def test_wrong_outcomes_come_from_the_neighbour_of_the_same_researcher_and_only_in_the_trials(monkeypatch):
    f = torch.arange(2 * 3 * 4 * 5.).reshape(6, 4, 5)
    g = T.shifted(3)(f)
    assert torch.equal(g[0], f[2]) and torch.equal(g[1], f[0]) and torch.equal(g[3], f[5]) and torch.equal(g[5], f[4])
    calls = []
    monkeypatch.setattr(F, "investigate", lambda who, tr, J, graph=False, seen=None, h=None: calls.append(seen))
    usual = F.investigate
    with T.wrong(F, 3):
        F.investigate(None, None, 2, False, None)
    F.investigate(None, None, 2, False, None)
    assert F.investigate is usual and torch.equal(calls[0](f), g) and calls[1] is None


def test_reading_on_known_truth():
    r = np.random.default_rng(1)
    block = r.normal(.85, .02, 16)
    x = lambda s, n=32: block + s + r.normal(0, .004, (n, 1)) + r.normal(0, .004, (n, 16))
    L = {"changed": {"no trials": x(.03), "trials": x(0), "wrong outcome": x(.02), "trials left out": x(.01), "one factor": x(.03, 1), "given protocol": x(-.02, 1)},
         "home": {"no trials": x(.03), "trials": x(0), "wrong outcome": x(0), "trials left out": x(0), "one factor": x(0, 1), "given protocol": x(0, 1)}}
    y = T.read(L)
    assert y["changed"]["learned to investigate"] == "SHOWN" and y["changed"]["better than the given protocol"]["reading"] == "NO"
    assert y["home"]["learned to investigate"] == "NOT SHOWN" and y["home"]["trying pays"]["reading"] == "YES"


def test_every_network_gets_its_own_factor():
    import math
    usual = F.decode
    lay, z = F.net_layout(2, 8, "cpu", torch.float32), torch.randn(6, F.net_layout(2, 8, "cpu", torch.float32).n, 12)
    a = F.decode(z, lay, 32)["lr"]
    with T.each_its_factor(F, torch.tensor([1., .1, 3., 1., .1, 3.])):
        b = F.decode(z, lay, 32)["lr"]
    assert F.decode is usual and torch.allclose((b - a).reshape(6, -1)[:, 0], torch.tensor([1., .1, 3., 1., .1, 3.]).log(), atol=1e-5) and abs(float((b - a)[2].mean()) - math.log(3)) < 1e-5
