"""Golden tests of the EGG metric ports (crucible6.evalx.comm.metrics) against EGG v0.1.0's doctest values
(egg/core/language_analysis.py), cross-checks against scipy, and the permutation nulls."""
import base64
import zlib

import numpy as np
import pytest

from crucible6.evalx.comm import metrics as M

# EGG PosDisent doctest sample: torch.manual_seed(0); a1, a2 = torch.randint(0, 10, (1000, 1)) twice; cat -> [1000, 2]
# (regenerated with torch 2.14 and embedded so the golden test does not need torch; sha256 of the uint8 bytes below)
EGG_POSDIS_SAMPLE = (
    "eNollQmOAzEIBAFz/v/DqZ4o2lVmYhvoy1kX76xfns29mHnn1tZxs92vbz3zefeFb262v+tjtZW/6Pcs69XG3Xivb7B2j1XD5koek4Pjtbef5aNU"
    "+/CGJZleZ2+doyNyqtrKYtdppdvXNuaO+nH7lqV9b19RMHhkOX3VzkbW0jMtZduxv6Z3ajLybSVlry2m8xUNv+b4tL67Ztpa8xy6yKFi5vBn98Zt"
    "jQKZ53f1AMf4HCjYHS1z4hvbfkMxpq8O0DHbiqiqLY91n7Adhg4gsihOHUapTuagxx6WAT7TA13O2WYJ4PcELV3G1nozLydlaFGDwPaaHb/UcxAL"
    "P3eHvcjoULPdObMsKtax4YrhIRGga1gwVEhaBwlWAXjRV0DY2KNSudYz59I9+wZ05rU4OBAVQkxLv8ejDVPDiVkCGYhqOXRTn/nSh/pRAEV946EH"
    "zt5zUAJZRwuwbuxkHv4snW3DRPycqAzgwBmKGAvJUMYroI9WYbzsgctUjE9LZIEeW+xFgiWaVv9Fw8bkkt1yNgJ2DQNviZrQ1NAyy2jKnBEDkaNQ"
    "dm7zH9Lohw1Gaw8orCAdOSJvjYLckZHkEQGe9At0eAblxSczAB4pbBHHGlAgT+YAqHBh/8TWc+ixQGdIEfscskYs+IwCAJmIBQuBRfo+MYIyee9g"
    "hFcYvzGHDXNno0vpDkPKgsCe6sxhXdLD9jhVBubnhr409oXYhwMJHFHR6DsJJqvpU6sm6IamHnA0M8GNKxeQ6Dg2W76DO9JeUGBGDpoFMzwG78GB"
    "XUgCPtgwyJfREK3aBhq4dZAAK/EIr8G0qTFwQAEW+POFjcCVRflHzkDAQY4yKSn8oPRgGCRpfP7ngiYnqrIG5Bimh+3PnwC+pMG4PMH0qenUlIRH"
    "/2gaV+JRBI4mUYtS7JR82MsQ0MlkiehKFNN8wd3I1260hNZQC9KApwL3R/MKOTBuCklMDEA4HGk1jidKCXyl4Huu4GN4LCFHU574CJVF+2gWKHQi"
    "+QDjqB2I8SpEURINQo85eTLIESlD2OE5kGcixMlm0gKpExR2KnKKvZHL/ipBNURQLy8VW55HfSLmownkGQCx4qRJYpSPsYL1+BrOEEEoW0jggm28"
    "LXXCCd6bkHcAs3QcEa60oCfORWRkHeqHVkzuxB/nbAAkra7yWimFs+T7QYlshDmlOjQHYII0XnqAXEGo6I5jov00dEwxMlEpxXQx6H4iakmnc2ri"
    "1sSNqDl0o4E/mQSqAkeXyrbGFlUybXwXi47QAHBqir0AEF7rPkAXfHSjOPCkGKLZxmDChiK6D1EXkieaiXJCfXWLsUG6eroq+N20nWZYg3pSF1lz"
    "h6a6M/8BlNkjAg==")
EGG_POSDIS_SHA256 = "3c6701338c449b0f52654f9502590cfc6506f03a197eee6ad06eb0d0f71be39f"


def _egg_sample():
    import hashlib
    raw = zlib.decompress(base64.b64decode(EGG_POSDIS_SAMPLE))
    assert hashlib.sha256(raw).hexdigest() == EGG_POSDIS_SHA256
    return np.frombuffer(raw, np.uint8).reshape(1000, 2).astype(np.int64)


def test_entropy_doctests():
    assert M.entropy_dict({"a": 1, "b": 1}) == pytest.approx(1.0)
    assert M.entropy_dict({"a": 1, "b": 0}) == pytest.approx(0.0, abs=1e-5)
    assert M.entropy([(1, 2), (3, 4)]) == pytest.approx(1.0)          # calc_entropy doctest
    assert M.entropy(["a", "a", "a"]) == 0.0
    assert M.entropy(list(range(8))) == pytest.approx(3.0)


def test_mutual_info_identities():
    x = [0, 1, 2, 3] * 25
    assert M.mutual_info(x, x) == pytest.approx(2.0)
    assert M.mutual_info(x, [0] * 100) == pytest.approx(0.0)
    y = [v % 2 for v in x]
    assert M.mutual_info(x, y) == pytest.approx(1.0)
    xs = [(a, b) for a in range(2) for b in range(2)] * 10            # independent product
    assert M.mutual_info([p[0] for p in xs], [p[1] for p in xs]) == pytest.approx(0.0, abs=1e-12)


def test_topsim_doctests_and_scipy():
    words = ["cat", "dog", "pen", "ben", "ten"]
    mean = [[ord(c) for c in w] for w in words]
    mess = [[ord(c) for c in w] for w in words]
    assert round(M.topsim(mean, mess, "hamming", "hamming"), 6) == 1.0
    assert round(M.topsim(mean, mess, "hamming", "edit"), 6) == 1.0
    scipy = pytest.importorskip("scipy")
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr
    g = np.random.default_rng(3)
    Z = g.integers(0, 3, (60, 3))
    Ms = [tuple(g.integers(0, 4, int(g.integers(1, 5)))) for _ in range(60)]
    assert np.allclose(M.pairwise_hamming(Z), pdist(Z, "hamming"))
    md, sd = pdist(Z, "hamming"), M.message_distances(Ms)
    assert M.spearman(md, sd) == pytest.approx(spearmanr(md, sd).correlation, abs=1e-12)
    assert M.levenshtein("kitten", "sitting") == 3 and M.levenshtein("", "abc") == 3


def test_posdis_golden_egg_value():
    A = _egg_sample()
    assert round(M.posdis(A, A), 6) == 0.978656                       # EGG PosDisent doctest
    assert round(M.posdis(A, np.concatenate([A, np.zeros_like(A)], 1)), 6) == 0.978656   # zero padding ignored


def test_egg_sample_matches_torch_regeneration():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    a1 = torch.randint(low=0, high=10, size=(1000, 1))
    a2 = torch.randint(low=0, high=10, size=(1000, 1))
    assert np.array_equal(torch.cat([a1, a2], dim=1).numpy(), _egg_sample())


def test_bosdis_chaabouni_example():
    attrs = [[i, j] for i in range(4) for j in range(4)]
    msgs = [[0, 0, 4], [0, 0, 5], [0, 0, 6], [0, 0, 7], [1, 4, 1], [1, 5, 1], [1, 6, 1], [1, 7, 1],
            [2, 4, 2], [2, 5, 2], [2, 6, 2], [2, 7, 2], [3, 4, 3], [3, 3, 5], [3, 3, 6], [3, 3, 7]]
    assert round(M.bosdis(attrs, msgs, vocab_size=3), 6) == 1.0
    with pytest.raises(ValueError):
        M.posdis([[0], [1]], [[0], [1]])                             # needs >= 2 attributes


def test_permutation_nulls_separate_codes():
    g = np.random.default_rng(0)
    Z = [tuple(z) for z in g.integers(0, 3, (900, 2))]
    comp = [(1 + a, 1 + b) for a, b in Z]                              # compositional, fully informative
    holistic = [(1 + 3 * a + b, 0) for a, b in Z]                      # informative, not compositional
    rand = [tuple(g.integers(1, 5, 2)) for _ in Z]                     # uninformative
    rc, rh, rr = (M.comm_report(m, Z, vocab_size=10, n_perm_mi=200, n_perm_topsim=50, n_max=300, seed=1)
                  for m in (comp, holistic, rand))
    assert rc["mi"]["I_over_HZ"] == pytest.approx(1.0) and rc["mi"]["p"] == pytest.approx(1 / 201)
    assert rh["mi"]["I_over_HZ"] == pytest.approx(1.0)
    assert rr["mi"]["p"] > 0.01 and rr["mi"]["I"] < rr["mi"]["null_p99"] * 3
    assert rc["topsim"]["topsim"] == pytest.approx(1.0) and rc["topsim"]["topsim"] > rh["topsim"]["topsim"]
    assert rc["disentanglement"]["posdis"] > 0.9 and rh["disentanglement"]["posdis"] < 0.2
    assert rc["disentanglement"]["posdis_permuted"] < 0.05
    assert abs(rr["topsim"]["topsim"]) < 0.1


def test_message_units_windows():
    U = np.zeros((4, 2, 2), np.int64)
    U[1, 0] = (3, 0)
    U[2, 0] = (1, 2)
    U[3, 1] = (0, 4)
    units, idx = M.message_units(U, window=1)
    assert units == [(3, 0), (1, 2), (0, 4)] and idx == [(1, 0), (2, 0), (3, 1)]
    units, _ = M.message_units(U, window=2)
    assert units[0] == (0, 0, 3, 0) and units[1] == (3, 0, 1, 2)
