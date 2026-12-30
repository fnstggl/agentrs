import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
import replay as R                                                                           # noqa: E402

WORDS = ["", *R.ONE, *R.TWO, "1", "2", "3", "4", "5", "0.5", "3.142", *(f"x{i}" for i in range(14))]
code = lambda *w: [WORDS.index(q) for q in w]


def test_postfix_programs_say_what_is_written():
    X = np.random.default_rng(0).uniform(1, 5, (40, 14))
    v = R.value(code("x0", "x1", "sub", "x2", "x3", "sub", "mul") + [0, 0], WORDS, X)
    assert np.allclose(v, (X[:, 0] - X[:, 1]) * (X[:, 2] - X[:, 3]))
    assert np.allclose(R.value(code("3.142", "x4", "div", "root", "cos"), WORDS, X), np.cos(np.sqrt(np.pi / X[:, 4])))
    assert R.value(code("x0", "neg", "log"), WORDS, X) is None and R.value(code("2", "3", "add"), WORDS, X) is None and R.value(code("x0", "x1"), WORDS, X) is None


def test_an_export_is_met_and_plants_are_seen(tmp_path):
    r = np.random.default_rng(1)
    X, Z = r.uniform(1, 5, (2, 512, 14)).astype(np.float32), r.uniform(1, 5, (2, 512, 14)).astype(np.float32)
    p = np.array([code("x0", "x1", "mul"), code("x2", "x3", "div")])
    f = lambda i, A: A[:, 0] * A[:, 1] if i == 0 else A[:, 2] / A[:, 3]
    k, cut = np.array([3, 4]), [np.quantile(f(i, X[i]), np.arange(1, q) / q) for i, q in enumerate((3, 4))]
    y, yq = (np.stack([np.searchsorted(cut[i], f(i, A[i])) for i in (0, 1)]) for A in (X, Z))
    more = np.stack([r.permutation(256)[:32] for _ in range(2)])
    C = [np.zeros((2, 512, 5), np.float16) for _ in range(2)]
    loss = np.zeros((2, 2))
    for i in (0, 1):
        for j, m in enumerate((16, 32)):
            P = R.refit(p[i], WORDS, X[i].astype(float), y[i], k[i], Z[i].astype(float), more[i, :m])
            C[j][i, :, :k[i]], loss[i, j] = P, -np.log(P[np.arange(512), yq[i]]).mean()
            assert np.allclose(P.sum(1), 1) and loss[i, j] < .8                              # the true law, few labels
    good = {"X": X, "Z": Z, "y": y, "yq": yq, "k": k, "words": np.array(WORDS), "locks": np.array([16]), "16/rows": more[:, :16], "16/more": more, "16/a/program": p, "16/a/loss": loss, "16/a/chances0": C[0], "16/a/chances1": C[1]}
    path = str(tmp_path / "e.npz")
    said = lambda **q: (np.savez(path, **(good | q)), R.fork(path)["16/a"])[1]
    q = said()
    assert q["fits that do not follow"] == 0 and q["fits"] == 4 and q["a row exchanged is seen in"].endswith("of 2")
    wrong = p.copy()
    wrong[1, 1] = WORDS.index("x5")
    assert said(**{"16/a/program": wrong})["fits that do not follow"] == 2
    late, base = more.copy(), R.refit(p[0], WORDS, X[0].astype(float), y[0], 3, Z[0].astype(float), more[0])

    def moved(j):
        q = more[0].copy()
        q[31] = j
        return np.abs(R.refit(p[0], WORDS, X[0].astype(float), y[0], 3, Z[0].astype(float), q) - base).max()
    late[0, 31] = max((j for j in range(256, 290)), key=moved)                               # not every row can be seen; this one can
    assert said(**{"16/more": late})["fits that do not follow"] == 1
