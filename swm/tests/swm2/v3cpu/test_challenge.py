"""The blind challenge must pass a researcher that uses what it is told after row 8 and fail those that do not. Toy laws; those of the challenge are not here."""
import numpy as np
import pytest

from swm2.v3cpu import challenge as CH


def law(r):
    """Toy: one number of one position, or the mean of one number over all positions"""
    p, c, s = int(r.integers(CH.L)), int(r.integers(CH.CH)), r.choice((-1, 1))
    f = (lambda x: s * x[:, p, c]) if r.random() < .5 else (lambda x: s * x[:, :, c].mean(1))
    f.name = f"{p}{c}{s}"
    return f


def features(x):
    f = np.concatenate([x.reshape(len(x), -1), x.mean(1)], 1)
    return (f - f.mean(0)) / (f.std(0) + 1e-6)


def fit(X, y, k, Xq, only=None):
    """The best single feature by the evidence of the rows seen, ridge on it (a stand-in for a graph) -> forecast, name of the feature"""
    F = features(np.concatenate([X, Xq]))
    a, b, Y = F[:len(X)], F[len(X):], np.eye(CH.C)[y]
    score = [np.abs(np.corrcoef(a[:, j], Y[:, 0])[0, 1]) if a[:, j].std() > 1e-6 and Y[:, 0].std() > 0 else 0 for j in range(F.shape[1])]
    j = int(np.argmax(score)) if only is None else only
    d = np.exp(-(b[:, j][:, None] - a[:, j][None]) ** 2 / .3) + 1e-3
    p = (d @ Y + .5 * Y.mean(0)) / (d.sum(1, keepdims=True) + .5) + 1e-3
    p[:, k:] = 0
    return np.log(np.maximum(p / p.sum(1, keepdims=True), 1e-300)).clip(-600), j


def answers(pub, uses=True, n=32):
    P = len(pub["k"])
    out = {c: dict(logp=np.zeros((P, 2, pub["Xq"].shape[1], CH.C)), graph=np.zeros((P, 2), object), action=np.zeros((P, 2), object), work=np.full((P, 2), 10)) for c in CH.NEED}
    for i in range(P):
        X, k, Xq = pub["X"][i], int(pub["k"][i]), pub["Xq"][i]
        early = fit(X[:8], pub["y"][i, 0, :8], k, Xq)[1]
        found = [fit(X[:n], pub["y"][i, t, :n], k, Xq)[1] if uses else early for t in (0, 1)]
        for t in (0, 1):
            for c in CH.NEED:
                j = {"own": found[t], "restart": early, "late": found[1 - t], "graph": found[1 - t]}.get(c, early)
                out[c]["logp"][i, t] = fit(X[:n], pub["y"][i, t, :n], k, Xq, j)[0]
                out[c]["graph"][i, t], out[c]["action"][i, t] = j, "replace" if j != early else "stop"
    return out | {"digest": CH.digest(pub)}


def test_twins_are_the_same_until_row_eight():
    pub, priv = CH.make(law, b"toy", pairs=24)
    assert (pub["y"][:, 0, :8] == pub["y"][:, 1, :8]).all() and pub["X"].shape == (24, 128, 8, 4)
    w = priv["kind"] == "reversed"
    assert (pub["y"][w, 0, 8:] != pub["y"][w, 1, 8:]).mean() > .3 and (pub["y"][priv["kind"] == "same", 0] != pub["y"][priv["kind"] == "same", 1]).mean() < .1      # one law, noise of their own
    assert "kind" not in pub and sorted(np.unique(priv["kind"])) == sorted(CH.KINDS) and CH.digest(CH.make(law, b"toy", pairs=24)[0]) == CH.digest(pub) != CH.digest(CH.make(law, b"other", pairs=24)[0])


def test_only_a_researcher_that_uses_late_messages_passes():
    pub, priv = CH.make(law, b"toy 2", pairs=48)
    good, bad = CH.judge(pub, priv, answers(pub)), CH.judge(pub, priv, answers(pub, uses=False))
    assert good["reversed"]["own over"]["late"][1] > 0 and good["reversed"]["own over"]["graph"][1] > 0 and good["reversed"]["twins deploy different graphs"] > .7
    assert bad["verdict"] == "UNSUPPORTED" and bad["reversed"]["twins deploy different graphs"] == 0 and bad["reversed"]["own over"]["late"] == [0, 0, 0]
    assert good["same"]["twins deploy different graphs"] == 0 and good["verdict"] in ("SUPPORTED", "INCONCLUSIVE")


@pytest.mark.parametrize("wrong", ["rows", "missing", "sum", "work"])
def test_wrong_answers_are_refused(wrong):
    pub, priv = CH.make(law, b"toy", pairs=24)
    a = answers(pub, uses=False)
    if wrong == "rows":
        a["digest"] = "0"
    elif wrong == "missing":
        a.pop("noprobe")
    elif wrong == "sum":
        a["own"]["logp"] = a["own"]["logp"] + .1
    else:
        a["own"]["work"] = a["own"]["work"] * 1.0
    with pytest.raises(CH.Refused):
        CH.judge(pub, priv, a)
