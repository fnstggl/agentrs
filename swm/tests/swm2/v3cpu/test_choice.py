"""R000035/F82: forecasting how hard a problem is must not count as choosing."""
import numpy as np
import pytest

from swm2.v3cpu import choice as CH


def world(r, n=60, g=8, interaction=0.0):
    b, c = r.normal(1, .3, n), r.normal(0, .1, g)
    return b[:, None] + c[None] + interaction * r.normal(0, 1, (n, g)), b, c


def rows(T, ratings):
    out = []
    for c, R in ratings.items():
        for i in range(len(T)):
            j = int(np.argmin(R[i]))
            out.append(dict(problem=f"p{i}", source=f"s{i % 12}", part="known", condition=c, pool=[f"g{k}" for k in range(T.shape[1])], rating=R[i].tolist(), chosen=f"g{j}", loss=float(T[i, j]), start=f"k{i}", work=10, truth=T[i].tolist()))
    return out


def test_a_perfect_forecast_of_difficulty_earns_nothing():
    T, b, c = world(np.random.default_rng(0))
    fixed = np.tile(c, (len(T), 1))
    o = CH.judge(rows(T, {"own": T, "donor": np.roll(T, 1, 0), "fixed": fixed, "blind": fixed + 1}))["known"]
    assert o["forecast"]["own"]["squared error"] == 0 and o["forecast"]["donor"]["squared error"] > .05                      # beats the donor's forecast by far
    assert all(v == [0, 0, 0] for v in o["own over"].values()) and o["choice"] == "UNSUPPORTED" and o["order of the candidates that is the same in every problem"] == 1


def test_a_choice_that_depends_on_the_problem_is_seen():
    r = np.random.default_rng(1)
    T, b, c = world(r, interaction=.1)
    fixed = np.tile(c, (len(T), 1))
    o = CH.judge(rows(T, {"own": T + r.normal(0, .03, T.shape), "donor": np.roll(T, 1, 0), "fixed": fixed, "blind": fixed}))["known"]
    assert o["choice"] == "SUPPORTED" and o["own over"]["donor"][1] > 0 and o["order of the candidates that is the same in every problem"] < .8
    only_harm = CH.judge(rows(T, {"own": fixed, "donor": np.roll(T, 1, 0), "fixed": fixed, "blind": fixed}))["known"]         # a donor that does harm is not a gain of the own state
    assert only_harm["choice"] == "UNSUPPORTED"


@pytest.mark.parametrize("break_", ["pool", "chosen", "start", "missing", "twice", "loss"])
def test_broken_rows_are_refused(break_):
    T, b, c = world(np.random.default_rng(2), n=12)
    R = rows(T, {"own": T, "donor": np.roll(T, 1, 0), "fixed": np.tile(c, (12, 1))})
    if break_ == "pool":
        R[0]["pool"] = R[0]["pool"][::-1]
        R[0]["rating"] = R[0]["rating"][::-1]
    elif break_ == "chosen":
        R[0]["chosen"] = "g" + str((int(R[0]["chosen"][1:]) + 1) % 8)
    elif break_ == "start":
        R[0]["start"] = "other"
    elif break_ == "missing":
        R.pop()
    elif break_ == "twice":
        R.append(dict(R[0]))
    else:
        R[24]["chosen"], R[24]["loss"] = R[24]["chosen"], R[0]["loss"] + 1
        R[24]["rating"], R[24]["chosen"] = R[0]["rating"], R[0]["chosen"]
    with pytest.raises(CH.Refused):
        CH.judge(R)
