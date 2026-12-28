"""The bench and the edit operators of the recursive improver: children keep knowledge, budgets are equal, selection and judgement use different worlds."""
import os
import pickle

import numpy as np
import pytest
import torch

from swm2.discovery import episodes as EP
from swm2.discovery import neural as N
from swm2.discovery import records as R
from swm2.discovery import rsi as X


@pytest.fixture(scope="module")
def data():
    return EP.groups([EP.episode(("unit", f, i, "rsi", 0), K=4, Q=2)[0] for f in ("power", "nlperm", "trail") for i in range(2)])


@pytest.mark.parametrize("logs", [False, "wide"])
def test_every_edit_is_valid_and_keeps_what_the_parent_knew(data, logs):
    torch.manual_seed(0)
    m = N.Learner("solve", seed=3, logs=logs)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    rec, base = N.save(m), N.curves(m, data)[1]
    for name, op in X.OPS.items():
        p = op(dict(X.LEARNER, logs=logs), None)
        assert X.valid(p), name
        c = N.curves(X.transplant(rec, p, 1), data)[1]
        far = np.abs(np.log(c + 0.01) - np.log(base + 0.01)).mean()
        fresh = np.abs(np.log(N.curves(N.Learner(p["kind"], B=p["B"], mem=p["mem"], width=p["width"], seed=1, logs=logs), data)[1] + 0.01) - np.log(base + 0.01)).mean()
        assert far < 0.12 or far < 0.5 * fresh, (name, far, fresh)


def test_invalid_programs_are_refused_by_the_bench():
    b = X.Bench(steps=8)
    with pytest.raises(ValueError):
        b.run([(None, dict(X.LEARNER, B=400), 1, None)], {})


def test_judge_worlds_are_not_visible_to_selection():
    m = {"familiar": {"family": ["a"], "curve": [[1, 1, 1]]}, "judge_familiar": {"family": ["a"], "curve": [[1, 0, 0]]}}
    assert X.per_world(m)[0][0] > -0.1 and X.per_world(m, True)[0][0] < -4


def test_uniform_improver_never_learns_and_learner_does():
    rec = {"symptoms": [1.0] * len(X.SYMPTOMS), "children": [{"edit": ("wider",), "gain": 0.1}]}
    assert not np.any(X.learn(X.seed_improver("uniform"), rec)["table"]) and np.any(X.learn(X.seed_improver("learner"), rec)["table"])


def test_dearer_programs_get_fewer_steps():
    b = X.Bench(steps=600, unit=X.cost(X.LEARNER))
    assert b.affords(600, X.LEARNER) == 600 and b.affords(600, dict(X.LEARNER, kind="recall")) == 200
    ref = dict(X.LEARNER, B=24, horizon=24)
    for change, measured in (({"kind": "revise"}, 2.07), ({"horizon": 0}, 0.73), ({"horizon": 12}, 0.82), ({"B": 16}, 0.72), ({"B": 40}, 2.35), ({"B": 16, "mem": 0}, 0.62), ({"width": 108}, 1.35),
                             ({"K": [2, 6]}, 0.74), ({"K": [8, 10]}, 1.28)):
        assert abs(X.cost(dict(ref, **change)) / X.cost(ref) / measured - 1) < 0.15, change
