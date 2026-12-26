"""The learned chooser sees only what the learner could know before an experiment, and its training reaches the labels."""
import numpy as np
import torch

from swm2.discovery import chooser as C
from swm2.discovery import neural as N
from swm2.discovery import neural_agent as NA
from swm2.discovery import worlds as W


def _agent(value=None):
    w = W.World("unit", "nlperm", 0, "chooser", 0)
    m = N.Learner("solve", seed=0)
    lab = W.Lab(w, None)
    return w, NA.NeuralAgent(m, lab, np.random.default_rng(0), "disagree", value=value)


def test_features_are_finite_and_do_not_touch_the_world():
    w, ag = _agent()
    acts = ag.lab.sample(ag.rng, 6)
    w.simulate = None                                                          # any hidden simulation would fail now
    a = C.features(ag, acts)
    assert a.shape == (6, C.NF) and np.isfinite(a).all()


def test_value_chooser_decides_the_first_experiment_too():
    seen = []

    def value(ag, acts, d, pr):
        seen.append(len(ag.runs))
        return pr                                                              # prefers the most expensive
    w, ag = _agent(value)
    a = ag.choose()
    assert seen == [0] and a["price"] > 0


def test_fit_learns_an_obvious_rule(tmp_path, monkeypatch):
    r = np.random.default_rng(0)
    B = []
    for i in range(120):
        x = r.normal(0, 1, (10, C.NF))
        B.append({"x": x.tolist(), "gain": (0.4 * x[:, 5]).tolist(), "price": np.ones(10).tolist(), "k": 1, "family": "a", "index": i})
    monkeypatch.setattr(C.R, "load", lambda p: {"a": {"result": {"branches": B}}})
    monkeypatch.setattr(C.R, "ART", str(tmp_path))
    f = C.fit("t", "x", steps=400, seeds=1)
    assert f["captured_fresh"] > 0.9
    assert torch.is_tensor(C.Value()(torch.zeros(1, 3, C.NF))) and C.load(f["name"])
