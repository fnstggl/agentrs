"""E4 replay: decisions depend only on training and validation measurements up to the epochs reached; test values and later epochs never matter."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments" / "swm3" / "efficiency"))
import e4_lcbench as E  # noqa: E402


def _fake(seed: int) -> dict:
    r = np.random.default_rng(seed)
    q = r.random(2000)
    ep = np.arange(52)
    val = 100 * (q[:, None] * (1 - np.exp(-ep[None, :] / (5 + 20 * r.random((2000, 1))))))
    g = {"val": val, "test": val + r.normal(0, 1, val.shape), "time": np.cumsum(r.uniform(0.5, 1.5, (2000, 52)), 1), "tr": val + 1,
         "vce": 2 - val / 60, "tce": 2 - val / 55, "loss": 2 - val / 50, "grad": r.normal(0, 1, (2000, 52, 10))}
    g["grad_shuf"] = g["grad"][r.permutation(2000)]
    g["U"] = float(np.median(g["time"][:, 51]))
    return g


@pytest.fixture()
def world(monkeypatch):
    E._G.clear()
    names = [f"d{i}" for i in range(4)]
    for i, nm in enumerate(names):
        E._G[nm] = _fake(i)
    E._G.update(names=names, training=names[:3], evaluation=names[3:], hpf=np.random.default_rng(9).normal(0, 1, (2000, 7)),
                cfg_train=np.arange(1000), cfg_test=np.arange(1000, 2000))
    yield names
    E._G.clear()


@pytest.mark.parametrize("method", ["portfolio", "halving", "portfolio+halving", "policy:curves", "policy:curves+grad"])
def test_hidden_values_do_not_change_decisions(world, method, monkeypatch):
    if method.startswith("policy"):
        fs = method.split(":")[1]
        k = len(E.act_features(E._G["d0"], 0, 1, 50.0, 0.5, fs))
        P = E._poly(np.zeros((1, k)))
        pol = E.Policy(np.random.default_rng(1).normal(0, 1, P.shape[1]), np.zeros(P.shape[1]), np.ones(P.shape[1]), fs)
        monkeypatch.setattr(E, "policy", lambda *a: pol)
    j = {"name": "d3", "split": "datasets", "method": method, "k": 2, "order": 0, "rep": 0}
    runs = []
    for perturb in (False, True):
        if perturb:
            g = E._G["d3"]
            reached = first["reached"]
            mask = np.ones((2000, 52), bool)
            for c, e in reached.items():
                mask[c, :e + 1] = False
            r = np.random.default_rng(5)
            for key in ("val", "tr", "vce", "tce", "loss"):
                g[key] = np.where(mask, g[key] + r.normal(0, 30, g[key].shape), g[key])
            g["grad"] = np.where(mask[:, :, None], r.normal(0, 9, g["grad"].shape), g["grad"])
            g["test"] = g["test"] + r.normal(0, 30, g["test"].shape)
        ep = E.Ep("d3", "datasets")
        calls = []
        orig = ep.train
        ep.train = lambda c, e, _o=orig: (calls.append((int(c), int(e))), _o(c, e))[1]
        pri = E.order_of(0)[:2]
        pf = E.portfolio_scores(pri, "datasets")
        order = np.argsort(-pf + 1e-9 * np.random.default_rng(0).random(2000), kind="stable") if method != "halving" else np.random.default_rng(0).permutation(2000)
        if method.startswith("policy"):
            E.run_policy(ep, E.policy(), order, pf)
        else:
            E.run_fixed(ep, "portfolio" if method == "portfolio" else "halving", order, np.random.default_rng(0))
        runs.append(calls)
        if not perturb:
            first = {"reached": dict(ep.at)}
    assert runs[0] == runs[1]
