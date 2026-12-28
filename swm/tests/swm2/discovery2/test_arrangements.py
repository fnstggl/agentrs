"""E21: parts are found where they exist, placements are complete, the general belief is unchanged without memory, and the rules tell broken learners from working ones."""
import numpy as np
import pytest
import torch

from swm2.discovery2 import arrangements as A
from swm2.discovery2 import laws as W
from swm2.discovery2 import mixes as M
from swm2.discovery2 import parts as P


class Law(W.Kind):
    """Two channels, exact: 0 follows its input 1, 1 decays and is driven by the actuator. One open number per channel."""

    def __init__(self):
        super().__init__(2, 1, R=2, h=4)
        with torch.no_grad():
            self.logs.fill_(-6.0)

    def fields(self, x):
        a, b, u = x[..., 0], x[..., 1], x[..., 2]
        z = torch.zeros_like(a)
        return torch.stack([torch.stack([torch.sin(3 * b) - a, torch.sin(3 * b), z], -1), torch.stack([u - b, z, u], -1)], -2)


def world(n=3, T=24, dt=0.25, seed=0, c=(0.5, -0.4), order=(2, 0)):
    """Three channels; order says where the two channels of ``Law`` sit; the third follows a law that is no part. The actuator is reversed."""
    r, out = np.random.default_rng(seed), []
    for _ in range(n):
        U = -r.uniform(-1, 1, (T, 1))
        y = [np.append(r.uniform(-1, 1, 2), r.uniform(-1, 1))]
        for t in range(T):
            a, b, d = y[-1]
            y.append(np.array([a + dt * ((1 + c[0]) * np.sin(3 * b) - a), b + dt * (-(1 + c[1]) * U[t, 0] - b), d + dt * (0.9 * a * d + 0.5 * np.cos(2 * a) - 0.6 * d)]))
        Y = np.zeros((T + 1, 3))
        Y[:, [*order, 3 - sum(order)]] = np.array(y)
        out.append({"y": Y + r.normal(0, 1e-3, Y.shape), "U": U, "T": T, "sigma": np.full(3, 1e-3), "noise": np.full(3, 1e-3)})
    return out, {"N": 3, "M": 1, "dt": dt, "size": np.ones(3)}


def test_placements_are_complete():
    a = P.places(Law(), 3, 2)
    assert len(a[0]) == 6 * 2 * 2 and len({(tuple(p.tolist()), tuple(q.tolist()), tuple(s.tolist())) for p, q, s in zip(*a)}) == 24


def test_finds_the_part_its_place_and_its_sign():
    o, spec = world()
    A_, s = P.search(Law(), *[x for x in (lambda q: (q[0], q[1], q[2], q[3]))(W.pad(o, spec))], spec["dt"])
    best = int(s[:, 0].argmax())
    assert A_[0][best].tolist() == [2, 0]
    best = int(s[:, 1].argmax())
    assert A_[0][best, 1].item() == 0 and A_[2][best].tolist() == [-1.0]


def test_believes_in_parts_only_where_they_are():
    from swm2.discovery2.rec import art
    import os
    if not os.path.exists(art("P_E4.kernel.s0.pkl")):
        pytest.skip("needs the learner")
    from swm2.discovery2 import grown
    base = grown.Base("E4.kernel.s0")
    o, spec = world(4)
    b = P.Belief({"law/21": Law()}, base, o, spec)
    assert b.familiar[2] > 0.9 and b.familiar[0] > 0.9 and b.familiar[1] < 0.5
    ask = np.array([x["y"][0] for x in o]), np.stack([x["U"] for x in o]), 24
    e = lambda q: np.mean((q.predict(*ask)[:, :, [0, 2]] - np.stack([x["y"] for x in o])[:, :, [0, 2]]) ** 2)
    never, none = b.weigh((-1e9, 1.0)).predict(*ask), P.Belief({}, base, o, spec).predict(*ask)
    assert np.allclose(never, none, atol=1e-9)
    assert e(b.weigh((0.0, 1.0))) < 0.5 * np.mean((none[:, :, [0, 2]] - np.stack([x["y"] for x in o])[:, :, [0, 2]]) ** 2)


def test_arrangements():
    for q in range(60):
        for n in (3, 5):
            a = M.plan(q, n=n)
            assert len(a) == n and {n, n + 1} <= {v for _, i in a for v in i} and all(k not in i for k, (_, i) in enumerate(a))
    a, b = ({tuple((k, tuple(i)) for k, i in M.plan(q)) for q in s} for s in (range(40), range(100, 110)))
    assert not a & b, "a test arrangement was practised"


def tables(gain=0.6, growth=1.0, whole=0.5, more=0.5, alien=0.0, harm=0.0, big=0.8, seed=0):
    r = np.random.default_rng(seed)
    f, g, h = (np.repeat([f"{x}{i}" for i in range(n)], m) for x, n, m in (("a", 30, 3), ("b", 15, 2), ("u", 30, 3)))
    base = lambda n: -np.linspace(0.4, 2.9, 7)[None] + r.normal(0, 0.3, (n, 1))
    e = lambda x, d: x - d + r.normal(0, 0.05, x.shape)
    X, Y, Z = base(90), base(30), base(90)
    lv = {0: 0.0, 5: 1 - growth, 10: 1 - growth / 2, 20: 1.0, 40: 1.0}
    new = {**{str(s): e(X, gain * (v if s else 0)) for s, v in lv.items()}, "practised": e(X, 0), "whole": e(X, gain * whole), "went on practising": e(X, gain * more), "alien": e(X, alien), "familiar": np.ones((90, 7))}
    lar = {**{str(s): e(Y, big * (v if s else 0)) for s, v in lv.items()}, "practised": e(Y, 0), "went on practising": e(Y, 0)}
    return (new, f), (lar, g), ({"0": e(Z, 0), "69": e(Z, -harm)}, h), np.repeat(["x", "y", "z"], 30)


def test_rules():
    v = lambda **k: A.judge(*tables(**k))["verdicts"]
    assert set(v(gain=1.5).values()) == {"SUPPORTED"}
    n = v(gain=0.0, big=0.0)
    assert not {n[k] for k in ("P1", "P2", "P3", "P5", "P8")} & {"SUPPORTED"}
    assert v(gain=1.5, growth=0.0)["P2"] != "SUPPORTED" and v(gain=1.5, whole=1.0)["P3"] != "SUPPORTED" and v(gain=1.5, more=1.0)["P4"] != "SUPPORTED"
    assert v(gain=1.5, alien=1.5)["P6"] != "SUPPORTED" and v(harm=0.3)["P7"] == "UNSUPPORTED"


def test_every_kind_is_registered_in_a_fresh_process():
    import subprocess
    import sys
    code = "from swm2.discovery2 import arrangements as A, labs as L; [L.REG[f] for a in A.alphabets() for q in A.kinds(a) for f in q]"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0
