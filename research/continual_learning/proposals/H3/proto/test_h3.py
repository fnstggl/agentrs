"""Fast checks of the H3 theorems (run: cd proposals/H3/proto && python -m pytest -q test_h3.py)."""
import math

import numpy as np
import torch

from nsp import Net, Opt, Protector

torch.set_num_threads(1)


def _train(net, prot, opt, g, steps=100):
    for _ in range(steps):
        x = torch.randn(16, net.dims_in[0], generator=g, dtype=net.dtype)
        y = torch.randn(16, net.dims_out[-1], generator=g, dtype=net.dtype)
        ((net.forward(x) - y) ** 2).mean().backward()
        opt.step(prot)


def _setup(proj, kind="adam", mode="exact", kwta=0, hidden=(64, 64)):
    g = torch.Generator().manual_seed(0)
    net = Net(12, 3, hidden, "relu", seed=0, kwta=kwta)
    prot = Protector(net.dims_in, mode)
    P = torch.randn(10, 12, generator=g, dtype=torch.float64)
    with torch.no_grad():
        ref, ins = net.forward(P, return_inputs=True)
    prot.add(ins)
    return net, prot, Opt(net.W, kind, 1e-2, wd=0.01 if kind == "adamw" else 0.0, proj=proj), P, ref, g


def test_displacement_projection_exact_for_adamw():
    net, prot, opt, P, ref, g = _setup("disp", "adamw")
    _train(net, prot, opt, g)
    with torch.no_grad():
        assert float((net.forward(P) - ref).abs().max()) < 1e-11


def test_raw_gradient_projection_fails_for_adam():
    net, prot, opt, P, ref, g = _setup("grad", "adam")
    _train(net, prot, opt, g)
    with torch.no_grad():
        assert float((net.forward(P) - ref).abs().max()) > 1e-3


def test_slot_protection_bitwise():
    net, prot, opt, P, ref, g = _setup("both", "adam", mode="slot", kwta=8, hidden=(128, 128))
    _train(net, prot, opt, g, steps=50)
    with torch.no_grad():
        assert torch.equal(net.forward(P), ref)


def test_interference_variance_identity():
    r = np.random.default_rng(0)
    D, K, n = 512, 8, 4000
    w = r.standard_normal((K, D)) / math.sqrt(D)
    x = r.standard_normal(D)
    sig2 = float(((w[1:] ** 2) * x ** 2).sum())
    eps = []
    for _ in range(n):
        c = r.integers(0, 2, (K, D)) * 2.0 - 1
        W = (w * c).sum(0)
        eps.append((c[0] * x) @ W - w[0] @ x)
    assert abs(np.mean(np.square(eps)) / sig2 - 1) < 0.1


def test_disjoint_masks_exact():
    r = np.random.default_rng(1)
    D, K = 256, 8
    w = r.standard_normal((K, D))
    m = np.zeros((K, D))
    for k in range(K):
        m[k, k * 32:(k + 1) * 32] = 1
    W = (w * m).sum(0)
    x = r.standard_normal(D)
    assert (m[3] * x) @ W == (m[3] * x) @ (w[3] * m[3])
