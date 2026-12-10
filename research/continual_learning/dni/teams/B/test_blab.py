"""Tests: manual gradient == autograd; LCO at its initial phi == Adam to within the negligible pull."""
import math
import torch
import numpy as np
import blab


def test_grad():
    g = torch.Generator().manual_seed(0)
    P = blab.init_net(20, 5, 7, g)
    X = torch.randn(13, 20, generator=g)
    Y = torch.randint(0, 5, (13,), generator=g)
    loss, G = blab.loss_grad(P, X, Y)
    Q = [p.clone().requires_grad_(True) for p in P]
    l2 = torch.nn.functional.cross_entropy(blab.forward(Q, X), Y)
    l2.backward()
    assert abs(loss - float(l2)) < 1e-5
    for a, b in zip(G, Q):
        assert torch.allclose(a, b.grad, atol=1e-5), (a - b.grad).abs().max()


def test_lco_init_is_adam_first_task():
    tasks = [{"X": torch.randn(200, 20), "Y": torch.randint(0, 5, (200,)), "Xv": torch.randn(50, 20),
              "Yv": torch.randint(0, 5, (50,))}]
    phi = blab.lco_init_phi(log_eta=math.log(1e-3))
    a = blab.run_stream(tasks, 20, 5, "lco", {}, phi=phi, seed=1, steps=30, hidden=7)
    b = blab.run_stream(tasks, 20, 5, "ft", {"lr": 1e-3}, seed=1, steps=30, hidden=7)
    for p, q in zip(a["P"], b["P"]):
        assert torch.allclose(p, q, atol=1e-6)


if __name__ == "__main__":
    test_grad()
    test_lco_init_is_adam_first_task()
    print("ok")
