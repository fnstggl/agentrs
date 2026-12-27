"""E16: every arm is what its name says. (E15 failed exactly this.)"""
import pickle

import numpy as np
import pytest
import torch

from swm2.discovery2 import kernel, labs as L, lives as V, nets as N, origins as O, packs
from swm2.discovery2.rec import art


def share(state):
    """Prior variance of the functions' part on real evidence, relative to the Gaussian process with the largest variance."""
    net = kernel.Kernel(plain=True)
    net.load_state_dict(state)
    ev = N.Ev(packs.load("dev"), np.arange(0, 132, 22), 6, [0])
    seen, old = [], net.sparse.forward
    net.sparse.forward = lambda z: (seen.append(old(z)), seen[-1])[1]
    with torch.no_grad():
        net.infer(ev, 6)
        x, m = net.nodes(ev.y[:, :6, :-1], ev.U[:, :6], ev.dt)
        f = net.feats(x, m, ev)[..., :-1]
    return float(torch.exp(net.logv + seen[0].clamp(-8, 4)).mean() * (f ** 2).sum(-1).mean())


def test_the_old_arm_had_functions_and_the_new_one_has_none():
    assert share(O.load("E4.kernel_plain.s0")["state"]) > 0.1                                 # the defect of E15
    raw = O.load("E4.gp_raw")["state"]
    assert share(raw) < 1e-3
    zero = {n: (torch.zeros_like(v) if n.startswith("phi.") else v) for n, v in raw.items()}
    assert share(zero) == 0.0


def test_numbers_are_trained_and_functions_are_not():
    r = O.numbers("test.numbers", seed=0, steps=12)
    st = pickle.load(open(art("P_test.numbers.pkl"), "rb"))
    assert st["cfg"]["kind"] == "kernel" and share(st["state"]) == 0.0 and r["largest change of a number"] > 1e-2 and "numbers" not in N.KIND


def test_textbook_terms_are_written_exactly():
    r = O.textbook("test.textbook")
    assert max(r["unexplained share per term"]) < 0.01


@pytest.mark.parametrize("what", ["numbers", "functions"])
def test_moving_takes_exactly_one_half(what):
    O.moved("test.moved", "E4.kernel.s0", what)
    a, raw, t = (O.load(q)["state"] for q in ("test.moved", "E4.gp_raw", "E4.kernel.s0"))
    for n in raw:
        assert torch.equal(a[n], (t if n.startswith(O.FUNCTIONS) == (what == "functions") else raw)[n])


@pytest.fixture(autouse=True, scope="module")
def tidy():
    import os
    yield
    for n in ("numbers", "textbook", "moved"):
        if os.path.exists(art(f"P_test.{n}.pkl")):
            os.remove(art(f"P_test.{n}.pkl"))
