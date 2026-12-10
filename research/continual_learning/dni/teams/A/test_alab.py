"""Minimal tests of the invariants CRG relies on (run: PYTHONPATH=src:. python dni/teams/A/test_alab.py)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alab, numpy as np, torch


def test_conformal_quantile():
    s = torch.arange(1, 100, dtype=torch.float32)          # m = 99 scores 1..99
    assert alab.conformal_upper(s, 0.01) == 99.0           # ceil(100*0.99) = 99-th smallest
    assert alab.conformal_upper(s, 0.10) == 90.0           # ceil(100*0.90) = 90
    assert alab.conformal_upper(s, 0.001) > 99.0           # below 1/(m+1): max + eps (conservative)


def test_conformal_coverage_empirical():
    rng = np.random.default_rng(0)
    miss = []
    for _ in range(300):
        cal = torch.tensor(rng.normal(size=200), dtype=torch.float32)
        tau = alab.conformal_upper(cal, 0.05)
        new = rng.normal(size=2000)
        miss.append(float((new > tau).mean()))
    assert np.mean(miss) <= 0.05 + 0.005, np.mean(miss)    # E[miss] <= alpha (split conformal)


def test_zero_gate_bitwise():
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(64, 10), 1)
    z = torch.randn(64, 10) * 50
    g = torch.zeros(64)
    q = (1 - g)[:, None] * p + g[:, None] * torch.softmax(z, 1)
    assert torch.equal(p, q)


def test_crgd_protected_inputs_unchanged():
    torch.manual_seed(0)
    d = 784
    mk = lambda n, shift: {"x": torch.rand(n, d) + shift, "y": torch.randint(0, 10, (n,))}
    tasks = []
    for t, sh in enumerate((0.0, 3.0, -3.0)):
        a, c, v = mk(400, sh), mk(100, sh), mk(100, sh)
        tasks.append({"id": t, "classes": list(range(10)), "x_fit": a["x"], "y_fit": a["y"], "x_cal": c["x"],
                      "y_cal": c["y"], "x_val": v["x"], "y_val": v["y"]})
    m = alab.CRGD("mnist", 10, h=16, grow_min_gain=-1.0, alpha_sched="summable", band_logit=0.5, disc_epochs=3)
    m.learn_task(tasks[0], 2)
    ref = m.probs(tasks[0]["x_val"]).clone()
    for t in tasks[1:]:
        m.learn_task(t, 2)
    G, _ = m.gates_all(tasks[0]["x_val"])
    prot = G[:, 1:].max(1).values == 0
    assert prot.float().mean() > 0.5
    assert torch.equal(m.probs(tasks[0]["x_val"])[prot], ref[prot])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
