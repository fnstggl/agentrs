"""The three explanations of ledger G18: can the reading tell them apart when the truth is known?"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import why as Y  # noqa: E402
from swm2.fleet import engine as F  # noqa: E402
from swm2.investigation import rule as R  # noqa: E402


def test_a_factor_changes_the_step_size_and_nothing_else():
    z = R.inverse(lr=1e-3, wd=1e-4)[None]
    r, _ = Y.Scaled(lambda f, h=None: (z, h), 0.3)(None)
    a, b = (R.decode(x, [0.0, 1.0], [True, False], 32) for x in (z, r))
    assert torch.allclose(b["lr"] - a["lr"], torch.full_like(a["lr"], float(np.log(0.3))), atol=1e-5) and all(torch.equal(a[k], b[k]) for k in ("b1", "b2", "p", "wd", "w", "c"))
    assert torch.equal(Y.Scaled(lambda f, h=None: (z, h), 1.0)(None)[0], z)


def test_conditions_take_back_one_change_at_a_time():
    fam, parts = Y.conditions()
    assert set(parts) >= {"layers", "hidden", "T", "scale", "mb"}
    for k in parts:
        x = fam[f"without {k}"]
        assert x[k] == fam["home"][k] and all(x[j] == fam["changed"][j] for j in x if j != k)


def made(ingredient=None, number=False, rescue=False, n=64, q=256, worth=0.02):
    r, out = np.random.default_rng(0), {}
    for c in ("home", "changed", "other", "without mb", "without scale"):
        w = worth * (c == "changed" or c.startswith("without") and c != f"without {ingredient}") + 0.003
        see = r.uniform(0.6, 0.95, q)[None] + r.normal(0, 0.004, (n, 1))
        gap = np.full((n, q), w) + r.normal(0, 0.004, (n, 1))
        if rescue:
            bad = np.arange(q) < q // 16
            gap = np.where(bad, 16 * gap, 0) + np.where(bad, 1.0 - see, 0) * 0
            see = np.where(bad, 1.0, see)
        out[c] = {"sees": see, "never saw any": see + np.abs(gap) * (1 if rescue else np.sign(gap)), "sees, factored": see, "never saw any, factored": see + gap * (0.1 if number else 0.95)}
    return out


def test_the_reading_finds_the_planted_cause_and_no_other():
    a = Y.read(made(ingredient="mb"))
    assert a["ingredients"]["without mb"]["reading"] == "below half" and a["ingredients"]["without scale"]["reading"] == "above half"
    assert a["one number"]["changed"]["reading"] == a["rescue"]["changed"]["reading"] == "above half"
    b = Y.read(made(number=True))
    assert b["one number"]["changed"]["reading"] == "below half" and b["rescue"]["changed"]["reading"] == b["ingredients"]["without mb"]["reading"] == "above half"
    c = Y.read(made(rescue=True))
    assert c["rescue"]["changed"]["reading"] == "below half" and c["one number"]["changed"]["reading"] == "above half"
