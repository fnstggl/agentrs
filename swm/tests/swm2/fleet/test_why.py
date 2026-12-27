"""The three explanations of ledger G18: can the reading tell them apart when the truth is known, is a treatment only what it names, does the loop run through? (R000015/F44, F45)"""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import why as Y  # noqa: E402
from confirm3 import tracing  # noqa: E402
from swm2.fleet import engine as F, pool as PO, recurse as RC  # noqa: E402
from swm2.investigation import rule as R  # noqa: E402

f64 = torch.float64


@pytest.mark.parametrize("z0", [-2.0, -1.25, 0.0, 1.25, 2.0])
def test_a_factor_multiplies_the_decoded_step_size_also_at_the_limits(z0):
    lay = F.net_layout(1, 8, "cpu", f64)
    z = R.inverse(lr=1e-3, wd=1e-4).to(f64).expand(1, lay.n, -1).clone()
    z[..., 0] = z0
    a = F.decode(z, lay, 32)
    with Y.rate(0.3):
        b = F.decode(z, lay, 32)
    assert torch.allclose(torch.exp(b["lr"] - a["lr"]), torch.full_like(a["lr"], 0.3)) and all(torch.equal(a[k], b[k]) for k in ("b1", "b2", "p", "wd", "w", "c"))
    assert torch.equal(F.decode(z, lay, 32)["lr"], a["lr"])                                   # outside nothing is left of it


def drawn(cond, name="why"):
    """(all that was drawn by name, the losses) for one fixed rule."""
    pool, log, usual, T = PO.Pool("develop", "cpu", f64), [], F.Targets, []

    class Kept(tracing(F, log)):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            T.append(self)
    F.Targets = Kept
    try:
        x = Y.judged(F.fixed(R.inverse(lr=3e-3).to(f64)[None]), cond, pool, ["common"], 4, name)
    finally:
        F.Targets = usual
    return T, log, x


def small(cond, n=2):
    return cond[0], [(l, max(8, t // 16)) for l, t in cond[1][:n]]


def test_a_renamed_null_treatment_changes_nothing_and_a_treatment_only_what_it_names():
    fam, parts = Y.conditions()
    assert set(parts) == {"layers", "hidden", "T", "scale", "mb"} and all(len(v[1]) == 6 for v in fam.values())
    new = small(fam["changed"])
    a, b = drawn(new), drawn((dict(new[0]), list(new[1])))                                    # the same condition under another name in our table
    assert a[1] == b[1] and np.array_equal(a[2], b[2])
    same = lambda s, t, *k: all(torch.equal(getattr(x, i), getattr(y, i)) for x, y in zip(s, t) for i in k)
    everything = ("ix", "n", "cut_", "hid", "sc", "off", "act")
    m = drawn(small(fam["without mb"]))
    assert same(a[0], m[0], *everything) and {t.mb for t in m[0]} == {16} and {t.mb for t in a[0]} == {4} and a[1] != m[1]
    s = drawn(small(fam["without scale"]))
    assert same(a[0], s[0], "ix", "n", "cut_", "hid", "off", "act") and torch.allclose(torch.log(a[0][0].sc) / 3, torch.log(s[0][0].sc) / 2)
    h = drawn(small(fam["without hidden"]))
    assert same(a[0], h[0], "ix", "n", "cut_", "sc", "off", "act") and not same(a[0], h[0], "hid")
    assert torch.corrcoef(torch.stack([torch.cat([x.hid for x in a[0]]), torch.cat([x.hid for x in h[0]])]))[0, 1] > 0.95   # one uniform number behind both widths
    d = drawn(small(fam["without layers"]))
    assert same(a[0], d[0], "ix", "n", "cut_", "hid", "act") and [t.layers for t in d[0]] == [2, 2]


def made(ingredient=None, number=False, rescue=False, n=64, q=384, worth=0.02, seed=0, shock=0.0):
    r, out = np.random.default_rng(seed), {}
    prob = r.normal(0, shock, q)
    for c in Y.conditions()[0]:
        w = worth * (c == "changed" or c.startswith("without") and c != f"without {ingredient}") + 0.003
        see = r.uniform(0.6, 0.95, q)[None] + r.normal(0, 0.004, (n, 1))
        gap = np.full((n, q), w) + r.normal(0, 0.004, (n, 1)) + prob * (c == "changed")
        if rescue:
            bad = (np.arange(q) // Y.BLOCKS) % 12 == 5
            gap, see = np.where(bad, 12 * np.abs(gap), 0), np.where(bad, 1.0, see)
        out[c] = {"sees": see, "never saw any": see + gap, "sees, factored": see, "never saw any, factored": see + gap * (0.1 if number else 0.95)}
    return out


def test_the_reading_finds_the_planted_cause_and_no_other():
    a = Y.read(made(ingredient="mb"))
    assert a["ingredients"]["without mb"]["reading"] == "below half" and a["ingredients"]["without scale"]["reading"] == "above half"
    assert a["one number"]["changed"]["reading"] == a["rescue"]["changed"]["reading"] == "above half"
    b = Y.read(made(number=True))
    assert b["one number"]["changed"]["reading"] == "below half" and b["rescue"]["changed"]["reading"] == b["ingredients"]["without mb"]["reading"] == "above half"
    c = Y.read(made(rescue=True))
    assert c["rescue"]["changed"]["reading"] == "below half" and c["one number"]["changed"]["reading"] == "above half"


def test_problems_that_all_researchers_share_widen_the_interval():
    """No worth at all, but problems on which every researcher errs the same way: over researchers alone this looks certain, over both it does not."""
    alone = both = 0
    for s in range(200):
        d = Y.blocks(made(worth=0.0, seed=s, shock=0.1)["changed"]["never saw any"] - made(worth=0.0, seed=s, shock=0.1)["changed"]["sees"]) - 0.003
        x, y = Y.interval(d.mean(1)), Y.cross(d)
        alone, both = alone + (x[1] > 0 or x[2] < 0), both + (y[1] > 0 or y[2] < 0)
    assert alone > 100 and both < 20


def test_the_loop_runs_through_all_conditions_and_reads_what_it_has(monkeypatch):
    """R000015/F44: the first version read every condition alone and would have failed at the first ablation."""
    fam, _ = Y.conditions()
    L, saved, said = made(ingredient="mb"), [], []
    judge = lambda arm, f, cond, picking: np.array(L[cond][arm if f == 1.0 else arm + ", factored"]) + (0.001 * abs(np.log(f / 0.3)) if picking else 0)
    out = Y.course(fam, judge, lambda x, cond: [0.9 + x] * 384, lambda x: saved.append((len(x["loss"]), x["complete"])), lambda *a: said.append(a))
    assert saved == [(i, False) for i in range(1, len(fam) + 1)] + [(len(fam), True)] and len(said) == len(fam) == 9
    assert out["ingredients"] == Y.read(Y_loss(L))["ingredients"] and len(out["ingredients"]) == 5 and set(out["lead over the best AdamW in hindsight"]) == set(fam)
    with pytest.raises(KeyError):
        old_reading({"without layers": L["without layers"]})


def test_an_interrupted_loop_goes_on_and_ends_with_the_same_reading():
    fam, _ = Y.conditions()
    L, asked = made(ingredient="mb"), []

    def judge(arm, f, cond, picking):
        asked.append(cond)
        return np.array(L[cond][arm if f == 1.0 else arm + ", factored"]) + (0.001 * abs(np.log(f / 0.3)) if picking else 0)
    saved = []
    whole = Y.course(fam, judge, None, lambda x: saved.append(json.loads(json.dumps(x))), lambda *a: None)
    asked.clear()
    assert Y.course(fam, judge, None, lambda x: None, lambda *a: None, old=saved[3]) == whole and set(asked) == set(list(fam)[4:])


def Y_loss(L):
    return {c: {k: np.array(v).round(5) for k, v in x.items()} for c, x in L.items()}


def old_reading(loss):
    w = {c: x["never saw any"] - x["sees"] for c, x in loss.items()}
    return [w[c] - w["changed"] for c in w if c.startswith("without ")]
