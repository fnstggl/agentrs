"""E15: worlds without a recurring mechanism, the same exam as E14, and rules that say the right thing on made-up tables."""
import numpy as np

from swm2.discovery2 import fields as F, labs as L, rec as R, second


def test_random_worlds_are_usable_and_never_repeat_a_law():
    assert len(F.FIELD) == 40 and not set(F.FIELD) & {f for s in ("train", "dev", "confirm", "fresh") for f in L.families(s)}
    for q in (0, 7, 21, 39):
        f = f"field{q:02d}"
        good, bad = L.usable("field", f, 3, limit=20)
        assert len(good) == 3 and len(bad) < 3
        a, b = (L.World("field", f, i, plain=True, units=0.0) for i in good[:2])
        s, u = np.full((1, a.D), 0.3), np.full((1, a.M), 0.5)
        assert a.N == L.World("train", F.PRACTICE[q], 0).N and not np.allclose(a.p["f"](s, u, None), b.p["f"](s, u, None))


def test_the_exam_is_the_one_of_the_second_confirmation():
    d = R.read_json(second.DRAWN)
    old = R.result("E14.exam.random.laser")["rows"][:2]
    new = F.exam("laser", {"s0": second.NET}, d["first"], n=2)["rows"]
    assert [q["world"] for q in new] == [q["world"] for q in old] and [q["x"]["s0"] for q in new] == [q["x"]["present"] for q in old]


def test_rules():
    r, f = np.random.default_rng(0), np.repeat([f"k{i}" for i in range(18)], 8)
    base = r.normal(-2, 0.8, len(f))
    arm = lambda g: np.stack([base - g + r.normal(0, 0.05, len(f)) for _ in range(3)])
    v = F.judge({"raw": np.stack([base] * 3), "full": arm(0.7), "plain": arm(0.7), "fields": arm(0.3), "plain fields": arm(0.3)}, f)
    assert v["numbers"][0] == "numbers are enough" and v["smoothness"][0] == "mechanisms" and abs(v["gain over no practice"]["full"][0] - 0.7) < 0.03
    v = F.judge({"raw": np.stack([base] * 3), "full": arm(0.7), "plain": arm(0.3), "fields": arm(0.7), "plain fields": arm(0.3)}, f)
    assert v["numbers"][0] == "functions" and v["smoothness"][0] == "random worlds are enough"


def test_rounding_repairs_only_what_fails():
    import torch
    r = np.random.default_rng(1)
    X = torch.tensor(r.normal(size=(3, 40, 4)))
    good = X @ X.transpose(-1, -2) + torch.eye(40, dtype=torch.double)
    a = good.clone()
    a[1] = 1e4 * X[1] @ X[1].T - 1e-5 * torch.eye(40, dtype=torch.double)                     # what rounding does to a matrix with hardly any noise
    old = torch.linalg.cholesky
    try:
        old(a)
        raise AssertionError("the example should fail")
    except torch.linalg.LinAlgError:
        pass
    with F.rounding():
        L_ = torch.linalg.cholesky(a)
        assert torch.equal(torch.linalg.cholesky(good), old(good))
    assert torch.linalg.cholesky is old and torch.equal(L_[0], old(good)[0]) and torch.allclose(L_[1] @ L_[1].T, a[1], atol=0.02)
