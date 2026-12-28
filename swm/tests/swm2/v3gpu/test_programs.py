"""Random programs as hidden mechanisms."""
import torch

from swm2.v3gpu import keyed as KE, programs as PR, worlds as W


def test_a_program_problem_depends_on_its_key_only_and_has_real_classes():
    key = KE.keys("programs", 48)
    a, b = PR.Programs(key), PR.Programs(key[16:32])
    x, y = a.rows("r", 256)
    x2, y2 = b.rows("r", 256)
    assert torch.equal(x[16:32], x2) and float((y[16:32] == y2).float().mean()) > 0.999      # the same up to rounding at a threshold
    assert bool((y < a.k[:, None]).all()) and float((a.k >= 2).float().mean()) > 0.9
    p = torch.stack([(y == c).float().mean(1) for c in range(4)], 1)
    h = -(p * p.clamp(min=1e-9).log()).sum(1) / a.k.float().log().clamp(min=0.1)
    assert float((h > 0.5).float().mean()) > 0.8, h


def test_labels_follow_from_the_inputs():
    a = PR.Programs(KE.keys("programs2", 32), noise=(0.0,))
    x = a.examples("e", 200)
    assert float((a.answer(x, "one") == a.answer(x, "two")).float().mean()) == 1.0


def test_both_is_one_world_after_the_other():
    key, w, env, J = PR.problems("both", 12, 0.5, q=16)
    f = W.World(key[:6], W.TRAIN, (0.0, 0.05, 0.1), ties=False)
    n = torch.full((12,), 32, device="cuda")
    X, y, on = env.rows(n)
    X1, y1, _ = W.Public(f).rows(n[:6])
    assert torch.equal(X[:6], X1) and torch.equal(y[:6], y1) and J.X.shape[:2] == (12, 16) and env.B == 12 and bool(on.all())
