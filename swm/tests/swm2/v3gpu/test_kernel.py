"""The learned-kernel control (experiments/swm3/v3/kernel.py)"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3"))
from swm2.v3gpu import programs as PR                                                          # noqa: E402
import kernel as K                                                                             # noqa: E402

torch.manual_seed(0)
a = K.Kernel(d=64, layers=1, M=2, D=16).cuda()
key, w, env, J = PR.problems("kernel test", 6, 0.5, q=8)


def test_unbought_labels_and_other_questions_do_not_matter():
    """The answers at 8 rows do not know the labels of the rows bought later, nor what else is asked"""
    with torch.no_grad():
        p = a(env, [8, 32], J.X)[0]
        old = env._y.clone()
        env._y[:, 8:] = 0
        q = a(env, [8, 32], J.X[:, :3])[0]
        env._y.copy_(old)
        assert (p[:, :3].exp() - q.exp()).abs().max() < 2e-3
        env._y[:, 1] = (env._y[:, 1] + 1) % env.k
        assert (a(env, [8, 32], J.X)[0].exp() - p.exp()).abs().max() > 1e-2
        env._y.copy_(old)
        assert (p.exp().sum(2) - 1).abs().max() < 1e-3 and (p.exp() * ~env.classes[:, None]).max() < 1e-6


def test_the_past_changes_the_features_through_the_solve():
    b = K.Kernel(d=64, layers=1, M=2, D=16).cuda()
    (-b(env, [32], J.X)[0].gather(2, J.y[..., None]).mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in b.parameters())


def test_the_practice_draws_are_those_of_the_reader():
    """Same order of draws as read.py: portion, depth, how many portions"""
    s = open(os.path.join(os.path.dirname(K.__file__), "read.py")).read()
    i = [s.index(x) for x in ("a = r.choice((8, 8, 16, 32, 64, 128))", "agent.depth = r.choice(deep)", "r.randint(1, 3)", 'PR.problems(f"read {stream} {seed} {s}", B, programs, q=q)')]
    assert i == sorted(i)
