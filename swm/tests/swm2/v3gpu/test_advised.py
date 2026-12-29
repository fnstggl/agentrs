"""What the core is told by its tools (experiments/swm3/v3/advised.py)."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3"))
from swm2.v3gpu import programs as PR, workspace as WS                                        # noqa: E402
import advised as A                                                                           # noqa: E402
from read import Library                                                                      # noqa: E402

tools = A.Tools(Library("cho1"), 4, 2)
key, w, env, J = PR.problems("advised test", 12, 0.5, q=16)
X, y, on = env.rows(torch.full((12,), 16, device="cuda"))


def test_a_rows_forecast_does_not_know_its_label(monkeypatch):
    """With one setting of the solver and one graph nothing is weighed by scores of all rows: then the forecast of a row must be exactly the same whatever its own label is"""
    monkeypatch.setattr(A.SO, "LAM", (0.3,)), monkeypatch.setattr(A.SO, "TAU", (2.0,))
    one = tools.of(1)
    z = y.clone()
    z[:, 3] = (z[:, 3] + 1) % env.k
    a, b = (one(X, v, on, env.classes, key, J.X)[0] for v in (y, z))
    assert (a[:, 3, :12] - b[:, 3, :12]).abs().max() < 2e-3                                  # three advisers x four classes
    assert (a[:, 4:, :12] - b[:, 4:, :12]).abs().max() > 0.05                                # the other rows hear of it
    assert (a[:, 3, 12:15] - b[:, 3, 12:15]).abs().max() > 0.05                              # and its own loss changes


def test_no_advice_at_the_start_and_foreign_advice_after():
    torch.manual_seed(0)
    n = A.Advised(d=128, blocks=2, depth=2, heads=4).cuda().eval()
    with torch.no_grad():
        plain, told = A.read(n, env, key, [8, 16], J.X, None), A.read(n, env, key, [8, 16], J.X, tools)
        assert all((a.exp() - b.exp()).abs().max() < 1e-3 for a, b in zip(plain, told))       # begins as the reader it comes from
        for l in (n.row[2], n.ask[2], n.trust):
            torch.nn.init.normal_(l.weight, std=0.02)
        away = torch.arange(12, device="cuda").roll(1)
        assert (A.read(n, env, key, [16], J.X, tools)[0] - A.read(n, env, key, [16], J.X, tools, away)[0]).abs().max() > 1e-2


def test_a_tool_can_be_passed_through():
    n = A.Advised(d=128, blocks=2, depth=2, heads=4).cuda().eval()
    with torch.no_grad():
        n.core.answer.weight.zero_(), n.core.answer.bias.zero_()
        n.trust.bias.copy_(torch.tensor([1.0, 0.0, 0.0]))
        said = tools(X, y, on, env.classes, key, J.X)[2][:, :, 0]
        assert (A.read(n, env, key, [16], J.X, tools)[0].exp() - said.exp()).abs().max() < 1e-3
