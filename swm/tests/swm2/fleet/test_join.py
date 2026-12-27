import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import join as J  # noqa: E402
import match as MA  # noqa: E402


def part(seeds, **new):
    i = {k: 1 for k in MA.KEYS} | dict(planned=256, broad=[[8, 4]], rows=[[1e-2, s] for s in seeds], target_steps=10, total_updates=20, process="p", made_by="e") | new
    return i, {"a": 256, "P": torch.tensor([[float(s), 1.0] for s in seeds]), "mean": torch.tensor([[float(s), 2.0] for s in seeds])}


def test_every_editor_keeps_its_own_weights_whatever_the_order_of_the_parts():
    (a, x), (b, y) = part([2, 3]), part([1, 0])
    info, w = J.joined([a, b], [x, y], ["a", "b"], 4)
    assert info["rows"] == [[1e-2, s] for s in range(4)] and w["P"][:, 0].tolist() == [0, 1, 2, 3] and w["mean"][:, 1].tolist() == [2] * 4
    assert info["target_steps"] == 20 and info["total_updates"] == 40 and info["planned"] == w["a"] == 256
    assert MA.recipe(info, 1e-2, 64, .5, "e") == MA.recipe(a, 1e-2, 64, .5, "e")


def test_refusals():
    good = part([0, 1])
    for bad in (part([1, 2]), part([2, 4]), part([2, 3], each=8), part([2, 3], broad=[]), part([2, 3], made_by="other"), part([2, 3], rows=[[3e-3, 2], [3e-3, 3]])):
        with pytest.raises(SystemExit):
            J.joined([good[0], bad[0]], [good[1], bad[1]], ["a", "b"], 4)
    i, w = part([2, 3])
    with pytest.raises(SystemExit):
        J.joined([good[0], i], [good[1], dict(w, a=128)], ["a", "b"], 4)
