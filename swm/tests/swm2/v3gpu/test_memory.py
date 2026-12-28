"""Which graphs a memory keeps: merit decides every place, the order of the list none (the fault of memories made before 18:10 on 2026-12-28)."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../experiments/swm3/v3"))


def table(P=24, G=90, seed=0):
    return -1 + 0.3 * torch.randn(P, G, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def test_the_order_of_the_list_decides_nothing():
    import memory as ME
    h = table()
    a = ME.choose(h, torch.ones(90, dtype=torch.bool), 64)
    mix = torch.randperm(90, generator=torch.Generator().manual_seed(1))
    b = ME.choose(h[:, mix], torch.ones(90, dtype=torch.bool), 64)
    assert len(set(a)) == 64 and a == [int(mix[j]) for j in b]


def test_places_after_the_first_cover_go_by_merit():
    import memory as ME
    h = table()
    h[:, :40] -= 2.0                                                                         # first in the list and useless
    assert min(ME.choose(h, torch.ones(90, dtype=torch.bool), 50)) >= 40


def test_only_what_is_allowed_and_no_more_than_there_is():
    import memory as ME
    on = torch.zeros(90, dtype=torch.bool)
    on[10:30] = True
    assert sorted(ME.choose(table(), on, 64)) == list(range(10, 30))


def test_the_first_cover_is_the_greedy_one():
    import memory as ME
    h = table()
    got, best = ME.choose(h, torch.ones(90, dtype=torch.bool), 5), torch.full((24,), -3.0, dtype=torch.float64)
    for j in got:
        assert abs(float(torch.maximum(h, best[:, None]).mean(0).max()) - float(torch.maximum(h[:, j], best).mean())) < 1e-9
        best = torch.maximum(best, h[:, j])
