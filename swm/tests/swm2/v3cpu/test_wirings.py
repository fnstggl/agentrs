"""The public pairs of WIRE1: same parts, same first eight labels, only later rows tell; and the reviewer's witness"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
import wirings as WI                                                                         # noqa: E402


def test_pairs_are_matched_and_the_first_eight_labels_say_nothing():
    Z = np.load(os.path.join(HERE, "..", "..", "..", "results", "swm3", "v3cpu", "WIRE1.npz"), allow_pickle=False)
    null = Z["null"]
    assert (Z["y"][:, 0, :8] == Z["y"][:, 1, :8]).all() and 20 <= null.sum() < (~null).sum()
    assert (Z["y"][null, 0] == Z["y"][null, 1]).all() and (Z["yq"][null, 0] == Z["yq"][null, 1]).all()
    for i in np.flatnonzero(~null):
        a, b = Z["value"][i].astype(float)
        assert (Z["y"][i, 0] != Z["y"][i, 1]).mean() > .1 and abs(a.mean() - b.mean()) < .2 and abs(a.std() - b.std()) < .15
        assert abs(Z["X"][i, :, int(Z["d"][i]):]).max(initial=0) == 0


def test_the_witness_and_why_no_sum_can_tell_it():
    m, f = WI.GIVEN["R102"]
    assert f(4, 5, 3, 1) == -2 and f(4, 3, 5, 1) == 4                                        # (a-b)(c-d) and (a-c)(b-d) on the same row
    up = [f(5, 3, c, d) - f(4, 3, c, d) for c, d in ((4, 1), (1, 4))]
    assert up[0] > 0 > up[1]                                                                 # the effect of a turns round: not so in any fixed sum
