"""The exported library read by plain arrays gives the learner's own numbers"""
import importlib
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
from swm2.v3cpu import book as BK                                                            # noqa: E402

L = importlib.import_module("library")


def test_arrays_say_what_the_learner_says(tmp_path):
    own = {"I.12.1": BK.blank(2, 1), "I.11.19": BK.blank(6, 2), "II.34.2": BK.blank(3, 3)}
    torch.save({"own": own}, tmp_path / "bank.pt")
    z = L.export(tmp_path / "bank.pt")
    assert z["family"].tolist() == ["I.12.1", "I.11.19", "I.14.3"] and all(v.dtype != object for v in z.values())
    U = np.random.default_rng(0).uniform(-1.7, 1.7, (300, 6)).astype(np.float32)
    for i, (f, m) in enumerate(own.values()):
        assert np.abs(L.number(z, i, U[:, :m]) - f(torch.tensor(U[:, :m])).numpy()).max() < 2e-3
