import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import bank_audit as A  # noqa: E402


def pool(seed, n=6):
    r = np.random.default_rng(seed)
    return {"X": r.normal(size=(n, 5, 3)).astype(np.float32), "y": r.integers(0, 3, (n, 5)), "Xq": r.normal(size=(n, 4, 3)).astype(np.float32), "yq": r.integers(0, 3, (n, 4)), "n": np.full(n, 5), "k": np.full(n, 3)}, ["a", "b", str(seed)]


def test_one_copied_problem_at_another_place_counts_one_and_a_missing_pool_forbids_the_sentence():
    P = {k: pool(i) for i, k in enumerate(("mine", "old", "third"))}
    look = lambda: A.audit("mine", P.get, ("mine", "old", "third"))
    x = look()
    assert x["says"] == "no problem is shared with any other pool" and x["with"]["old"]["shared tables and kinds"] == 2
    for k in A.FIELDS:
        P["mine"][0][k][4] = P["old"][0][k][1]
    assert look()["with"]["old"]["shared problems"] == 1 and look()["says"] == "1 shared problems"
    P["mine"] = pool(9)
    del P["third"]
    assert look()["says"].startswith("UNKNOWN") and look()["with"]["third"].startswith("UNKNOWN")
    P["third"] = pool(2)
    for k in A.FIELDS:
        P["mine"][0][k][0] = P["mine"][0][k][3]
    assert look()["says"] == "a problem twice in the bank itself"
