"""The upper ladder levels must run on records of the right shape, pass when every comparison is good and fail when the learner is no better than its controls. All numbers here are made up."""
import numpy as np
import pytest

from swm2.discovery import ladder_high as LH


def claim(x, laws=6, each=8, seed=0):
    r = np.random.default_rng(seed)
    d = (x + 0.02 * r.normal(size=laws * each)).tolist()
    return {"difference": d, "cluster": [f"law{i}" for i in range(laws) for _ in range(each)], "dataset": "confirm_x", "unrelated_gain": [0.0] * len(d), "over_unrelated": x, "score_difference": x,
            "per_lineage": {"a0": x, "a1": x}}


def fake(good):
    bad = {"wrong_member", "untrained", "twin", "shuffled"}

    def res(j):
        if j.startswith("X.improver"):
            k = {"apprentice": good, "blank": 0.0, "uniform": 0.0, "told": 0.3, "improved": good, "ancestor": 0.0}
            return {"targets": [{"target": t, "improvers": {q: {"gain": claim(v, seed=i)["difference"]} for i, (q, v) in enumerate(k.items())}} for t in ("s0", "s4")]}
        if j.startswith("X.self_improvement.small"):
            return {"log": [{"learner": {"gain_at_equal_compute": [good] * 4, "edit": "learned_form", "accepted": good > 0}}] * 3}
        if j.startswith("F.simulators"):
            return {"curve": [[1.0, 0.5, 0.2]] * 4}
        if j.startswith("ML."):
            return {"curve": [[1.0, 0.5, 0.2]] * 4}
        if any(f".{b}" in j for b in bad) or "self_improvement.uniform" in j:
            return claim(0.0)
        if "no_forgetting" in j:
            return claim(0.0)
        return claim(0.3 if "told" in j or "128" in j else good)
    return res


@pytest.mark.parametrize("good, passes", [(0.3, True), (-0.1, False)])
def test_levels(monkeypatch, good, passes):
    monkeypatch.setattr(LH, "_res", fake(good))
    monkeypatch.setattr(LH, "FI_ml", lambda a, b: claim(good))
    monkeypatch.setattr(LH.FI, "laws", lambda names: {})
    for f in (LH.level5, LH.level6, LH.level7, LH.level8, LH.level9, LH.level10):
        r = f()
        assert (r["behaviour"]["value"] > r["behaviour"]["needed"]) == passes, (f.__name__, r)
