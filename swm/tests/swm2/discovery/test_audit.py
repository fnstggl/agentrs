import subprocess
import sys

from swm2.discovery import audit as A


def _rec(init, score, steps=400):
    c = [[1.0] + [score] * 10]
    return {"kind": "whole", "init": init, "frozen": ["slow."], "steps": steps, "worlds": 10, "curve": c, "train_curve": c, "cfg": {"D": 8, "width": 8}, "lr": 0.01, "seed": 0}


def test_ties_between_starts_do_not_depend_on_hashing():
    code = ("from swm2.discovery import audit as A; import sys; sys.path.insert(0, 'tests/swm2/discovery'); from test_audit import _rec; "
            "print(A.adequacy({'a': _rec('x.s0', 0.5), 'b': _rec('x.s1', 0.1), 'c': _rec('x.s2', 0.3)})['whole']['best'])")
    seen = {subprocess.run([sys.executable, "-c", code], env={**__import__("os").environ, "PYTHONHASHSEED": str(k)}, capture_output=True, text=True, check=True).stdout for k in range(4)}
    assert len(seen) == 1


def test_experience_must_beat_the_second_training():
    good, twin, few = [[1.0] + [0.10] * 10] * 6, [[1.0] + [0.20] * 10] * 6, [[1.0] + [0.19] * 10] * 6
    fam = ["a", "a", "b", "b", "c", "c"]
    r = {f"F.laws.{k}": {"result": {"curve": c, "family": fam}} for k, c in (("base", good), ("base1", twin), ("few64", few))}
    assert A.against_twin("experience_new_laws.few64.confirm", r)[1] <= 0                      # better than nothing but not than another seed
    assert A.against_twin("beats.known.confirm", r) is None
