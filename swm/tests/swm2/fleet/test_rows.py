import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import rows as Y  # noqa: E402
import why as V  # noqa: E402


def test_what_is_published_gives_the_same_interval_as_the_record():
    r = np.random.default_rng(0)
    d = {"loss": {"home": {k: (0.8 + 0.02 * i + r.normal(0, 0.05, (12, 384))).tolist() for i, k in enumerate(("whole", "none"))}}, "seeds": list(range(12)), "reading": {}, "updates": 5}
    b = Y.small("parts_x", d)["blocks"]["home"]
    x = {k: np.array(v) for k, v in d["loss"]["home"].items()}
    assert V.cross(np.subtract(b["none"], b["whole"])) == V.cross(V.blocks(x["none"] - x["whole"])) and np.shape(b["whole"]) == (12, 16)


def test_single_condition_records_and_rules_keep_their_form():
    x = np.full((3, 384), 0.5).tolist()
    assert np.shape(Y.small("inside_x", {"loss": {"whole": x}})["blocks"]["whole"]) == (3, 16)
    f = Y.small("factorial", dict(rules=[[1, 0, 0]], near=[0.5], moved=[0.1], develop={"0": x[0]}, writers={"w": x}, reading={}))
    assert len(f["blocks"]["rules"]["0"]) == 16 and np.shape(f["blocks"]["w"]) == (3, 16)
