"""Predictor calls in the jailed learner role (D6-74 (d); iso.launcher): a PL.predict snapshot served by a jailed
learner process (own uid, chroot, Landlock, seccomp) gives exactly the in-process scores; the role cannot see the
evaluator's code, sealed root or outputs; only C6F1 frames with the LearnerQueryBatch fields cross; its code tree
holds the Track A learner bundle, the server, the snapshot and the learner description, nothing evaluator-side."""
import ast
import os

import numpy as np
import pytest

from crucible6 import gen
from crucible6.evalx.l2 import jailed as J
from crucible6.evalx.l2 import predictors as PR
from crucible6.evalx.l2 import queries as Q
from crucible6.evalx.l2 import scoring as S
from crucible6.gen.families4 import dev_seeds, family_config
from crucible6.iso import fs

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")
CORES = sorted(os.sched_getaffinity(0))[:4]
SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))


def _learner():
    from crucible6.learn import PopLearner, PopulationSpec, PPOHParams
    cfg = family_config("M4-thermal")
    PL = PopLearner(cfg, PopulationSpec("independent"), 0, hp=PPOHParams(hidden=16, conv_channels=4, vec_hidden=16),
                    predictive=True)
    return cfg, PL


def test_jailed_predictions_equal_in_process_and_reach_nothing_evaluator_side(tmp_path):
    from crucible6.iso.launcher import Cluster
    cfg, PL = _learner()
    seed = dev_seeds("M4-thermal", 2, tag="l2-n-test/v1")[1]
    p = gen.generate(cfg, seed)
    s0 = gen.initial_state(cfg, p, seed)
    wq = Q.world_queries(cfg, p, s0, "j0", 7, quota=Q.ForkQuota(1, 1, 2, 1),
                         sources=Q.Sources(T_random=16, T_lab=20, lab_preheats=(8,), lab_ramps=("alt",)))
    ls = PL.init()
    records = tmp_path / "evaluator-out"
    records.mkdir()
    (records / "records.json").write_text("{}")
    probes = ["/root/.crucible6_sealed", SRC, str(records)]
    with Cluster(cores=CORES) as c:
        jp = J.JailedPredictor(c, PL, ls, probe_paths=probes)
        try:
            assert jp.info["uid"] not in (0, os.getuid()) and jp.info["n_bins"] == 4
            assert jp.info["reachable"] == {p_: False for p_ in probes}
            ll = S.score_world(cfg, wq, {"jail": jp, "local": PR.LearnerPredictor(PL, ls)}, batch_size=32)
            assert np.array_equal(np.isnan(ll["jail"]), np.isnan(ll["local"]))
            np.testing.assert_allclose(ll["jail"], ll["local"], rtol=1e-6, atol=1e-7)
            assert jp.calls == len(jp.sent_headers) > 0
            assert all(h == {"op": "predict", "h": h["h"], "arrays": ["grid", "vec", "first", "plan"]}
                       for h in jp.sent_headers)
        finally:
            out = jp.close()
    assert out["final"]["ok"] and out["final"]["value"]["served"] == jp.calls


def test_the_jailed_code_tree_holds_only_learner_code():
    cfg, PL = _learner()
    tree = J.predictor_tree(PL, PL.init())
    files = sorted(os.path.relpath(os.path.join(dp, f), tree) for dp, _, fns in os.walk(tree) for f in fns)
    extra = [f for f in files if not f.startswith("c6learner/")]
    assert extra == ["c6l2/__init__.py", "c6l2/learner.json", "c6l2/serve.py", "c6l2/snapshot.msgpack"]
    mods = set()
    for node in ast.walk(ast.parse(J.SERVER)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert mods == {"json", "os", "socket", "numpy", "crucible6_client", "c6learner"}
