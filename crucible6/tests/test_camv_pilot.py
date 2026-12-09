"""WS-CAMV pilot driver (experiments/camv/camv_pilot.py): the evaluator-side concentration observer changes nothing a
learner sees or learns, the learner/observer join is exact, and the P1 'mechanism-relevant' cells are as declared in
docs/CAM_VARIANTS.md section 2."""
import copy
import importlib.util
from pathlib import Path

import jax
import numpy as np
import pytest

from crucible6.benchmarks.runner import ObjectRunner, RunConfig
from crucible6.env import VecEnv
from crucible6.gen import disc
from crucible6.learners.cam_variants import CamEnsDisAdapter

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("camv_pilot", HERE / "experiments" / "camv" / "camv_pilot.py")
CP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CP)
TINY = {"model": {"d": 32, "dh": 48, "layers": 1, "heads": 2, "dk": 16, "dv": 16, "mem_slots": 16, "skills": 4,
                  "ds": 8, "da": 16, "ens": 3}, "seg_len": 4, "threads": 2}


@pytest.fixture(scope="module")
def fam_pool():
    return disc.build_pool("A2-mixed", 3, "train")


def test_relevant_cells_are_the_declared_ones():
    m = CP.relevant_mask()
    g = {n: i for i, n in enumerate(CP.GROUP_NAMES)}
    for c in range(8):
        assert m[g["APPLY_HEAT"], c] == bool(c & 1) and m[g["GRASP"], c] == bool(c & 1)
        assert m[g["REACT"], c] == bool(c & 2) and m[g["RELEASE"], c] == bool(c & 2)
        for other in ("WAIT", "MOVE", "TURN", "EMIT"):
            assert not m[g[other], c]
    assert sorted(sum(CP.GROUPS.values(), [])) == list(range(22))


def _run(pool, recs, tmp_path, observer: bool):
    L = CamEnsDisAdapter(overrides=copy.deepcopy(TINY))
    L.initialize(pool.cfg, 0)
    env = VecEnv(pool.cfg, "jax", n_worlds=2, mode="intake", pool=pool, horizon=24,
                 step_observer=CP.ContextObserver(pool.cfg, recs) if observer else None)
    rid = f"camed-{observer}"
    sink = CP.ConcentrationSink(rid, tmp_path / rid, L) if observer else None
    (tmp_path / rid).mkdir(parents=True, exist_ok=True)
    rc = RunConfig(run_id=rid, out_dir=tmp_path / rid, max_transitions=160, budgets=(), rollout_steps=1,
                   keep_checkpoints=False, experiment_id="test/camv", world_id="test/a2", signal_mode="intake")
    ObjectRunner(L, env, rc, evaluator_stream=sink).run()
    return L, sink


def test_observer_is_invisible_to_the_learner_and_the_join_is_exact(fam_pool, tmp_path):
    pool, recs = fam_pool
    La, sink = _run(pool, recs, tmp_path, True)
    Lb, _ = _run(pool, recs, tmp_path, False)
    assert La.save_checkpoint() == Lb.save_checkpoint()            # learning identical with and without it
    n = sink.acc["n"].sum()
    assert n == La.counters["observed_transitions"] == La._inorm["count"]
    np.testing.assert_allclose(sink.acc["r"].sum(), 0.0, atol=n * 5)  # bounded by the clip
    assert sink.acc["rpos"].sum() >= max(sink.acc["r"].sum(), 0.0)
    c = CP.concentration_of({k: v.tolist() for k, v in sink.acc.items()}, [0])
    assert 0.0 <= c["relevant_decision_share"] <= 1.0 and abs(sum(c["group_share"].values()) - 1.0) < 1e-9
