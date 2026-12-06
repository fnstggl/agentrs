"""E6/v2 machinery: skeleton novelty bookkeeping, nontriviality on realistic fields, refusal without CD's gen
integration. Uses inject mode (conditions drawn by law.generate and applied through ref.conditions) until the
integration lands; then the same calls run on gen-drawn rx_cond."""
import numpy as np
import pytest

from crucible6 import law
from crucible6.evalx import proc_e6v2 as E
from crucible6.evalx.common import Context


def test_world_task_records_valid_conditions_and_nontriviality():
    ok, _ = E.integration_available()
    ref = [E.world_task({"set": "REF", "seed": 9_990_200 + i, "inject": not ok}) for i in range(3)]
    vocab = sorted({f for w in ref for f in w["fp"]["skeleton"]})
    r = E.world_task({"set": "OOD-LAW", "seed": 9_990_100, "inject": not ok, "vocab": vocab})
    assert r["rx_cond_rows"] == r["R"] > 0 and all(r["valid"]) and all(r["non_empty"])
    assert r["budget"]["size_max"] == 16 and set(r["fp"]) == set(law.LEVELS)
    nt = r["nontrivial"]
    assert len(nt["constancy"]) == r["R"] and set(nt["constancy"]) <= {"non_constant", "always_true", "always_false"}
    assert nt["samples"] == E.NONTRIV_TICKS // E.SAMPLE_EVERY
    # D5: the isolated counterfactual empties exactly the unseen-skeleton conditions
    unseen = [i for i, f in enumerate(r["fp"]["skeleton"]) if f not in set(vocab)]
    assert nt.get("isolated", []) == unseen
    if unseen:
        assert len(nt["firing_changed_isolated"]) == r["R"]


def test_ref_set_has_no_nontriviality_runs_and_seeds_are_disjoint():
    ok, _ = E.integration_available()
    r = E.world_task({"set": "REF", "seed": 9_990_101, "inject": not ok})
    assert "nontrivial" not in r
    bases = sorted(b for b, *_ in E.SETS.values())
    assert all(b2 - b1 >= 100_000 for b1, b2 in zip(bases, bases[1:]))
    assert min(bases) >= 7_000_000 and max(bases) + 1000 + E.PILOT_SEED_SHIFT >= 9_750_000


def test_evidence_run_refuses_inject_mode(tmp_path):
    ok, why = E.integration_available()
    if ok:
        pytest.skip("CD's integration is present")
    with pytest.raises(RuntimeError, match="integration"):
        E.run(Context(raw_dir=tmp_path, procs=1, pilot=False, scale="full"))
    assert isinstance(why, str) and why
