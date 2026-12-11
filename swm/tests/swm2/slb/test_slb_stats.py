"""Statistics path for v1-v2 comparisons (pure): ``slb_stats_v2`` reproduces ``scripts/slb_stats.py`` on v1 rows,
and v2-layout runs (``results/p2_slb``) pair with v1 runs (stand-ins = copies of v1 SWM rows, so the expected
results are known exactly)."""
from __future__ import annotations

import importlib.util
import sys

import pytest
from slbfix import TRACK

HERE = TRACK / "experiments" / "p2" / "slb"
V1_SLB = TRACK / "results" / "slb"


def _load(name):
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CASES = {"banking_l1": ("slb_b1eq_", "slb_b1eq_swm_s"), "banking_l2": ("slb_b2eq_", "slb_b2eq_swm_s")}


@pytest.mark.parametrize("scenario", sorted(CASES))
def test_v2_runs_pair_with_v1_runs(tmp_path, scenario):
    only, src = CASES[scenario]
    if not any(V1_SLB.glob(src + "*")):
        pytest.skip("v1 equal-budget runs not on disk")
    V = _load("slb_stats_v2")
    D = _load("dryrun_stats")
    root = tmp_path / "p2_slb"
    root.mkdir()
    made = D.make_standins(root, scenario, src)
    v1_groups = V.S.load_runs(scenario, "ds-flash", False, only)
    v1_only = V.compare(scenario, "ds-flash", ["swm:notes_consolidated"], only=[only], roots=(V1_SLB,))
    assert v1_only["groups"] == {k: len(v) for k, v in v1_groups.items()}
    ref = V.S.paired(v1_groups["swm"], v1_groups["notes_consolidated"], "hidden")
    assert v1_only["pairs"]["swm:notes_consolidated"]["hidden"] == ref
    both = V.compare(scenario, "ds-flash", ["swm2:notes_consolidated", "swm2:swm"], only=[only, "p2_slb_dry_"],
                     roots=(V1_SLB, root))
    assert both["groups"]["swm2"] == len(made) == 3
    assert not any("ignored" in r for r in both["runs"])  # pilot, partial-window and fake runs are dropped
    got = both["pairs"]["swm2:notes_consolidated"]["hidden"]
    assert {k: v for k, v in got.items() if k != "runs_a"} == {k: v for k, v in ref.items() if k != "runs_a"}
    assert both["pairs"]["swm2:swm"]["hidden"]["diff"] == 0.0
    if scenario == "banking_l1":  # REPORT §4.1b, 3 + 3 runs
        assert (got["diff"], got["ci95"]) == (10.7, [3.6, 17.9])
