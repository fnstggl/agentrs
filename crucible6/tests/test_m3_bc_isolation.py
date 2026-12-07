"""M3 (B)(i) behaviour-cloning diagnostic: isolation from registered paths (lead D6-58, Track D rule).

* m3_pilot's registered entry points refuse the diagnostic-only flag --diagnostic-privileged (train and eval).
* m3_pilot's registered loaders refuse runs labelled diagnostic-only: learner_from_meta, evaluate_run (and hence
  m3_l3_score), and train --continue-finished (no warm start; formerly --resume).
* A clone checkpoint never loads into a registered PopLearner: its header is marked "diagnostic_clone".
* (i-b)'s privileged inputs, and the (i-b) clone itself, need the explicit flag even inside the diagnostic script.
* The frozen reading (EL_M3_pilots.md section 13) maps its inputs to the declared categories.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import m3_bc_diagnostic as BC  # noqa: E402
import m3_families as MF  # noqa: E402
import m3_pilot as MP  # noqa: E402

DIAG_META = {"diagnostic_only": True, "label": BC.LABEL, "clone": "ib", "privileged_inputs": True,
             "family": BC.FAMILY, "level": BC.LEVEL, "arm": "nochannel", "seed": 0, "planned_updates": 1}


def _diag_run(tmp_path, meta=DIAG_META):
    run = tmp_path / "diag"
    run.mkdir()
    (run / "meta.json").write_text(json.dumps(meta))
    return run


@pytest.mark.parametrize("argv", [
    ["train", "--family", BC.FAMILY, "--level", BC.LEVEL, "--arm", "nochannel", "--updates", "1", "--out", "x",
     "--diagnostic-privileged"],
    ["eval", "--run", "x", "--diagnostic-privileged=1"]])
def test_registered_entry_points_refuse_the_diagnostic_flag(argv):
    with pytest.raises(SystemExit, match="diagnostic-only flag"):
        MP.main(argv)


@pytest.mark.parametrize("meta", [DIAG_META, dict(DIAG_META, clone="ia", privileged_inputs=False),
                                  {"privileged_inputs": True, "arm": "nochannel", "seed": 0, "planned_updates": 1}])
def test_registered_loaders_refuse_diagnostic_runs(tmp_path, meta):
    with pytest.raises(MP.RefusedDiagnostic):
        MP.learner_from_meta(None, meta)
    run = _diag_run(tmp_path, meta)
    with pytest.raises(MP.RefusedDiagnostic):
        MP.evaluate_run(run, "final")
    with pytest.raises(MP.RefusedDiagnostic):                     # no warm start from a clone
        MP.main(["train", "--family", BC.FAMILY, "--level", BC.LEVEL, "--arm", "nochannel", "--updates", "1",
                 "--out", str(tmp_path / "out"), "--continue-finished", str(run)])


def test_the_diagnostic_script_writes_refused_metadata(tmp_path):
    m = BC._meta(tmp_path / "clone_ia", "ia")
    assert m["diagnostic_only"] and m["label"] == "diagnostic, not Track A evidence"
    with pytest.raises(MP.RefusedDiagnostic):
        MP.refuse_diagnostic(json.loads((tmp_path / "clone_ia" / "meta.json").read_text()), "test")


def test_privileged_inputs_need_the_explicit_flag(tmp_path):
    with pytest.raises(BC.DiagnosticFlagRequired):
        BC.privileged_features(None, None)
    with pytest.raises(BC.DiagnosticFlagRequired):
        BC.clone_learner(None, "ib", 9)
    for cmd in (["train", "--clone", "ib", "--body", "0", "--out", str(tmp_path)],
                ["evaluate", "--clone", "ib", "--run", str(tmp_path)]):
        with pytest.raises(BC.DiagnosticFlagRequired):
            BC.main(cmd)


def test_a_clone_checkpoint_never_loads_into_a_registered_learner():
    cfg = MF.pilot_cfg(BC.FAMILY, BC.LEVEL)
    reg = MP.learner(cfg, "nochannel", BC.SEED, 1)
    for clone, kw in (("ia", {}), ("ib", {"diagnostic_privileged": True})):
        PL = BC.clone_learner(cfg, clone, 9, **kw)
        assert PL.header()["diagnostic_clone"]["label"] == BC.LABEL
        blob = PL.save(PL.init())
        with pytest.raises(ValueError, match="header does not match"):
            reg.load(blob)
    assert "diagnostic_clone" not in reg.header()


def test_frozen_reading():
    """Section 13 as amended by D6-60 and its addendum: the both-low branch reads the NAVIGATION-class accuracy; a
    navigation majority baseline >= 0.6 blocks REPRESENTATION only (COVARIATE SHIFT stays readable)."""
    r = BC.reading
    assert r(300, 0, 0.1, 0.3)["reading"] == "RL"
    assert r(40, 300, 0.9, 0.3)["reading"] == "INFORMATION"
    assert r(40, 40, 0.5, 0.4)["reading"] == "REPRESENTATION"
    assert r(40, 40, 0.85, 0.4)["reading"] == "COVARIATE_SHIFT"
    assert r(40, 40, 0.7, 0.4)["reading"] == "INCONCLUSIVE"
    assert r(40, 40, 0.5, 0.6)["reading"] == "INCONCLUSIVE"            # REPRESENTATION unreachable (baseline >= 0.6)
    assert r(40, 40, 0.7, 0.602)["reading"] == "INCONCLUSIVE"
    assert r(40, 40, 0.85, 0.65)["reading"] == "COVARIATE_SHIFT"       # D6-60 addendum: still readable
    assert r(40, 40, 0.8, 0.602)["reading"] == "COVARIATE_SHIFT"
    assert r(100, 300, 0.9, 0.3)["reading"] == "INCONCLUSIVE"
    assert r(40, 100, 0.9, 0.3)["reading"] == "INCONCLUSIVE"
    assert r(255, 0, 0, 0.9)["reading"] == "RL" and r(51, 51, 0.59, 0.59)["reading"] == "REPRESENTATION"
    assert sorted(BC.NAV_IDS) == sorted([BC_schema.A_MOVE, BC_schema.A_TURN_L, BC_schema.A_TURN_R])


from crucible6 import schema as BC_schema  # noqa: E402
