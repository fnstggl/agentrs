"""Registry helper: validation per the registry rules, append-only results, criteria never edited."""
import copy
import json
from pathlib import Path

import pytest

from crucible6.evalx import registry as R

REG = Path(__file__).resolve().parents[1] / "docs" / "EXPERIMENT_REGISTRY.json"
PROPOSALS = Path(__file__).resolve().parents[1] / "evidence" / "REGISTRY_PROPOSALS.json"


def _result(**kw):
    r = {"commit": "a" * 40, "config": {"x": 1}, "dependency_versions": {"numpy": "2"}, "hardware": {"cpu": "x"},
         "raw": {"dir": "/workspace/crucible6-runs/x", "sha256sums_sha256": "b" * 64}, "outputs": {"m": 1.0},
         "wall_s": 12.5, "failures": [], "reproduction": "python -m something"}
    r.update(kw)
    return r


def _engineering_entry(eid="E2-ref-invariants-v1"):
    return {"id": eid, "acceptance": "E2", "kind": "engineering", "hypothesis": "h", "metrics": {"violations": "n"},
            "thresholds": "zero violations", "seeds": {"world_seeds": {"rule": "2_000_000 + i"}},
            "controls": {"negative": "fault injection"}, "budget": {"ticks": 1}, "procedure": "accept E2",
            "procedure_version": "E2/v1"}


def test_existing_registry_is_valid():
    reg = R.load(REG)
    rep = R.validate_registry(reg)
    assert rep["ok"], rep
    l1 = next(e for e in reg["experiments"] if e["id"] == "L1-A-ppo_rnn-viability-v1")
    assert R.entry_kind(l1) == "learning" and R.validate_entry(l1) == []


def test_validation_catches_missing_fields_and_overlap():
    reg = R.load(REG)
    l1 = copy.deepcopy(reg["experiments"][0])
    for f in ("hypothesis", "controls", "budget"):
        bad = copy.deepcopy(l1)
        del bad[f]
        assert any(f in p for p in R.validate_entry(bad))
    bad = copy.deepcopy(l1)
    bad["seeds"]["train_world_seeds"] = [1, 2, 3]
    bad["seeds"]["sealed_eval_world_seeds"] = {"seeds": [3, 4], "sha256_commitment": "x"}
    assert any("overlap" in p for p in R.validate_entry(bad))
    bad = copy.deepcopy(l1)
    bad["track"] = "Z"
    assert any("track" in p for p in R.validate_entry(bad))
    e = _engineering_entry()
    assert R.validate_entry(e) == []
    del e["procedure_version"]
    assert any("procedure_version" in p for p in R.validate_entry(e))


def test_append_results_only_touches_results(tmp_path):
    p = tmp_path / "reg.json"
    reg = R.load(REG)
    reg["experiments"].append(_engineering_entry())
    p.write_text(R.dumps(reg))
    before = json.loads(p.read_text())
    fp = R.criteria_fingerprint(before["experiments"][-1])
    rec = R.append_results(p, "E2-ref-invariants-v1", _result(), expected_criteria_sha=fp)
    assert rec["criteria_sha256"] == fp
    after = json.loads(p.read_text())
    assert after["experiments"][0] == before["experiments"][0]            # the L1 entry untouched
    e = after["experiments"][-1]
    assert len(e["results"]) == 1 and R.criteria_fingerprint(e) == fp
    assert {k: v for k, v in e.items() if k != "results"} == before["experiments"][-1]
    R.append_results(p, "E2-ref-invariants-v1", _result(commit="c" * 40), status="RESULTS APPENDED")
    e2 = json.loads(p.read_text())["experiments"][-1]
    assert [r["commit"] for r in e2["results"]] == ["a" * 40, "c" * 40] and e2["status"] == "RESULTS APPENDED"
    assert p.read_text().endswith("\n") and p.read_text() == R.dumps(json.loads(p.read_text()))


def test_append_refuses_criteria_edits_and_bad_results(tmp_path):
    p = tmp_path / "reg.json"
    reg = R.load(REG)
    reg["experiments"].append(_engineering_entry())
    p.write_text(R.dumps(reg))
    text = p.read_text()
    with pytest.raises(R.RegistryError, match="criteria fields"):
        R.append_results(p, "E2-ref-invariants-v1", _result(thresholds="relaxed"))
    with pytest.raises(R.RegistryError, match="criteria fields"):
        R.append_results(p, "E2-ref-invariants-v1", _result(metrics={"redefined": 1}))
    with pytest.raises(R.RegistryError, match="missing"):
        bad = _result()
        del bad["commit"]
        R.append_results(p, "E2-ref-invariants-v1", bad)
    with pytest.raises(R.RegistryError, match="changed since"):
        R.append_results(p, "E2-ref-invariants-v1", _result(), expected_criteria_sha="0" * 64)
    with pytest.raises(R.RegistryError, match="no registered experiment"):
        R.append_results(p, "NOPE", _result())
    with pytest.raises(R.RegistryError, match="sha256sums"):
        R.append_results(p, "E2-ref-invariants-v1", _result(raw={"dir": "/x"}))
    assert p.read_text() == text                                          # nothing written on refusal


def test_criteria_change_needs_a_new_entry(tmp_path):
    p = tmp_path / "reg.json"
    reg = R.load(REG)
    reg["experiments"].append(_engineering_entry())
    p.write_text(R.dumps(reg))
    R.append_results(p, "E2-ref-invariants-v1", _result())
    new = _engineering_entry()
    new["thresholds"] = "at most one violation"
    with pytest.raises(R.RegistryError, match="new id"):
        R.register_superseding(p, new, supersedes="E2-ref-invariants-v1")
    new["id"] = "E2-ref-invariants-v2"
    e = R.register_superseding(p, new, supersedes="E2-ref-invariants-v1")
    reg2 = json.loads(p.read_text())
    assert e["supersedes"] == "E2-ref-invariants-v1"
    old = next(x for x in reg2["experiments"] if x["id"] == "E2-ref-invariants-v1")
    assert old["thresholds"] == "zero violations" and len(old["results"]) == 1
    assert R.validate_registry(reg2)["ok"]


def test_proposed_engineering_entries_are_valid():
    if not PROPOSALS.exists():
        pytest.skip("no proposals file")
    props = json.loads(PROPOSALS.read_text())
    for e in props["experiments"]:
        assert R.entry_kind(e) == "engineering"
        assert R.validate_entry(e) == [], (e["id"], R.validate_entry(e))
