"""Observatory R1 round 2: evidence classes from the records, the separate ENGINEERING EVIDENCE grouping (WS-CL
continual streams, WS-PERSIST Universe epochs), labelled roots and the G15 Universe view. Fixture data only."""
from __future__ import annotations

import json

from crucible6.telemetry import RunRecordWriter
from crucible6.visualization import engineering as ENG
from crucible6.visualization import evidence as EV
from crucible6.visualization import figures as G
from crucible6.visualization import report as R
from crucible6.visualization.dataset import collect
from crucible6.visualization.figspec import STATUS_ENGINEERING, STATUS_NOT_MEASURED, STATUS_ZERO
from obs_fixtures import run_start, snapshot, write_fixture_run

GEN = "2026-12-09T03:00:00+00:00"


def _run(path, run_id, exp, condition="continual", phase="development", dp=False, extra=None, evals=(), end=True):
    w = RunRecordWriter(path, run_id, durable=False)
    f = run_start(experiment_id=exp, condition=condition, version=2, phase=phase)
    f["discovery_protocol"] = dp
    if extra:
        f["run_config"]["extra"] = extra
    w.write("run_start", **f)
    for i, ev in enumerate(evals, 1):
        w.write("evaluation", evaluation_transitions=10, at_agent_environment_transitions=1000 * i, **ev,
                **snapshot(1000 * i, i))
    if end:
        w.write("run_end", termination_reason="budget", **snapshot(1000 * max(1, len(evals)), 1))
    w.close()


def _epochs(path, n=40):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for e in range(n):
            f.write(json.dumps({"format": "crucible6.universe.epoch/1", "epoch": e, "end_tick": 1024 * (e + 1),
                                "condition": "plain_persistent", "universe": "u1",
                                "artifacts": {"live": 10 + e}, "inscriptions": {"record_cells": 5, "marked_cells": 50 - e},
                                "reactions": {"spontaneous": 100, "agent_catalysed": e % 3, "bond_units_made": 1,
                                              "excitation_firings": 2},
                                "population": {"births": 3, "deaths": 3, "alive_mean": 5.0},
                                "resources": {"agent_energy_total": 800, "heat_total": 3000,
                                              "matter_cells": [1, 2, e]}}) + "\n")
        f.write('{"epoch": 99, "end_tick"')                                    # torn last line: ignored


def test_evidence_class_comes_from_records(tmp_path):
    cases = [("PERSIST-DEMO-20261208", "development", False, None, EV.ENGINEERING),
             ("c6-cl-demo-1", "development", False, None, EV.ENGINEERING),
             ("c6-phase2-dev-pilot-1", "development", True, None, EV.DISCOVERY),
             ("throughput", "development", False, None, EV.DEVELOPMENT),
             ("some-exp", "test", False, None, EV.DEVELOPMENT),
             ("demonstration-x", "development", True, None, EV.DISCOVERY),          # "demonstration" is no demo token
             ("plain", "development", True, {"evidence_class": "engineering"}, EV.ENGINEERING),
             ("plain2", "development", False, {"label": "ENGINEERING EVIDENCE (mechanics only)"}, EV.ENGINEERING)]
    for i, (exp, phase, dp, extra, want) in enumerate(cases):
        _run(tmp_path / f"r{i}" / "run_record.jsonl", f"r{i}", exp, phase=phase, dp=dp, extra=extra)
    D = collect(telemetry_roots=[tmp_path], include_historical=False, generated_at=GEN, source_commit="0" * 40)
    got = {r.run_id: r.evidence_class for r in D.runs + D.engineering.runs}
    assert got == {f"r{i}": c[-1] for i, c in enumerate(cases)}
    assert all(r.evidence_reason for r in D.engineering.runs)


def test_engineering_never_mixes_into_main_and_feeds_g03_g04_g06_g07_g15(tmp_path):
    exp, cl, persist = tmp_path / "exp", tmp_path / "cl", tmp_path / "persist"
    write_fixture_run(exp / "phase2" / "runs" / "ppo-s0" / "run_record.jsonl", run_id="ppo-s0",
                      experiment_id="c6-phase2-dev-pilot-1")
    for cond in ("continual", "fresh"):
        evals = [{"kind": "retention", "capability_id": "A-intake",
                  "metrics": {"competence": 0.5 / i, "acquired": True}} for i in (1, 2, 3)]
        evals.append({"kind": "transfer", "capability_id": "A-intake", "condition": cond,
                      "metrics": {"acquisition_transitions": 100000, "censored": True}})
        _run(cl / "demo-1" / "s-r0" / f"{cond}-s0" / "run_record.jsonl", f"s-r0-{cond}-s0", "c6-cl-demo-1",
             condition=cond, evals=evals)
    _run(cl / "demo-1" / "analysis" / "run_record.jsonl", "c6-cl-demo-1-transfer-summary", "c6-cl-demo-1",
         condition="summary", evals=[{"kind": "transfer", "capability_id": "A-intake", "condition": "continual",
                                      "metrics": {"forward_transfer": {
                                          "estimable": False, "estimate": None, "reference_condition": "fresh",
                                          "reason": "every unit of both conditions is censored"}}}])
    reg = cl / "demo-1" / "s-r0" / "d3" / "p1" / "registry" / "candidates.jsonl"
    reg.parent.mkdir(parents=True)
    reg.write_text(json.dumps({"discovery_id": "c1", "learner_id": "s-r0/continual/ppo", "discovery_level": "D3",
                               "verification_status": "pending", "extension": {"record_type": "candidate"}}) + "\n")
    _run(persist / "demo" / "telemetry" / "run_record.jsonl", "persist-u1", "PERSIST-DEMO-20261208",
         condition="plain_persistent")
    _epochs(persist / "demo" / "telemetry" / "universe_epochs.jsonl")
    roots = [f"phase2={exp}", f"continual={cl}", f"persist={persist}"]
    D = collect(telemetry_roots=roots, registry_roots=roots, include_historical=False, generated_at=GEN,
                source_commit="0" * 40)
    assert [r.run_id for r in D.runs] == ["ppo-s0"] and D.runs[0].root_kind == "phase2"
    assert D.open_candidates == [] and D.universes == []                         # nothing engineering in main
    E = D.engineering
    assert {r.root_kind for r in E.runs} == {"continual", "persist"} and len(E.open_candidates) == 1
    assert len(E.universes) == 1 and E.universes[0]["epochs"] == 40 and E.universes[0]["torn"]
    figs = G.build_all(D)
    for gid in ("G03", "G06", "G07"):                                           # main stays NOT MEASURED
        assert next(f for f in figs if f.gid == gid).status == STATUS_NOT_MEASURED
    eng = {f.gid: f for f in ENG.build_engineering(E)}
    assert set(eng) == {"ENG-G03", "ENG-G04", "ENG-G06", "ENG-G07", "ENG-G15"}
    for gid in ("ENG-G03", "ENG-G06", "ENG-G07", "ENG-G15"):
        assert eng[gid].status == STATUS_ENGINEERING and "ENGINEERING EVIDENCE" in eng[gid].title
        assert any("experiment_id c6-cl-demo-1 marks a demo" in n for n in eng[gid].notes)
    g04 = eng["ENG-G04"]
    assert any(p.status == STATUS_NOT_MEASURED and "every unit of both conditions is censored" in (p.message or "")
               for p in g04.panels)
    g15 = eng["ENG-G15"]
    assert g15.panels[0].status == STATUS_ZERO                                   # 0 verified unless the registry says
    rows = {r["series"]: r for r in g15.rows if "series" in r}
    assert rows["live_artifacts"]["trend"] == "grows" and rows["marked_cells"]["trend"] == "regresses"
    assert rows["record_cells"]["trend"] == "saturates" and rows["matter_cells_total"]["last"] == 42
    out = tmp_path / "reports"
    R.generate(out, D, plotly=False)
    m = json.loads((out / "latest" / "metrics.json").read_text())
    assert m["headline"]["runs_with_run_records"] == 1 and m["headline"]["unverified_candidates"] == 0
    assert m["engineering"]["experiments"] == ["PERSIST-DEMO-20261208", "c6-cl-demo-1"]
    assert m["engineering"]["unverified_candidates"] == 1
    page = (out / "latest" / "index.html").read_text()
    assert "Engineering evidence" in page and "ENG-G15" in page
    assert (out / "latest" / "figures" / "engineering_open_ended_progress.png").is_file()
    assert (out / "latest" / "engineering_retention_matrix.csv").is_file()
    assert R.verify_manifest(out / "latest") == []


def test_labelled_roots_parse_and_quarter_trend(tmp_path):
    assert EV.parse_root("persist=/x/persist") == ("persist", __import__("pathlib").Path("/x/persist"))
    assert EV.parse_root("/x/plain")[0] is None
    assert G.quarter_trend([1] * 8) == ("saturates", 0.0)
    assert G.quarter_trend([1, 2, 3])[0] == "insufficient data"
    assert G.quarter_trend(list(range(8, 0, -1)))[0] == "regresses"
