"""Observatory R1 additions: supplementary figures S01-S05, architecture coverage (NOT MEASURED for untested
architectures), matched-budget comparisons, the honest completed-budget caption, and the discovery evidence / replay
pages built from WS-DX registry records and evaluator-side trajectory records. Fixture data only (never evidence)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from crucible6.telemetry import RunRecordWriter
from crucible6.visualization import discovery_replay as DR
from crucible6.visualization import extra_figures as X
from crucible6.visualization import figures as G
from crucible6.visualization import report as R
from crucible6.visualization.dataset import collect
from crucible6.visualization.figspec import (STATUS_IN_PROGRESS, STATUS_MEASURED, STATUS_NOT_MEASURED,
                                             STATUS_ZERO)
from obs_fixtures import run_start, snapshot, write_fixture_run

GEN = "2026-12-08T12:00:00+00:00"


def _fig(figs, gid):
    return next(f for f in figs if f.gid == gid)


def _collect(tmp_path, **kw):
    return collect(telemetry_roots=[tmp_path / "tel"], include_historical=False, generated_at=GEN,
                   source_commit="0" * 40, **kw)


def test_supplementary_empty_state_is_not_measured(tmp_path):
    D = collect(include_historical=False, generated_at=GEN, source_commit="0" * 40)
    figs = X.build_supplementary(D)
    assert [f.gid for f in figs] == ["S01", "S02", "S03", "S04", "S05"]
    for f in figs:
        assert f.status in (STATUS_NOT_MEASURED, STATUS_ZERO)
        assert all(p.empty for p in f.panels)


def test_supplementary_from_records(tmp_path):
    root = tmp_path / "tel"
    for seed in (0, 1):
        w = RunRecordWriter(root / f"p{seed}" / "run_record.jsonl", f"p{seed}", durable=False)
        w.write("run_start", **run_start(seed=seed, budget=4000, version=2))
        for i in range(1, 5):
            n = 1000 * i
            snap = snapshot(n, i, seed)
            w.write("progress", training_metrics={"pg_loss": 0.1 / i, "v_loss": 1.0 / i, "entropy": 2.0,
                                                  "update_norm": 0.01 * i, "loss": float("nan") if i == 2 else 1.0},
                    **snap)
            w.write("checkpoint", agent_environment_transitions=n, checkpoint_sha256=None, parameter_count=1000 + i,
                    **snap)
            w.write("evaluation", evaluation_transitions=10, metrics={"ep_return": float(i + seed)},
                    at_agent_environment_transitions=n, targets=[n], kind="competence", **snap)
        w.write("run_end", termination_reason="budget", steady_active_transitions_per_s=123.0, **snap)
        w.close()
    D = _collect(tmp_path)
    figs = {f.gid: f for f in X.build_supplementary(D)}
    assert figs["S01"].status == STATUS_MEASURED
    rates = [r for r in figs["S01"].rows if r["counter"] == "agent_environment_transitions"]
    assert rates and all(r["per_second"] == 100.0 for r in rates)                 # 1000 transitions / 10 s
    steady = [r for r in figs["S01"].rows if r["counter"] == "steady_active_transitions_per_s"]
    assert [r["per_second"] for r in steady] == [123.0, 123.0]
    s02 = figs["S02"]
    assert s02.status == STATUS_MEASURED and {"pg_loss", "v_loss", "entropy", "loss"} <= {r["metric"] for r in s02.rows}
    assert any("non-finite" in p.title for p in s02.panels)                        # the NaN loss is a gap, flagged
    assert None in [r["value"] for r in s02.rows if r["metric"] == "loss"]
    s03 = figs["S03"]
    assert any(r.get("metric") == "update_norm" for r in s03.rows)
    assert any(p.title.startswith("Model size") and not p.empty for p in s03.panels)
    s04 = figs["S04"]                                                             # discovery protocol, 0 discoveries
    disc = [p for p in s04.panels if "first verified discovery" in p.title]
    assert disc and disc[0].status == STATUS_ZERO and disc[0].empty
    fin = [r for r in s04.rows if r["kind"].startswith("final_ep_return_vs_CPU")]
    assert sorted(r["pareto"] for r in fin) == [True, True]          # seed 1 costs 1 CPU-s more and scores higher
    assert X.pareto_mask([1, 2, 2, 3], [1, 3, 2, 3], maximise_y=True) == [True, True, False, False]
    assert X.pareto_mask([1, 2], [5, 4], maximise_y=False) == [True, True]
    s05 = figs["S05"]
    assert s05.status == STATUS_ZERO and s05.rows and all(r["per_million_params"] == 0 for r in s05.rows)
    for f in figs.values():
        from crucible6.visualization.figspec import render_plotly, render_static
        assert render_static(f)["png"][:4] == b"\x89PNG"
        render_plotly(f, f"p-{f.gid}")


def test_supplementary_without_update_norms_is_not_measured(tmp_path):
    write_fixture_run(tmp_path / "tel" / "a" / "run_record.jsonl", run_id="a")
    D = _collect(tmp_path)
    s03 = _fig(X.build_supplementary(D), "S03")
    p = next(p for p in s03.panels if p.title.startswith("Parameter-update"))
    assert p.status == STATUS_NOT_MEASURED and p.empty


def test_coverage_untested_architectures_and_completed_budget(tmp_path):
    write_fixture_run(tmp_path / "tel" / "a" / "run_record.jsonl", run_id="a", seed=0, n_ckpt=4)
    write_fixture_run(tmp_path / "tel" / "b" / "run_record.jsonl", run_id="b", seed=1, n_ckpt=2, end=False)
    write_fixture_run(tmp_path / "tel" / "c" / "run_record.jsonl", run_id="c", seed=0, learner="random",
                      condition="random", n_ckpt=4)
    D = _collect(tmp_path)
    cov = G.coverage(D)
    ppo = next(c for c in cov if c["family"] == "ppo_rnn")
    assert ppo["runs"] == 2 and ppo["completed_min"] == 2000 and ppo["completed_max"] == 4000
    assert ppo["in_progress"] == 1 and "IN PROGRESS" in ppo["status"] and ppo["planned_budget"] == "4,000"
    untested = {c["family"] for c in cov if not c["measured"]}
    assert {"cam", "curiosity", "world_model", "dreamer"} <= untested and "random" not in untested
    assert all(c["status"].startswith("NOT MEASURED") for c in cov if not c["measured"])
    figs = G.build_all(D)
    g09 = _fig(figs, "G09")
    assert g09.status == STATUS_IN_PROGRESS
    assert any(p.status == STATUS_NOT_MEASURED and "cam (CAM)" in (p.message or "") for p in g09.panels)
    assert not any("CAM has not yet been run" in n for n in g09.notes)          # no hard-coded claims
    assert "completed 2,000-4,000 transitions (1 COMPLETED, 1 IN PROGRESS)" in g09.caption["budgets"]
    bars = [p for p in g09.panels if not p.empty]
    assert bars and "IN PROGRESS: 1 of 3 runs running" in bars[0].title
    out = tmp_path / "reports"
    R.generate(out, D, plotly=False)
    cov_csv = (out / "latest" / "architecture_coverage.csv").read_text()
    assert "NOT MEASURED (no run record)" in cov_csv
    page = (out / "latest" / "index.html").read_text()
    assert "Architecture coverage" in page and "gf-condition" in page and "gf-budget" in page
    assert "data-run='b'" in page


def test_matched_budget_uses_common_target(tmp_path):
    root = tmp_path / "tel"
    for rid, learner, targets in (("a", "ppo_rnn", (1000, 3000, 10000)), ("b", "random", (1000, 3000))):
        w = RunRecordWriter(root / rid / "run_record.jsonl", rid, durable=False)
        w.write("run_start", **run_start(learner=learner, condition=learner))
        for i, t in enumerate(targets, 1):
            snap = snapshot(t, i)
            w.write("evaluation", evaluation_transitions=10, metrics={"ep_return": float(t)},
                    at_agent_environment_transitions=t, targets=[t], kind="competence", **snap)
        w.write("run_end", termination_reason="budget", **snap)
        w.close()
    D = _collect(tmp_path)
    g09 = _fig(G.build_all(D), "G09")
    rows = [r for r in g09.rows if r.get("metric") == "ep_return"]
    assert {r["matched_budget"] for r in rows} == {3000} and {r["mean"] for r in rows} == {3000.0}


def _trajectory(d: Path, run_id: str, checkpoint: dict, source="evaluation", ws_hash="w" * 64, T=30, B=2, A=2):
    from crucible6.config import WorldConfig
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    arrays = {"rec/actions": rng.integers(0, 5, (T, B, A)), "rec/valid": np.ones((T, B, A), np.int8),
              "rec/ok": np.ones((T, B, A), np.int8), "rec/credited": np.zeros((T, B, A)),
              "rec/r_star": -np.ones((T, B, A), np.int32), "rec/react_tried": np.zeros((T, B, A), np.int8),
              "rec/denergy": np.zeros((T, B, A)), "rec/energy": np.ones((T, B, A)),
              "rec/pos": rng.integers(0, 32, (T, B, A, 2)), "rec/dir": np.zeros((T, B, A), np.int8),
              "rec/carry_units": np.zeros((T, B, A), np.int32), "rec/obs_proj": np.zeros((T, B, A, 2)),
              "world/rx_cell": np.zeros((T, B, 3), np.int32), "world/rx_agent": np.zeros((T, B, 3), np.int32)}
    np.savez_compressed(d / "trajectory.npz", **arrays)
    (d / "header.json").write_text(json.dumps({
        "schema": DR.TRAJ_SCHEMA, "run_id": run_id, "learner_id": run_id, "checkpoint": checkpoint, "source": source,
        "exact_transitions": False, "cfg": json.loads(WorldConfig().to_json()), "aliases": ["wa", "wb"],
        "world_set": {"provenance": "fixture", "content_sha256": ws_hash}, "development": True, "T": T}))


def test_discovery_evidence_pages_failures_and_side_by_side(tmp_path):
    tel = tmp_path / "tel"
    write_fixture_run(tel / "r-ppo" / "run_record.jsonl", run_id="r-ppo", seed=0)
    write_fixture_run(tel / "r-cam" / "run_record.jsonl", run_id="r-cam", seed=0, learner="cam_baseline",
                      condition="cam")
    _trajectory(tel / "r-cam" / "traj" / "c2", "r-cam", {"id": "c2", "transitions": 2000})
    _trajectory(tel / "r-cam" / "traj" / "c3", "r-cam", {"id": "c3", "transitions": 3000})
    _trajectory(tel / "r-ppo" / "traj" / "c4", "r-ppo", {"id": "c4", "transitions": 4000})
    ev_file = tmp_path / "dx" / "evidence.json"
    ev_file.parent.mkdir(parents=True)
    ev_file.write_text("{}")
    rec = {"discovery_id": "fx-D2-1", "learner_id": "r-cam", "discovery_level": "D2", "mechanism_fingerprint": "m",
           "verification_status": "verified", "total_training_transitions": 3000, "parent_discovery_ids": [],
           "evidence_paths": [str(ev_file), str(tmp_path / "missing.npz")], "checkpoint_hash": "h",
           "verification_interval": {"after_transitions": 2000, "by_transitions": 3000},
           "extension": {"record_type": "verified", "development": True, "verification": {
               "verdict": "VERIFIED", "checks": {"reproducible": {"pass": True, "p": 0.001}}},
               "timeline": {"first_occurrence": {"run_id": "r-cam", "record_source": "evaluation",
                                                 "checkpoint": {"id": "c2", "transitions": 2000}, "world": "wb",
                                                 "tick": 12, "agent_slot": 1, "exact_transition": None},
                            "first_deliberate_reproduction": {"checkpoint": "c3", "after_transitions": 2000,
                                                              "by_transitions": 3000},
                            "first_independent_verification": {"run": "v1", "at": GEN}}}}
    reg = tmp_path / "dx" / "registry" / "verified.jsonl"
    reg.parent.mkdir(parents=True)
    reg.write_text(json.dumps(rec) + "\n")
    D = collect(telemetry_roots=[tel], registry_roots=[tmp_path / "dx" / "registry"], include_historical=False,
                generated_at=GEN, source_commit="0" * 40)
    assert len(D.verified_discoveries) == 1
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    out = tmp_path / "reports"
    R.generate(out, D, plotly=False)
    assert before == {p: p.read_bytes() for p in before}                            # read-only on inputs
    lat = out / "latest"
    page = (lat / "replays" / "discoveries" / "fx-D2-1.html").read_text()
    for anchor in ("id='observed'", "id='reproduction'", "id='verification'"):
        assert anchor in page
    assert "NOT FOUND" not in page.split("id='verification'")[0]                    # both trajectories were found
    assert "VERIFIED" in page and "MISSING" in page and "reproducible" in page
    data = json.loads(page.split("id='replay-data'>")[1].split("</script>")[0])
    assert data["obs"]["world"] == "wb" and data["obs"]["header"]["checkpoint"]["id"] == "c2"
    assert set(data["rep"]) >= {"actions", "energy", "pos", "action_names"}
    assert "reasoning" not in json.dumps(data) and "thought" not in json.dumps(data)
    idx = (lat / "index.html").read_text()
    assert "replays/discoveries/fx-D2-1.html#observed" in idx
    assert "replays/failures/failure-r-ppo.html" in idx                              # 0 verified, ended, DX run
    assert "compare-r-cam-vs-r-ppo.html" in idx                                     # same world set hash
    cmp_page = (lat / "replays" / "compare" / "compare-r-cam-vs-r-ppo.html").read_text()
    assert "data-items='a,b'" in cmp_page
    assert R.verify_manifest(lat) == []


def test_discovery_page_without_trajectories_says_not_found(tmp_path):
    rec = {"discovery_id": "x", "learner_id": "nobody", "discovery_level": "D1", "verification_status": "verified",
           "extension": {"timeline": {"first_occurrence": {"run_id": "nobody", "checkpoint": {"id": "c9"},
                                                           "tick": 3}}}}
    page, found = DR.discovery_page(rec, [])
    assert found == {"observed": False, "reproduction": False, "verification": False}
    assert page.count("NOT FOUND") >= 2 and "No per-check verifier outcome" in page


def _phase2_like(path, run_id, arm, targets, with_capability=False, end=True):
    """A record shaped like WS-EXP's Phase 2 pilot (nested evaluation metrics, per-world records '<set>|...')."""
    w = RunRecordWriter(path, run_id, durable=False)
    w.write("run_start", **run_start(condition=arm, learner={"cam": "cam_baseline", "ppo": "ppo_rnn"}.get(arm, arm),
                                     version=2, budget=max(targets)))
    for i, t in enumerate(targets, 1):
        snap = snapshot(t, i)
        cap = {"status": "UNAVAILABLE", "note": "needs predict_action_effect"}
        if with_capability:
            cap = {"status": "ok", "discrimination": 0.5 + 0.01 * i, "neg_mse": -2.0 + 0.1 * i,
                   "control_marginal": {"discrimination": 0.5, "neg_mse": -1.9}}
        metrics = {"headline": {"heldout": {"caused": 0.01 * i, "return": 0.1 * i, "survived": 0.0}},
                   "sets": {"heldout": {"overall": {"ep_len": 100.0 + i, "energy_end": 0.0, "react_ok": 0.1},
                                        "by_mtype": {"thermal": {"caused": 0.5}}, "n_worlds": 2}},
                   "capability_d1_d2": cap}
        w.write("evaluation", evaluation_transitions=10, metrics=metrics, at_agent_environment_transitions=t,
                targets=[t], kind="competence",
                per_world=[{"world_id": f"heldout|heldout/{j}", "metrics": {"caused": 0.01 * i + 0.001 * j}}
                           for j in range(2)], **snap)
    if end:
        w.write("run_end", termination_reason="budget", **snap)
    w.close()


def test_phase2_shaped_records_and_smoke_exclusion(tmp_path):
    exp = tmp_path / "exp"
    _phase2_like(exp / "phase2" / "runs" / "ppo-s0" / "run_record.jsonl", "ppo-s0", "ppo", (1000, 3000, 10000))
    _phase2_like(exp / "phase2" / "runs" / "cam-s0" / "run_record.jsonl", "cam-s0", "cam", (1000,),
                 with_capability=True, end=False)
    _phase2_like(exp / "smoke" / "phase2" / "runs" / "x-s0" / "run_record.jsonl", "x-s0", "ppo", (1000,))
    w = RunRecordWriter(exp / "phase2" / "runs" / "wm-s0" / "run_record.jsonl", "wm-s0", durable=False)
    w.write("run_start", **run_start(condition="wm", learner="world_model", version=2))   # no evaluation yet
    w.close()
    sreg = exp / "smoke" / "phase2" / "registry" / "candidates.jsonl"
    sreg.parent.mkdir(parents=True)
    sreg.write_text(json.dumps({"discovery_id": "s1", "learner_id": "x-s0", "discovery_level": "D1"}) + "\n")
    D = collect(telemetry_roots=[exp], registry_roots=[exp], include_historical=False, generated_at=GEN,
                source_commit="0" * 40)
    assert not D.candidates.present and D.candidates.excluded_paths == [str(sreg)] and D.open_candidates == []
    D.runs = [r for r in D.runs if r.run_id != "wm-s0"] + [r for r in D.runs if r.run_id == "wm-s0"]
    figs0 = G.build_all(D)
    assert any("world_model@v5 [wm]: no competence evaluation yet (1 run(s): IN PROGRESS, 0 transitions)" in n
               for n in _fig(figs0, "G09").notes)
    D.runs = [r for r in D.runs if r.run_id != "wm-s0"]
    assert sorted(r.run_id for r in D.runs) == ["cam-s0", "ppo-s0"]              # the smoke run is excluded
    assert [Path(p).parent.name for p in D.excluded_telemetry] == ["x-s0"]
    ev = D.runs[1].by_type("evaluation")[-1]
    assert ev["metrics"]["headline.heldout.caused"] == 0.03                      # nested metrics flattened
    figs = G.build_all(D)
    g09 = _fig(figs, "G09")
    rows = [r for r in g09.rows if r.get("metric") == "headline.heldout.caused"]
    assert {r["matched_budget"] for r in rows} == {1000}
    assert all("per-world records" in r["method"] for r in rows)                 # per_world mapped by set prefix
    assert any("LATEST evaluation (NOT experience-matched)" in p.title for p in g09.panels)
    g12 = _fig(figs, "G12")
    assert any(p.title.startswith("D1/D2 action-effect prediction: discrimination") and not p.empty
               for p in g12.panels)
    assert any("UNAVAILABLE (needs predict_action_effect)" in (p.message or "") for p in g12.panels)
    g14 = _fig(figs, "G14")
    assert any(p.title.startswith("Survival") and not p.empty for p in g14.panels)
    assert not any("by_mtype" in m for m in G.primary_metrics([ev], 10))
    out = tmp_path / "reports"
    R.generate(out, D, plotly=False)
    page = (out / "latest" / "index.html").read_text()
    assert "x-s0" in page and "excluded from this report" in page                # listed as excluded, not as a run
    m = json.loads((out / "latest" / "metrics.json").read_text())
    assert m["headline"]["excluded_smoke_or_fixture_run_records"] == 1 and m["headline"]["runs_with_run_records"] == 2
