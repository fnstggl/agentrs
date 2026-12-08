"""Observatory report generator: honesty states (NOT MEASURED / IN PROGRESS / 0 verified), determinism, MANIFEST,
immutable versions, historical import. Fixture telemetry only (tests/obs_fixtures.py); nothing here is evidence."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from crucible6.telemetry import load_tree
from crucible6.visualization import figures as G
from crucible6.visualization import report as R
from crucible6.visualization.dataset import collect
from crucible6.visualization.figspec import (STATUS_IN_PROGRESS, STATUS_MEASURED, STATUS_NOT_MEASURED,
                                             STATUS_ZERO)
from crucible6.visualization.historical import load_historical
from obs_fixtures import write_fixture_run

GEN = "2026-12-08T12:00:00+00:00"


def _data(tmp_path, runs=(), verified=None):
    root = tmp_path / "telemetry"
    for kw in runs:
        write_fixture_run(root / kw["run_id"] / "run_record.jsonl", **kw)
    vpaths = []
    if verified is not None:
        p = tmp_path / "dx" / "verified.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(v) + "\n" for v in verified))
        vpaths = [p]
    return collect(telemetry_roots=[root] if runs else [], verified_paths=vpaths, include_historical=False,
                   generated_at=GEN, source_commit="0" * 40)


def _fig(figs, gid):
    return next(f for f in figs if f.gid == gid)


def test_empty_state_is_honest(tmp_path):
    D = _data(tmp_path)
    figs = G.build_all(D)
    assert _fig(figs, "G01").status == STATUS_ZERO
    assert _fig(figs, "G02").status == STATUS_NOT_MEASURED
    for gid in ("G03", "G06", "G07", "G10", "G11"):
        f = _fig(figs, gid)
        assert f.status == STATUS_NOT_MEASURED and all(p.empty for p in f.panels)
    # no figure carries a data series without data
    for f in figs:
        for p in f.panels:
            if p.status in (STATUS_NOT_MEASURED, STATUS_ZERO, STATUS_IN_PROGRESS):
                assert p.empty
    out = tmp_path / "reports"
    R.generate(out, D, plotly=False)
    page = (out / "latest" / "index.html").read_text()
    assert "Verified discoveries under the D0-D5 protocol: 0." in page
    assert "NOT MEASURED" in page
    m = json.loads((out / "latest" / "metrics.json").read_text())
    assert m["headline"]["verified_discoveries"] == 0 and m["headline"]["verified_registry"] == "absent"


def test_in_progress_and_not_measured_counters(tmp_path):
    D = _data(tmp_path, runs=[{"run_id": "fx-run", "end": False}])
    assert D.runs[0].status == "IN PROGRESS"
    out = tmp_path / "reports"
    R.generate(out, D, plotly=False)
    m = json.loads((out / "latest" / "metrics.json").read_text())
    assert m["runs"][0]["status"] == "IN PROGRESS"
    assert m["runs"][0]["counters"]["training_flops"] is None          # not measured stays null
    page = (out / "latest" / "index.html").read_text()
    assert "IN PROGRESS" in page and "NOT MEASURED" in page
    figs = G.build_all(D)
    assert _fig(figs, "G01").status == STATUS_IN_PROGRESS                  # a running experiment shows IN PROGRESS
    assert any("IN PROGRESS" in n for n in _fig(figs, "G01").notes)
    g08 = _fig(figs, "G08")                                               # FLOPs never measured -> its panel says so
    flops = [p for p in g08.panels if "FLOPs" in p.title][0]
    assert flops.status == STATUS_NOT_MEASURED and flops.empty


def test_measured_discovery_and_censoring(tmp_path):
    D = _data(tmp_path, runs=[{"run_id": "a", "seed": 0, "discover_at": 2}, {"run_id": "b", "seed": 1},
                              {"run_id": "c", "seed": 2, "discover_at": 3}])
    figs = G.build_all(D)
    g01, g02 = _fig(figs, "G01"), _fig(figs, "G02")
    assert g01.status == STATUS_MEASURED and g02.status == STATUS_MEASURED
    # G02: 2 events, 1 right-censored seed
    km = [s for s in g02.panels[0].series if s.kind == "step"][0]
    assert "2/3 seeds; censored 1" in km.name
    assert km.y[-1] == pytest.approx(2 / 3)
    # a D0 verified record never counts
    D2 = _data(tmp_path / "x", runs=[{"run_id": "a", "seed": 0}],
               verified=[{"discovery_id": "d0", "learner_id": "a", "discovery_level": "D0",
                          "verification_status": "verified", "total_training_transitions": 100}])
    assert len(D2.verified_discoveries) == 0
    assert _fig(G.build_all(D2), "G01").status == STATUS_ZERO


def test_dedup_by_mechanism_across_levels(tmp_path):
    recs = [{"discovery_id": "x1", "discovery_level": "D1", "mechanism_fingerprint": "m", "total_training_transitions": 10},
            {"discovery_id": "x2", "discovery_level": "D2", "mechanism_fingerprint": "m", "total_training_transitions": 20},
            {"discovery_id": "y1", "discovery_level": "D2", "mechanism_fingerprint": "n", "total_training_transitions": 30}]
    assert G.dedup_events(recs) == [(10, "m"), (30, "n")]
    assert G.dedup_events(recs, "D2") == [(20, "m"), (30, "n")]


def test_report_is_deterministic_and_manifest_correct(tmp_path):
    D = _data(tmp_path, runs=[{"run_id": "a", "seed": 0, "discover_at": 2}, {"run_id": "b", "seed": 1}])
    o1, o2 = tmp_path / "r1", tmp_path / "r2"
    R.generate(o1, D, plotly=True)
    D2 = _data(tmp_path / "again", runs=[{"run_id": "a", "seed": 0, "discover_at": 2}, {"run_id": "b", "seed": 1}])
    D2.telemetry_roots = D.telemetry_roots
    for r1, r2 in zip(D.runs, D2.runs):                                  # same records, different file paths
        r2.path = r1.path
    R.generate(o2, D2, plotly=True)
    f1 = {p.relative_to(o1 / "latest"): p.read_bytes() for p in (o1 / "latest").rglob("*") if p.is_file()}
    f2 = {p.relative_to(o2 / "latest"): p.read_bytes() for p in (o2 / "latest").rglob("*") if p.is_file()}
    assert f1.keys() == f2.keys()
    diff = [str(k) for k in f1 if f1[k] != f2[k]]
    assert diff == []
    for name in R.REPORT_FILES + ("MANIFEST.sha256",):
        assert (o1 / "latest" / name).is_file()
    for f in G.FIGURES.values():
        stem = f[0]
        assert (o1 / "latest" / "figures" / f"{stem}.svg").is_file()
        if stem != "skill_hierarchy":
            assert (o1 / "latest" / "figures" / f"{stem}.png").is_file()
    assert R.verify_manifest(o1 / "latest") == []
    (o1 / "latest" / "summary.md").write_text("tampered\n")
    assert R.verify_manifest(o1 / "latest") == ["mismatch summary.md"]


def test_versions_are_immutable_and_deduplicated(tmp_path):
    D = _data(tmp_path, runs=[{"run_id": "a", "seed": 0}])
    out = tmp_path / "reports"
    r1 = R.generate(out, D, snapshot=True, write_latest=False, plotly=False)
    assert len(r1["versions"]) == 1
    v = Path(r1["versions"][0])
    before = {p: p.read_bytes() for p in v.rglob("*") if p.is_file()}
    D.generated_at = "2026-12-08T13:00:00+00:00"                          # same content, later time: no new version
    r2 = R.generate(out, D, snapshot=True, write_latest=False, plotly=False)
    assert r2["versions"] == []
    assert before == {p: p.read_bytes() for p in v.rglob("*") if p.is_file()}
    assert R.verify_manifest(v) == []


def test_versions_throttled_by_interval_run_end_and_disk_cap(tmp_path):
    D = _data(tmp_path, runs=[{"run_id": "a", "seed": 0, "end": False}])
    out = tmp_path / "reports"
    assert len(R.generate(out, D, snapshot=True, write_latest=False, plotly=False)["versions"]) == 1
    D2 = _data(tmp_path / "more", runs=[{"run_id": "a", "seed": 0, "end": False, "n_ckpt": 5}])
    D2.generated_at = "2026-12-08T12:30:00+00:00"                        # changed content, 30 min later, no run end
    r = R.generate(out, D2, snapshot=True, write_latest=False, plotly=False, snapshot_min_interval_s=3600)
    assert r["versions"] == [] and r["versions_skipped"][0]["reason"] == "min interval"
    D3 = _data(tmp_path / "ended", runs=[{"run_id": "a", "seed": 0, "end": True, "n_ckpt": 5}])
    D3.generated_at = "2026-12-08T12:31:00+00:00"                        # a run ended: a new version at once
    assert len(R.generate(out, D3, snapshot=True, write_latest=False, plotly=False,
                          snapshot_min_interval_s=3600)["versions"]) == 1
    D2.generated_at = "2026-12-08T14:00:00+00:00"
    r = R.generate(out, D2, snapshot=True, write_latest=False, plotly=False, versions_max_bytes=1)
    assert r["versions"] == [] and "bytes" in r["versions_skipped"][0]["reason"]


def test_standalone_export_is_self_contained(tmp_path):
    D = _data(tmp_path, runs=[{"run_id": "a", "seed": 0}])
    out = tmp_path / "reports"
    R.generate(out, D, plotly=True)
    p = R.export_standalone(out / "latest", tmp_path / "one.html")
    page = p.read_text()
    assert 'src="figures/' not in page and "data:image/svg+xml;base64," in page
    assert "<script src=" not in page                                    # plotly.js inlined, nothing fetched


def test_historical_import_is_labelled_and_matches_scorer():
    H = load_historical()
    ids = [h["id"] for h in H]
    assert ids == ["L1-C", "L4-T", "L1-A2", "L2-dev", "L2v2-stage0", "L3", "L1-V-phaseA"]
    assert all("error" not in h for h in H)
    for h in H:
        assert h["label"] == "HISTORICAL"
        assert h["not_a_discovery"]
        assert all(v["verified"] in (True, None) for v in h["evidence"].values())    # never a hash mismatch
    l4 = next(h for h in H if h["id"] == "L4-T")
    assert l4["recomputed_matches_decision"] and l4["verdict"] == "PASS"
    assert l4["arms"]["ptft"]["n_seeds"] == 5 and l4["arms"]["ptft"]["n_worlds"] == 128
    assert l4["arms"]["ptft"]["lo"] < l4["arms"]["ptft"]["mean"] < l4["arms"]["ptft"]["hi"]
    assert next(h for h in H if h["id"] == "L1-C")["recomputed_matches_decision"]
    # requirement status is read from ACCEPTANCE_MANIFEST at generation time, never hard-coded
    acc = json.loads((Path(__file__).resolve().parents[1] / "docs" / "ACCEPTANCE_MANIFEST.json").read_text())
    items = acc if isinstance(acc, list) else (acc.get("requirements") or acc.get("criteria") or [])
    status = {v["id"]: v.get("status") for v in items if isinstance(v, dict) and "id" in v}
    assert l4["acceptance"] == {"requirement": "L4", "status": status["L4"],
                                "scope_note": next(v.get("scope_note") for v in items if v.get("id") == "L4")}


def test_loader_used_by_report_reads_tree(tmp_path):
    write_fixture_run(tmp_path / "x" / "run_record.jsonl")
    assert len(load_tree([tmp_path])) == 1


def _dx_rec(did, status="verified", rtype="verified", level="D2", calib=False):
    keys = ("discovery_id", "learner_id", "architecture_commit", "discovery_level", "mechanism_fingerprint",
            "first_observed_transition", "first_verified_checkpoint", "verification_interval",
            "total_training_transitions", "wall_clock_seconds", "compute_cost", "prediction_accuracy",
            "intervention_score", "generalization_score", "functional_utility", "retention_score",
            "parent_discovery_ids", "evidence_paths", "checkpoint_hash", "evaluation_seed_commitment",
            "verification_status")
    rec = {k: None for k in keys}
    rec.update(discovery_id=did, learner_id="a", discovery_level=level, mechanism_fingerprint="fp-" + did,
               verification_interval={"checkpoint": "c2", "after_transitions": 1000, "by_transitions": 2000},
               parent_discovery_ids=[], evidence_paths=[], verification_status=status)
    rec["extension"] = {"record_type": rtype, "development": True, "calibration_reference": calib}
    return rec


def test_wsdx_registry_format_and_calibration_exclusion(tmp_path):
    prod, cal = tmp_path / "dx" / "registry", tmp_path / "dx" / "vcal-quick" / "registry_r0"
    for d in (prod, cal):
        d.mkdir(parents=True)
    (prod / "verified.jsonl").write_text(json.dumps(_dx_rec("v1")) + "\n")
    (prod / "candidates.jsonl").write_text(json.dumps(_dx_rec("c1", "pending", "candidate")) + "\n"
                                           + json.dumps(_dx_rec("c1", "rejected", "verification_outcome")) + "\n")
    (cal / "verified.jsonl").write_text(json.dumps(_dx_rec("cal1")) + "\n")
    write_fixture_run(tmp_path / "tel" / "a" / "run_record.jsonl", run_id="a")
    D = collect(telemetry_roots=[tmp_path / "tel"], registry_roots=[tmp_path / "dx"], include_historical=False,
                generated_at=GEN, source_commit="0" * 40)
    assert [r["discovery_id"] for r in D.verified_discoveries] == ["v1"]
    assert [r["discovery_id"] for r in D.open_candidates] == ["c1"]
    assert len(D.excluded_records) == 1
    assert G.discovery_time(D.verified_discoveries[0]) == 2000
    assert _fig(G.build_all(D), "G01").status == STATUS_MEASURED


def test_every_figure_renders_with_full_fixture(tmp_path):
    """All G01-G15 data paths (retention, transfer, prediction with baselines, generalization, skills, failures,
    action frequencies) build and render; fixture data only."""
    from crucible6.telemetry import RunRecordWriter
    from crucible6.visualization.figspec import render_plotly, render_static
    from obs_fixtures import run_start, snapshot
    root = tmp_path / "tel"
    for seed, cond in ((0, "continual"), (1, "fresh")):
        w = RunRecordWriter(root / f"r{seed}" / "run_record.jsonl", f"r{seed}", durable=False)
        w.write("run_start", **run_start(condition=cond, seed=seed))
        for i in range(1, 6):
            n = 1000 * i
            snap = snapshot(n, i, seed)
            w.write("checkpoint", agent_environment_transitions=n, checkpoint_sha256=None, checkpoint_id=f"c{i}",
                    **snap)
            dist = {"family": "F", "split": "validation", "n_worlds": 2}

            def ev(**f):
                w.write("evaluation", checkpoint_id=f"c{i}", at_agent_environment_transitions=n,
                        evaluation_distribution=dist, evaluation_transitions=10, **f, **snap)
            for cap in ("A", "B"):
                ev(kind="retention", capability_id=cap,
                   metrics={"competence": 1.0 / i if cap == "A" else None, "acquired": i > 1})
            ev(kind="transfer", capability_id=f"phase{i}", condition=cond,
               metrics={"acquisition_transitions": 500 * i * (2 if cond == "fresh" else 1), "censored": False})
            ev(kind="prediction", metrics={"nll": 1.0 / i},
               baselines={"persistence": {"nll": 0.8}, "action_blind": {"nll": 0.9}})
            ev(kind="generalization", condition="zero_shot", metrics={"score": float(i)})
            ev(kind="competence", metrics={"score": float(i), "action_frac": [0.5, 0.25, 0.25]},
               per_world=[{"world_id": "w0", "metrics": {"score": float(i)}},
                          {"world_id": "w1", "metrics": {"score": float(i) + 1}}])
            w.write("skill_stats", at_agent_environment_transitions=n, n_validated_skills=i,
                    metrics={"reuse_frequency": 0.1 * i},
                    skills=[{"skill_id": "s0", "parents": []}, {"skill_id": "s1", "parents": ["s0"]}])
        w.write("failure", error="loss became nan", kind="nan_or_inf", fatal=False, **snap)
        w.write("run_end", termination_reason="budget", **snap)
        w.close()
    p = tmp_path / "dx" / "registry" / "verified.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text("".join(json.dumps(x) + "\n" for x in (
        {"discovery_id": "d1", "learner_id": "r0", "discovery_level": "D2", "mechanism_fingerprint": "m1",
         "verification_status": "verified", "total_training_transitions": 2000, "parent_discovery_ids": []},
        {"discovery_id": "d2", "learner_id": "r0", "discovery_level": "D4", "mechanism_fingerprint": "m2",
         "verification_status": "verified", "total_training_transitions": 4000, "parent_discovery_ids": ["d1"]})))
    D = collect(telemetry_roots=[root], registry_roots=[tmp_path / "dx"], include_historical=True,
                generated_at=GEN, source_commit="0" * 40)
    figs = G.build_all(D)
    st = {f.gid: f.status for f in figs}
    for gid in ("G01", "G02", "G03", "G04", "G05", "G06", "G07", "G08", "G09", "G10", "G11", "G12", "G13", "G14",
                "G15"):
        assert st[gid] == STATUS_MEASURED, (gid, st[gid])
    assert max(G.depth_of(D.verified_discoveries).values()) == 2
    g07 = _fig(figs, "G07")
    labels = {r["label"] for r in g07.rows}
    assert {"not acq.", "n/a", "measured"} <= labels                     # unavailable vs not acquired vs measured
    for f in figs:
        if f.svg_only:
            R.skill_hierarchy_svg(f, D)
            continue
        out = render_static(f)
        assert out["png"][:4] == b"\x89PNG" and b"<svg" in out["svg"]
        render_plotly(f, f"p-{f.gid}")


def test_runs_outside_the_discovery_protocol_are_not_discovery_zeros(tmp_path):
    """A v1 harness run (no discovery_protocol, no registry reference) is listed, but never drawn in G01/G02."""
    write_fixture_run(tmp_path / "li" / "throughput" / "t1" / "run_record.jsonl", run_id="t1", version=1)
    D = collect(telemetry_roots=[tmp_path / "li"], include_historical=False, generated_at=GEN, source_commit="0" * 40)
    assert len(D.runs) == 1 and not G.in_discovery_protocol(D, D.runs[0])
    figs = G.build_all(D)
    assert _fig(figs, "G01").status == STATUS_ZERO and _fig(figs, "G01").panels[0].empty
    assert _fig(figs, "G02").status == STATUS_NOT_MEASURED
    out = tmp_path / "reports"
    R.generate(out, D, plotly=False)
    m = json.loads((out / "latest" / "metrics.json").read_text())
    assert m["headline"]["runs_with_run_records"] == 1 and m["headline"]["discovery_protocol_runs"] == 0
    assert "t1" in (out / "latest" / "index.html").read_text()


def test_milestone_watcher_triggers_on_checkpoint_evaluation_and_run_end_not_progress(tmp_path):
    from crucible6.telemetry import RunRecordWriter
    from crucible6.visualization.watch import MilestoneWatcher
    from obs_fixtures import run_start, snapshot
    p = tmp_path / "tel" / "r" / "run_record.jsonl"
    reg = tmp_path / "dx" / "registry" / "verified.jsonl"
    reg.parent.mkdir(parents=True)
    w = MilestoneWatcher([tmp_path / "tel"], registry_files=lambda: [reg])
    assert w.poll() == []
    rw = RunRecordWriter(p, "r", durable=False)
    rw.write("run_start", **run_start())
    assert [k for k, _ in w.poll()] == ["run_start"]
    rw.write("progress", training_metrics={}, **snapshot(10, 1))
    assert w.poll() == []                                              # progress alone: no regeneration
    rw.write("checkpoint", agent_environment_transitions=10, checkpoint_sha256=None, **snapshot(10, 1))
    assert [k for k, _ in w.poll()] == ["checkpoint"]
    with open(p, "ab") as f:
        f.write(b'{"record_type": "evaluation"')                       # incomplete line: not yet a milestone
    assert w.poll() == []
    p.write_bytes(p.read_bytes()[: -len(b'{"record_type": "evaluation"')])  # undo the torn write (test only)
    rw.write("evaluation", evaluation_transitions=1, metrics={}, at_agent_environment_transitions=10,
             **snapshot(10, 1))
    rw.write("run_end", termination_reason="budget", **snapshot(10, 1))
    rw.close()
    assert [k for k, _ in w.poll()] == ["evaluation", "run_end"]
    reg.write_text("{}\n")
    assert [k for k, _ in w.poll()] == ["registry"]
    before = p.read_bytes()
    w.poll()
    assert p.read_bytes() == before                                    # read-only
