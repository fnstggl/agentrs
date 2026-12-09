"""Observatory R1 round 4: the Phase 2 pilot's nested evaluation metrics drawn with the pilot's OWN statistics (equal
to its results/summary.json), the labels every Phase 2 figure carries (DEVELOPMENT, CAM adapter 5.0 / C6-CAM-1, types
not reward-driven under the intake signal, 0 verified, IN PROGRESS, NOT MEASURED), skill-instrument runs as a
separate grouping, and the Phase 2 replay records and pages.

tests/data/obs_phase2_pilot_extract.json.gz holds REAL records of the pilot reduced for this test (per-world values of
three arms at a few checkpoints) with the pilot's own summary.json rows for them; everything else here is a fixture.
Test data only: never drawn on a production dashboard."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

from crucible6.telemetry import RunRecordWriter
from crucible6.visualization import figures as G
from crucible6.visualization import phase2 as P2
from crucible6.visualization import report as R
from crucible6.visualization.dataset import collect
from crucible6.visualization.figspec import STATUS_IN_PROGRESS, STATUS_MEASURED, STATUS_NOT_MEASURED
from obs_fixtures import run_start, snapshot

C6 = Path(__file__).resolve().parents[1]
EXTRACT = Path(__file__).parent / "data" / "obs_phase2_pilot_extract.json.gz"
EXP = "c6-phase2-dev-pilot-1"
GEN = "2026-12-09T12:00:00+00:00"
REAL = Path(os.environ.get("OBS_PHASE2_ROOT", "/workspace/crucible6-runs/exp/phase2"))
SUMMARY = Path(os.environ.get("OBS_PHASE2_SUMMARY", str(C6 / "experiments/discovery/phase2/results/summary.json")))
LEARNER = {"random": "random", "frozen": "frozen", "ppo": "ppo_rnn", "cam": "cam_baseline", "cam60": "cam_baseline"}
CAM_LV = {"cam": {"name": "CAM-baseline", "adapter_label": "v5.0 (stale chunks after deaths)", "adapter_version": 1,
                  "defect": "C6-CAM-1 (pending; fixture text): partly off-policy updates after deaths"},
          "cam60": {"name": "CAM-baseline", "adapter_version": "6.0",
                    "adapter_label": "CAM-baseline, adapter 6.0 (C6-CAM-1 fixed: epoch-aligned segments; c6/cam-4)"}}


def _extract() -> dict:
    with gzip.open(EXTRACT, "rb") as f:
        return json.loads(f.read())


def _write_run(path, rid, arm, seed, evals, end=True, learner_version=None):
    w = RunRecordWriter(path, rid, durable=False)
    rs = run_start(experiment_id=EXP, condition=arm, learner=LEARNER.get(arm, arm), seed=seed, phase="development",
                   version=2, budget=max(max(e["targets"]) for e in evals) or 1000)
    if learner_version:
        rs["learner_version"] = learner_version
    w.write("run_start", **rs)
    for i, e in enumerate(evals, 1):
        snap = snapshot(e["at"], i, seed)
        pw = [{"world_id": wid, "mtype": mt, "n_episodes": 4, "metrics": {"return": r, "caused": c, "ep_len": el}}
              for wid, mt, r, c, el in e["per_world"]]
        sets = {}
        for s in ("heldout", "familiar"):
            vals = [x for x in pw if x["world_id"].startswith(s + "|")]
            sets[s] = {"overall": {m: float(np.mean([x["metrics"][m] for x in vals])) for m in
                                   ("return", "caused", "ep_len")}, "by_mtype": {}}
        w.write("checkpoint", targets=e["targets"], agent_environment_transitions=e["at"], checkpoint_sha256="a" * 64,
                **snap)
        w.write("evaluation", checkpoint_sha256="a" * 64, evaluation_transitions=10, kind="competence",
                metrics={"sets": sets, "headline": {s: {"return": v["overall"]["return"],
                                                        "caused": v["overall"]["caused"]} for s, v in sets.items()}},
                at_agent_environment_transitions=e["at"], targets=e["targets"], per_world=pw,
                evaluator={"name": "fixture", "signal": e.get("signal", "intake"), "ticks": 256,
                           "episodes_per_world": {"heldout": 4, "familiar": 2}},
                evaluation_distribution={"family": "A-mixed", "split": "mixed", "n_worlds": len(pw),
                                         "sets": {"heldout": "h" * 16, "familiar": "f" * 16}}, **snap)
    if end:
        w.write("run_end", termination_reason="budget", **snapshot(evals[-1]["at"], len(evals), seed))
    w.close()


def _tree(root: Path, in_progress_cam60=False) -> dict:
    x = _extract()
    for rid, r in x["runs"].items():
        _write_run(root / "phase2" / "runs" / rid / "run_record.jsonl", rid, r["arm"], r["seed"], r["evaluations"],
                   learner_version=CAM_LV.get(r["arm"]))
    if in_progress_cam60:            # a fixture arm still training: initial checkpoint only, no run_end
        for seed in (0, 1):
            ev = [x["runs"][f"cam-s{seed}"]["evaluations"][0]]
            _write_run(root / "phase2" / "runs" / f"cam60-s{seed}" / "run_record.jsonl", f"cam60-s{seed}", "cam60",
                       seed, ev, end=False, learner_version=CAM_LV["cam60"])
    reg = root / "phase2" / "registry" / "candidates.jsonl"
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text(json.dumps({"discovery_id": "fx-out-1", "learner_id": f"{EXP}/cam", "discovery_level": "D3",
                               "verification_status": "rejected",
                               "extension": {"record_type": "verification_outcome", "development": True}}) + "\n")
    return x


def _collect(root, **kw):
    return collect(telemetry_roots=[f"phase2={root}"], registry_roots=[f"phase2={root}"], include_historical=False,
                   generated_at=GEN, source_commit="0" * 40, **kw)


def _same(got: dict | None, want: dict) -> list:
    bad = []
    for k, v in want.items():
        g = (got or {}).get(k)
        if isinstance(v, dict):
            bad += [f"{k}.{kk}: {vv!r} != {(g or {}).get(kk)!r}" for kk, vv in v.items() if (g or {}).get(kk) != vv]
        elif g != v:
            bad.append(f"{k}: {v!r} != {g!r}")
    return bad


# ------------------------------------------------------------------------------------------------ pilot numbers
def test_pilot_statistics_equal_summary_on_real_extract(tmp_path):
    x = _tree(tmp_path)
    D = _collect(tmp_path)
    assert P2.experiments(D) == [EXP]
    st = P2.stats_for(D, EXP)
    bad = []
    for e in x["expected"]["rows"]:
        met, _, mt = e["metric"].partition("/")
        bad += [f"{e['arm']}@{e['target']}/{e['set']}/{e['metric']} {b}"
                for b in _same(st.row(e["arm"], e["target"], e["set"], met, mt or None), e["row"])]
    for e in x["expected"]["gaps"]:
        pair, met = e["gap"].split("/")
        a_, b_ = pair.split("-")
        bad += [f"gap {e['arm']}@{e['target']} {b}" for b in _same(st.gap(e["arm"], e["target"], a_, b_, met),
                                                                     e["row"])]
    for arm, la in x["expected"]["learns_at_all"].items():
        bad += [f"learns {arm} {b}" for b in _same(st.learns_at_all(arm), la)]
    assert len(x["expected"]["rows"]) > 150 and not bad, bad[:10]


@pytest.mark.skipif(not (REAL / "runs").is_dir() or not SUMMARY.is_file(),
                    reason="needs the pilot's run tree and its committed results/summary.json")
def test_pilot_statistics_equal_summary_on_real_records():
    S = json.loads(SUMMARY.read_text())
    D = collect(telemetry_roots=[f"phase2={REAL.parent}"], registry_roots=[f"phase2={REAL.parent}"],
                include_historical=False, generated_at=GEN, source_commit="0" * 40)
    st = P2.stats_for(D, S["experiment_id"])
    done = {r["arm"] for r in S["runs"].values()} - {r["arm"] for r in S["runs"].values()
                                                       if r["status"] not in ("completed", "budget_exhausted")}
    n, bad = 0, []
    for key, sets in S["comparisons_headline"].items():
        arm, tgt = key.split("@")
        if arm not in done:
            continue                 # rows of an arm still running change as its seeds reach a checkpoint
        for sn, mets in sets.items():
            for m, want in mets.items():
                if not want:
                    continue
                met, _, mt = m.partition("/")
                n += 1
                bad += [f"{key}/{sn}/{m} {b}" for b in _same(st.row(arm, int(tgt), sn, met, mt or None), want)]
    assert n > 1000 and not bad, bad[:10]


# ------------------------------------------------------------------------------------------------ figures and labels
def test_phase2_figures_carry_the_binding_labels(tmp_path):
    _tree(tmp_path, in_progress_cam60=True)
    D = _collect(tmp_path)
    figs = {f.gid: f for f in G.build_all(D)}
    for gid in ("P2-01", "P2-02", "P2-03"):
        f = figs[gid]
        assert f.status == STATUS_IN_PROGRESS and "DEVELOPMENT DATA" in f.title
        text = " ".join(f.notes) + json.dumps(f.caption)
        for needle in ("DEVELOPMENT DATA", "adapter 5.0", "C6-CAM-1", "never pooled",
                       "not reward-driven under the declared intake signal (DECISION_LOG D6-101 ruling 1)",
                       "Verified discoveries: 0 (1 verification outcomes", "cam60 IN PROGRESS",
                       "start-cell-moved condition is NOT MEASURED"):
            assert needle in text, (gid, needle)
        names = {s.name for p in f.panels for s in p.series}
        assert not any(n.startswith("cam60") and "adapter 5.0" in n for n in names)
    curves = figs["P2-01"]
    cam60 = [s for p in curves.panels for s in p.series if s.name.startswith("cam60")]
    assert cam60 and all(s.x == ["init"] and "[IN PROGRESS]" in s.name and s.dash == "dash" for s in cam60)
    cam = [s for s in curves.panels[0].series if s.name.startswith("cam ")][0]
    assert "CAM-baseline adapter 5.0; defect C6-CAM-1" in cam.name and cam.x == ["init", "1M"]
    for f in (figs["P2-02"], figs["G09"]):                           # familiar never without held-out beside it
        for p in f.panels:
            names = [s.name for s in p.series]
            if any(n.startswith("familiar") for n in names):
                assert any(n.startswith("held-out") for n in names), p.title
    assert any(p.status == STATUS_NOT_MEASURED and "start-cell" in p.title for p in figs["P2-02"].panels)
    types = [p.title for p in figs["P2-03"].panels[:5]]
    assert "reward-driven under the declared intake signal" in types[0] and types[0].startswith("held-out caused "
                                                                                                  "rate, intake")
    assert all("not reward-driven under the declared intake signal" in t for t in types[1:])
    g09 = figs["G09"]
    p2rows = [r for r in g09.rows if r.get("experiment") == EXP]
    assert p2rows and all("summary.json" in r["method"] for r in p2rows)
    assert {r["matched_budget"] for r in p2rows if r["arm"] != "cam60"} == {1000000}
    assert {tuple(r["evaluated_at"]) for r in p2rows if r["arm"] == "cam60"} == {(0,)}
    assert any("NOT experience-matched" in p.title and p.status == STATUS_IN_PROGRESS for p in g09.panels)
    assert figs["G13"].status in (STATUS_MEASURED, STATUS_IN_PROGRESS)
    assert any(p.status == STATUS_NOT_MEASURED and "adaptation" in p.title for p in figs["G13"].panels)
    for gid in ("G09", "G13", "G14"):                                # any figure drawing the pilot carries them
        assert any("C6-CAM-1" in n for n in figs[gid].notes), gid
    assert "(CAM adapter 5.0, defect C6-CAM-1)" in G.group_label(next(r for r in D.runs if r.run_id == "cam-s0"))
    out = tmp_path / "reports"
    R.generate(out, D, plotly=False)
    lat = out / "latest"
    m = json.loads((lat / "metrics.json").read_text())
    blk = m["phase2"][EXP]
    assert blk["registry"]["verified_discoveries"] == 0 and blk["registry"]["verification_outcomes"] == 1
    assert blk["arms"]["cam"]["cam_adapter"]["version"] == "5.0" and blk["arms"]["cam60"]["status"] == "IN PROGRESS"
    assert blk["arms"]["ppo"]["final_target"] == 10000000 and blk["arms"]["cam60"]["targets"] == [0]
    rows = list(csv.DictReader(io.StringIO((lat / "phase2_comparisons.csv").read_text())))
    assert {r["figure"] for r in rows} == {"P2-01", "P2-02", "P2-03"}
    idx = (lat / "index.html").read_text()
    assert "id='phase2'" in idx and "Phase 2 replays: none generated yet" in idx
    assert R.verify_manifest(lat) == []


def test_not_phase2_when_per_world_has_no_mechanism_type(tmp_path):
    w = RunRecordWriter(tmp_path / "r" / "run_record.jsonl", "r", durable=False)
    w.write("run_start", **run_start(condition="ppo", version=2))
    w.write("evaluation", evaluation_transitions=1, kind="competence", at_agent_environment_transitions=1,
            targets=[1], metrics={"sets": {"heldout": {"overall": {"return": 0.0}}}},
            per_world=[{"world_id": "heldout|w0", "metrics": {"return": 0.0}}], **snapshot(1, 1))
    w.close()
    D = collect(telemetry_roots=[tmp_path], include_historical=False, generated_at=GEN, source_commit="0" * 40)
    assert P2.experiments(D) == [] and P2.build_phase2(D) == []


# ------------------------------------------------------------------------------------------------ skills root
def _skill_run(path, rid, evaluated, n_valid=(0, 0)):
    w = RunRecordWriter(path, rid, durable=False)
    rs = run_start(experiment_id="c6-sk-dev-sanity-1", condition="ppo/A-mixed", learner="ppo_rnn", seed=0,
                   phase="development", version=2)
    rs.pop("discovery_protocol")
    rs["run_config"] = dict(rs["run_config"], evaluated_run_id=evaluated, run_id=rid)
    w.write("run_start", **rs)
    for i, n in enumerate(n_valid):
        w.write("skill_stats", at_agent_environment_transitions=1000 * i, n_validated_skills=n,
                metrics={"n_candidates": 12, "n_rejected": 12, "n_motor_routines": 0}, skills=[])
    w.write("run_end", termination_reason="skill evaluation finished", **snapshot(0, 1))
    w.close()


def test_skill_instrument_runs_are_a_separate_grouping(tmp_path):
    _tree(tmp_path / "exp")
    _skill_run(tmp_path / "sk" / "records" / "run_record-skills-ppo-s0.jsonl", "ext-phase2-ppo-s0/skills", "ppo-s0")
    _skill_run(tmp_path / "sk" / "records" / "run_record-skills-opt-s0.jsonl", "opt-s0/skills", "opt-s0")
    D = collect(telemetry_roots=[f"phase2={tmp_path / 'exp'}", f"skills={tmp_path / 'sk' / 'records'}"],
                registry_roots=[f"phase2={tmp_path / 'exp'}"], include_historical=False, generated_at=GEN,
                source_commit="0" * 40)
    ids = {r.run_id for r in D.runs}
    assert not any(i.endswith("/skills") for i in ids) and len(ids) == 9
    assert sorted(r.run_id for r in D.skills.runs) == ["ext-phase2-ppo-s0/skills", "opt-s0/skills"]
    assert {r.evidence_class for r in D.skills.runs} == {"development"}
    assert {r.root_kind for r in D.skills.runs} == {"skills"}
    figs = {f.gid: f for f in G.build_all(D)}
    g10 = figs["G10"]
    assert g10.status in (STATUS_MEASURED, STATUS_IN_PROGRESS) and g10.panels[0].title.startswith(
        "Validated reusable skills: 0 at the latest evaluation of 2 run(s)")
    assert {r["run_id"] for r in g10.rows} == {"ext-phase2-ppo-s0/skills", "opt-s0/skills"}
    assert any("never part of the Phase 2 discovery comparisons" in n for n in g10.notes)
    assert "0 validated skills" in figs["G11"].panels[0].message
    assert not any("/skills" in json.dumps(f.rows) for gid, f in figs.items() if gid.startswith(("P2-", "G09")))
    out = tmp_path / "reports"
    R.generate(out, D, plotly=False)
    lat = out / "latest"
    m = json.loads((lat / "metrics.json").read_text())
    assert m["headline"]["runs_with_run_records"] == 9 and m["headline"]["discovery_protocol_runs"] == 9
    assert m["skills"]["verified_skills"] == 0 and len(m["skills"]["runs"]) == 2
    assert all(r["evidence_class"] == "development" for r in m["skills"]["runs"])
    assert "/skills" not in (lat / "benchmark_curves.csv").read_text()
    assert not any("/skills" in r for x in m["phase2"].values() for a in x["arms"].values() for r in a["runs"])
    idx = (lat / "index.html").read_text()
    assert "id='skills'" in idx and "ext-phase2-ppo-s0/skills" in idx


# ------------------------------------------------------------------------------------------------ replays
def _p2_trajectory(d: Path, run_id: str, arm: str, seed: int, target: int, at: int, ws_hash: str, mode: str):
    from crucible6.config import WorldConfig
    from crucible6.visualization import discovery_replay as DR
    d.mkdir(parents=True)
    T, B, A = 20, 2, 2
    rng = np.random.default_rng(target + seed)
    arrays = {"rec/actions": rng.integers(0, 5, (T, B, A)), "rec/valid": np.ones((T, B, A), np.int8),
              "rec/ok": np.ones((T, B, A), np.int8), "rec/credited": np.zeros((T, B, A)),
              "rec/r_star": -np.ones((T, B, A), np.int32), "rec/react_tried": np.zeros((T, B, A), np.int8),
              "rec/denergy": np.zeros((T, B, A)), "rec/energy": np.ones((T, B, A)),
              "rec/pos": rng.integers(0, 12, (T, B, A, 2)), "rec/dir": np.zeros((T, B, A), np.int8),
              "rec/carry_units": np.zeros((T, B, A), np.int32), "rec/obs_proj": np.zeros((T, B, A, 2)),
              "world/rx_cell": np.zeros((T, B, 3), np.int32), "world/rx_agent": np.zeros((T, B, 3), np.int32)}
    np.savez_compressed(d / "trajectory.npz", **arrays)
    worlds = [{"index": 0, "alias": "heldout/0", "world_id": "heldout|heldout/0", "mtype": "thermal"},
              {"index": 11, "alias": "heldout/11", "world_id": "heldout|heldout/11", "mtype": "intake"}]
    (d / "header.json").write_text(json.dumps({
        "schema": DR.TRAJ_SCHEMA, "run_id": run_id, "learner_id": run_id,
        "checkpoint": {"id": f"t{target}", "transitions": at, "target": target}, "source": "evaluation",
        "exact_transitions": False, "cfg": json.loads(WorldConfig().to_json()), "aliases": ["heldout/0", "heldout/11"],
        "world_set": {"provenance": "fixture", "content_sha256": ws_hash}, "development": True, "T": T,
        "observatory": {"generator": "fixture", "experiment_id": EXP, "arm": arm, "seed": seed,
                        "checkpoint": {"target": target, "transitions": at, "sha256": "b" * 64}, "worlds": worlds,
                        "mode": mode, "check": {"summary": f"fixture {mode}", "per_world": [
                            {"world_id": w["world_id"], "mtype": w["mtype"], "recorded": {"caused": 0.0},
                             "replay": {"caused": 0.0}, "equal": True} for w in worlds]}}}))


def test_phase2_replay_pages_side_by_side_and_failures(tmp_path):
    _tree(tmp_path / "exp", in_progress_cam60=True)
    rep = tmp_path / "obs" / "replays"
    for arm, fin, at in (("random", 1000000, 1001781), ("ppo", 10000000, 10003279), ("cam", 1000000, 1001842),
                         ("cam60", 0, 0)):
        _p2_trajectory(rep / "phase2" / f"{arm}-s0" / "t0", f"{arm}-s0", arm, 0, 0, 0, "w" * 64,
                       "exact re-run" if arm != "cam" else "re-run (CAM)")
        if fin:
            _p2_trajectory(rep / "phase2" / f"{arm}-s0" / f"t{fin}", f"{arm}-s0", arm, 0, fin, at, "w" * 64,
                           "exact re-run" if not arm.startswith("cam") else "re-run (CAM)")
    D = _collect(tmp_path / "exp")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    out = tmp_path / "reports"
    R.generate(out, D, plotly=False, replay_dirs=[rep])
    assert before == {p: p.read_bytes() for p in before}                       # inputs untouched
    lat = out / "latest"
    pages = sorted(p.name for p in (lat / "replays" / "phase2").iterdir())
    assert pages == ["phase2-arm-cam.html", "phase2-arm-cam60.html", "phase2-arm-ppo.html", "phase2-arm-random.html",
                     "phase2-world-heldout_0.html", "phase2-world-heldout_11.html"]
    w0 = (lat / "replays" / "phase2" / "phase2-world-heldout_0.html").read_text()
    assert "DEVELOPMENT DATA" in w0 and "not reward-driven under the declared intake signal" in w0
    data = json.loads(w0.split("id='replay-data'>")[1].split("</script>")[0])
    assert len(data) == 4 and {d["header"]["run_id"] for d in data.values()} == {"random-s0", "ppo-s0", "cam-s0",
                                                                                 "cam60-s0"}
    assert {d["world"] for d in data.values()} == {"heldout/0"}
    cam = (lat / "replays" / "phase2" / "phase2-arm-cam.html").read_text()
    assert "Representative failure" in cam and "adapter 5.0" in cam and "re-run (CAM)" in cam
    assert "initial weights" in cam and "final" in cam
    cam60 = (lat / "replays" / "phase2" / "phase2-arm-cam60.html").read_text()
    assert "IN PROGRESS (not a failure yet" in cam60 and "Representative failure" not in cam60.split("<h1>")[1][:80]
    idx = (lat / "index.html").read_text()
    assert "replays/phase2/phase2-world-heldout_0.html" in idx and "replays/phase2/phase2-arm-ppo.html" in idx
    assert "failure-cam-s0.html" not in idx                                    # Phase 2 runs: the per-arm pages
    assert R.verify_manifest(lat) == []


@pytest.mark.skipif(not (REAL / "runs" / "random-s0" / "run_record.jsonl").is_file(),
                    reason="needs the pilot's run tree")
def test_replay_generator_reproduces_the_recorded_evaluation_read_only(tmp_path):
    from crucible6.visualization import phase2_replays as PR
    rr = REAL / "runs" / "random-s0" / "run_record.jsonl"
    sha0 = hashlib.sha256(rr.read_bytes()).hexdigest()
    jobs = PR.plan(REAL, tmp_path / "phase2", arms=["random"], seeds=(0,))
    assert {j["target"] for j in jobs} == {0, 1000000} and not any(j["done"] for j in jobs)
    assert all(Path(j["out_dir"]).is_relative_to(tmp_path) for j in jobs)
    j0 = next(j for j in jobs if j["target"] == 0)
    res = PR.Generator(REAL, tmp_path / "phase2", log=lambda s: None).run(j0)
    assert res["check"]["all_equal"] is True and res["check"]["worlds_compared"] == 80
    h = json.loads((Path(j0["out_dir"]) / "header.json").read_text())
    assert h["observatory"]["mode"].startswith("exact re-run") and h["observatory"]["checkpoint"]["sha256"] == \
        j0["sha256"] and [w["mtype"] for w in h["observatory"]["worlds"]] == [
            "thermal", "catalysis", "ignition", "mixing", "intake"]
    again = {j["target"]: j["done"] for j in PR.plan(REAL, tmp_path / "phase2", arms=["random"], seeds=(0,))}
    assert again == {0: True, 1000000: False}                                  # idempotent: skips what exists
    assert hashlib.sha256(rr.read_bytes()).hexdigest() == sha0                 # the run record is untouched
    import importlib.util
    spec = importlib.util.spec_from_file_location("p2r", C6 / "scripts" / "observatory_phase2_replays.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit):                                           # never writes into the run tree
        mod.main(["--runs-root", str(REAL), "--out", str(REAL / "replays"), "--dry-run"])


def test_service_passes_and_confines_the_phase2_replay_directory(tmp_path):
    import argparse
    import importlib.util
    import sys
    sys.path.insert(0, str(C6 / "scripts"))
    spec = importlib.util.spec_from_file_location("observatory_service_p2", C6 / "scripts" / "observatory_service.py")
    svc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(svc)
    a = argparse.Namespace(root=str(tmp_path / "obs" / "reports"), telemetry_root=[f"phase2={tmp_path / 'exp'}"],
                           registry_root=[], replays=[str(tmp_path / "obs" / "replays")], snapshot_path=None,
                           version_interval=3600, versions_max_bytes=600e6,
                           phase2_replays_out=str(tmp_path / "obs" / "replays" / "phase2"),
                           phase2_runs_root=str(tmp_path / "exp" / "phase2"))
    cmd = svc.report_command(a)
    i = cmd.index("--phase2-replays-out")
    assert cmd[i + 1] == a.phase2_replays_out and cmd[cmd.index("--phase2-runs-root") + 1] == a.phase2_runs_root
    rc = svc.main(["--root", str(tmp_path / "obs" / "reports"), "--state-dir", str(tmp_path / "obs" / "state"),
                   "--no-auth", "--no-watch", "--port", "0", "--telemetry-root", f"phase2={tmp_path / 'exp'}",
                   "--phase2-replays-out", str(tmp_path / "exp" / "phase2" / "replays")])
    assert rc == 2                                   # a replay directory inside a read root is refused
    env = svc.child_env(argparse.Namespace(state_dir=str(tmp_path / "state")))
    assert env["MKL_DYNAMIC"] == "FALSE" and "intra_op_parallelism_threads=2" in env["XLA_FLAGS"]
