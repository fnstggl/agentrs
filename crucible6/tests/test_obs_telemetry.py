"""crucible6.run_record (telemetry.schema): v1 compatibility (WS-LI's record), v2 round trip, validation,
append-only hash chain, torn writes, resume, read-only loading."""
from __future__ import annotations

import hashlib
import json
import math

import pytest

from crucible6.telemetry import (ALL_COUNTERS, COUNTERS, RunRecordError, RunRecordWriter, SchemaError, counters,
                                 is_append_of, load_run, load_tree, make_counters, read_run_record, validate_record)
from crucible6.telemetry import schema as S
from obs_fixtures import run_start, snapshot, write_fixture_run


def test_counter_names_are_part_iii_section_11_verbatim():
    assert COUNTERS == ("environment_ticks", "agent_environment_transitions", "evaluation_transitions",
                        "imagined_model_transitions", "replayed_transitions", "gradient_updates", "training_flops",
                        "planning_flops", "inference_flops", "cpu_seconds", "gpu_seconds", "wall_clock_seconds")


def _v1_file(d, end=True):
    """A file exactly as WS-LI's v1 RunRecordWriter writes it (independent re-implementation of its envelope)."""
    d.mkdir(parents=True, exist_ok=True)
    p = d / "run_record.jsonl"
    prev, lines = "0" * 64, []

    def w(seq, rt, **f):
        nonlocal prev
        rec = {"schema": "crucible6.run_record", "schema_version": 1, "run_id": "li-ppo-s0", "seq": seq,
               "record_type": rt, "time_utc": "2026-12-08T11:00:00Z", "prev_sha256": prev, **f}
        line = json.dumps(rec, sort_keys=True, allow_nan=False).encode()
        lines.append(line)
        prev = hashlib.sha256(line).hexdigest()
    snap = snapshot(1000, 1)
    w(0, "run_start", **run_start(version=1))
    w(1, "progress", training_metrics={"loss": 0.5}, **snap)
    w(2, "schedule", measured_active_transitions_per_s=10.0, effective_max=1000, censored_targets=[3000],
      reason="cut to measured throughput within wall limit", chunks_measured=3)
    w(3, "checkpoint", targets=[1000], agent_environment_transitions=1000, lifetime_transitions=1000,
      learner_updates=1, checkpoint_sha256="b" * 64, bytes=10, path=None, **snap)
    w(4, "evaluation", checkpoint_sha256="b" * 64, eval_set_id="L0-val", evaluation_transitions=40,
      evaluation_environment_ticks=10, n_steps=10, n_episodes=1, metrics={"ep_net_chem": 1.5}, frozen=True,
      at_agent_environment_transitions=1000, targets=[1000], **snap)
    if end:
        w(5, "run_end", termination_reason="budget", steady_active_transitions_per_s=10.0, first_chunk_wall_s=1.0,
          chunks=3, censored_targets=[3000], budget_targets=[1000, 3000], unreached_targets=[3000], **snap)
    p.write_bytes(b"\n".join(lines) + b"\n")
    return p


def test_reads_ws_li_v1_records(tmp_path):
    p = _v1_file(tmp_path / "a")
    raw = read_run_record(p)                                       # strict reader accepts v1
    assert [r["record_type"] for r in raw] == ["run_start", "progress", "schedule", "checkpoint", "evaluation",
                                                "run_end"]
    run = load_run(p)
    assert run.ok and run.status == "COMPLETED" and run.versions == [1]
    h = run.header
    assert h["architecture"]["family"] == "ppo_rnn" and h["phase"] == "development"
    assert h["experiment_id"] == "FIXTURE-exp" and h["world_distribution"]["family"] == "FIXTURE-A"
    c = run.latest_counters()
    assert c["agent_environment_transitions"] == 1000 and c["cpu_seconds"] == 30.0
    assert c["training_flops"] is None                              # null in the record -> NOT MEASURED
    ev = run.by_type("evaluation")[0]
    assert ev["checkpoint_id"] == "t1000" and ev["metrics"]["ep_net_chem"] == 1.5 and ev["kind"] == "competence"
    assert run.end["unreached_targets"] == [3000]                  # censoring kept
    q = _v1_file(tmp_path / "b", end=False)                         # a v1 writer continues a v1 file
    w = RunRecordWriter(q, "li-ppo-s0", resume=True, durable=False, schema_version=1)
    w.write("run_end", termination_reason="error", **snapshot(1000, 1))
    w.close()
    run = load_run(q)
    assert run.ok and run.status == "FAILED" and [r["record_type"] for r in run.lines][-2:] == ["resume", "run_end"]
    read_run_record(q)


def test_v2_round_trip_and_v1_fields(tmp_path):
    p = write_fixture_run(tmp_path / "run_record.jsonl", discover_at=2)
    raw = read_run_record(p)
    assert all(r["schema_version"] == 2 for r in raw)
    for r in raw:
        assert set(S.V1_REQUIRED[r["record_type"]]) <= set(r)
    run = load_run(p)
    assert run.ok and run.status == "COMPLETED"
    assert len(run.by_type("evaluation")) == 4 and len(run.by_type("discovery_ref")) == 1
    assert run.by_type("evaluation")[0]["per_world"][0]["world_id"] == "w0"
    for line in p.read_bytes().split(b"\n")[:-1]:                   # the exact v1 line encoding
        assert S.encode_line(json.loads(line)) == line


def test_not_measured_is_null_never_zero():
    c = make_counters(agent_environment_transitions=5)
    assert set(c) == set(ALL_COUNTERS) and c["training_flops"] is None
    with pytest.raises(SchemaError):
        make_counters(bogus=1)
    assert counters({})["agent_environment_transitions"] is None   # a record without experience: NOT MEASURED


def test_nonfinite_metrics_round_trip(tmp_path):
    w = RunRecordWriter(tmp_path / "r.jsonl", "r1", durable=False)
    w.write("run_start", **run_start())
    w.write("progress", training_metrics={"loss": math.nan, "g": math.inf, "lst": [1.0, -math.inf]},
            **snapshot(10, 1))
    w.close()
    m = load_run(tmp_path / "r.jsonl").by_type("accounting")[0]["metrics"]
    assert math.isnan(m["loss"]) and m["g"] == math.inf and m["lst"][1] == -math.inf
    w1 = RunRecordWriter(tmp_path / "v1.jsonl", "r1", durable=False, schema_version=1)
    w1.write("run_start", **run_start(version=1))
    with pytest.raises(ValueError):                                 # v1 semantics: allow_nan=False
        w1.write("progress", training_metrics={"loss": math.nan}, **snapshot(10, 1))
    w1.close()


def test_validation_rejects_bad_records(tmp_path):
    w = RunRecordWriter(tmp_path / "r.jsonl", "r1", durable=False)
    with pytest.raises(SchemaError):
        w.write("run_start", learner="x")                            # v1 required fields missing
    w.write("run_start", **run_start())
    with pytest.raises(SchemaError):
        w.write("bogus_type")
    with pytest.raises(SchemaError):
        w.write("discovery_ref", discovery_id="x", store="verified", level="D0", verification_status="verified")
    with pytest.raises(SchemaError):
        w.write("evaluation", evaluation_transitions=1, metrics={}, at_agent_environment_transitions=1,
                kind="not-a-kind", **snapshot(1, 1))
    w.close()
    v1 = RunRecordWriter(tmp_path / "v1.jsonl", "r1", durable=False, schema_version=1)
    v1.write("run_start", **run_start(version=1))
    with pytest.raises(SchemaError):                                # v2-only record types are not v1
        v1.write("skill_stats", at_agent_environment_transitions=1, n_validated_skills=0)
    v1.close()
    conf = dict(run_start(), phase="confirmatory")                  # confirmatory needs a registry entry
    w2 = RunRecordWriter(tmp_path / "c.jsonl", "c", durable=False)
    with pytest.raises(SchemaError):
        w2.write("run_start", **conf)
    w2.close()
    rs = run_start()
    rs["run_config"] = dict(rs["run_config"], world_distribution={"family": "A", "split": "sealed",
                                                                  "world_seeds": [1, 2]})
    w3 = RunRecordWriter(tmp_path / "s.jsonl", "s", durable=False)
    with pytest.raises(SchemaError):                                # sealed seeds never enter a run record
        w3.write("run_start", **rs)
    rs["run_config"]["world_distribution"] = {"family": "A", "split": "sealed", "seed_commitment": "ab"}
    w3.write("run_start", **rs)
    w3.close()
    with pytest.raises(SchemaError):
        validate_record({"schema": "crucible6.run_record", "schema_version": 99, "record_type": "run_end"})


def test_append_only_and_tamper_detection(tmp_path):
    p = write_fixture_run(tmp_path / "run_record.jsonl", end=False)
    before = p.read_bytes()
    w = RunRecordWriter(p, "fx-ppo-s0", resume=True, durable=False)
    w.write("run_end", termination_reason="budget", **snapshot(4000, 4))
    w.close()
    after = p.read_bytes()
    assert is_append_of(before, after) and load_run(p).ok
    lines = after.split(b"\n")[:-1]
    rec = json.loads(lines[2])
    rec["training_metrics"] = {"loss": 0.0}
    for mutated in (lines[:2] + [S.encode_line(rec)] + lines[3:],       # rewrite
                    lines[:3] + lines[4:],                              # delete
                    lines[:2] + [lines[3], lines[2]] + lines[4:]):      # reorder
        p.write_bytes(b"\n".join(mutated) + b"\n")
        assert load_run(p).chain_errors
        with pytest.raises(RunRecordError):
            read_run_record(p)


def test_no_writes_after_end_wrong_run_and_single_writer(tmp_path):
    p = write_fixture_run(tmp_path / "run_record.jsonl", end=True)
    with pytest.raises(RunRecordError):
        RunRecordWriter(p, "fx-ppo-s0", resume=True)
    with pytest.raises(RunRecordError):
        RunRecordWriter(p, "fx-ppo-s0")                              # exists, no resume
    q = write_fixture_run(tmp_path / "q.jsonl", end=False)
    with pytest.raises(RunRecordError):
        RunRecordWriter(q, "another-run", resume=True)
    w = RunRecordWriter(q, "fx-ppo-s0", resume=True, durable=False)
    with pytest.raises(RunRecordError):
        RunRecordWriter(q, "fx-ppo-s0", resume=True)                 # locked by the first writer
    w.close()


def test_torn_tail_is_reported_and_resume_continues(tmp_path):
    p = write_fixture_run(tmp_path / "run_record.jsonl", end=False)
    with open(p, "ab") as f:
        f.write(b'{"schema":"crucible6.run_record","record_')       # crash mid-write
    run = load_run(p)
    assert run.torn_lines and not run.chain_errors and run.status == "IN PROGRESS"
    with pytest.raises(RunRecordError):
        read_run_record(p)                                          # strict reader: truncated last line
    w = RunRecordWriter(p, "fx-ppo-s0", resume=True, durable=False)
    w.write("run_end", termination_reason="error", **snapshot(1, 1))
    w.close()
    run = load_run(p)
    assert run.status == "FAILED" and not run.chain_errors and len(run.invalid_lines) == 1


def test_loader_is_read_only(tmp_path):
    write_fixture_run(tmp_path / "a" / "run_record.jsonl")
    write_fixture_run(tmp_path / "b" / "run_record.jsonl", run_id="fx-2")
    before = {f: (f.stat().st_mtime_ns, f.read_bytes()) for f in tmp_path.rglob("*") if f.is_file()}
    runs = load_tree([tmp_path])
    assert len(runs) == 2 and all(r.ok for r in runs)
    after = {f: (f.stat().st_mtime_ns, f.read_bytes()) for f in tmp_path.rglob("*") if f.is_file()}
    assert before == after
