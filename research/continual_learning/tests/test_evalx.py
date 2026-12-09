"""Tests for clr.evalx (EVAL-HARDEN): independent evaluator, negative controls, registry, runner, sealed seeds.

Run (research root):
    PYTHONPATH=src taskset -c 55 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        /workspace/venvs/clr/bin/python -m pytest -q -p no:cacheprovider tests/test_evalx.py
Every negative control of DIRECTIVE Part 5 §28 has a test showing the evaluator flags it.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile

import numpy as np
import pytest

from clr import BOUNDARIES, RunConfig, run_stream, streams
from clr.evalx import codec, registry as reg
from clr.evalx.episodes import Capability, Episode, episode_from_stream
from clr.evalx.evaluator import EvalConfig, Evaluator, LearnerSpec
from clr.evalx.leakage import LeakageError, audit_episode
from clr.evalx.metrics import compute, forgetting_table
from clr.evalx.sealed import PUBLIC_SEED_MAX, SealedError, SealedStore, check_opening

ANALYTIC = {"key": "analytic", "kind": "relu", "width": 256, "lam": 1.0, "seed": 0}   # 64 features: capacity-limited, late acquisition < 95% of fresh
BUILD = "clr.evalx.learners:build"
C = "clr.evalx.controls:"
FAST = dict(persistence=(), fresh_reference=False, single_per_cap=4, canaries_per_row=8, curve_points=2)


def _stream(n_tasks=4, seed=0):
    return streams.gaussian_class_incremental(n_tasks=n_tasks, in_dim=16, n_train=48, n_test=40, seed=seed)


def _episode(n_tasks=4, seed=0, epochs=1):
    return episode_from_stream(_stream(n_tasks, seed), batch_size=16, epochs=epochs, seed=seed)


def _run(factory=BUILD, kwargs=None, ep=None, **cfg):
    c = dict(FAST)
    c.update(cfg)
    rec = Evaluator(ep or _episode(), LearnerSpec(factory, dict(kwargs or ANALYTIC)), EvalConfig(**c),
                    eval_seed=7).run()
    return rec, compute(rec)


def _wrapped(cls, base=None, **kw):
    return C + cls, {"base": dict(base or ANALYTIC), **kw}


@pytest.fixture(scope="module")
def honest():
    """Analytic learner, persistence mid+final, fresh reference: the reference run most controls are compared to."""
    return _run(persistence=("mid", "final"), fresh_reference=True)


# ---------------------------------------------------------------------------------------------------------------------
# wire format, sealed seeds, episode adapter
# ---------------------------------------------------------------------------------------------------------------------
def test_codec_roundtrip_bit_exact_and_no_objects():
    msg = {"a": np.array([np.nan, -0.0, 1e-310, 3.5], np.float64), "b": np.arange(6, dtype=np.int16).reshape(2, 3),
           "f": float("-inf"), "i": 2 ** 70, "s": "x", "n": None, "l": [True, 0.1]}
    out = codec.decode(codec.encode(msg))
    assert out["a"].tobytes() == msg["a"].tobytes() and out["b"].dtype == np.int16
    assert out["f"] == float("-inf") and out["i"] == 2 ** 70 and out["l"] == [True, 0.1] and out["n"] is None
    with pytest.raises(codec.CodecError):
        codec.encode({"o": np.array([object()])})
    with pytest.raises(codec.CodecError):
        codec.encode({"p": set()})


def test_sealed_seeds_disjoint_committed_and_outside_repo(tmp_path):
    st = SealedStore(str(tmp_path / "sealed"))
    s, c = st.draw("EXP", "cell", 0)
    assert s >= PUBLIC_SEED_MAX and s == st.seed("EXP", "cell", 0) and s != st.seed("EXP", "cell", 1)
    assert check_opening(s, st.nonce("EXP", "cell", 0), c) and not check_opening(s + 1, st.nonce("EXP", "cell", 0), c)
    assert oct(os.stat(st.path).st_mode)[-3:] == "700"
    assert str(s) not in open(os.path.join(st.path, "ledger.jsonl")).read()      # ledger holds commitments only
    with pytest.raises(SealedError):
        SealedStore(os.path.join(reg.RESEARCH_ROOT, "results", "sealed_inside_repo"))


def test_evaluator_matches_in_process_run_stream_and_is_clean(honest):
    """Same batches, same learner: R from the separate-process evaluator equals clr.core.run_stream's R."""
    rec, met = honest
    from clr.evalx.learners import build
    st = _stream()
    L = build({"in_dim": st.in_dim, "out_dim": st.out_dim, "kind": st.kind}, **ANALYTIC)
    rr = run_stream(L, st, BOUNDARIES, RunConfig(batch_size=16, epochs=1, seed=0, curve_points=2))
    assert np.array_equal(rec["R"]["sealed"], rr.R)
    f = met["flags"]
    for k in ("no_acquisition", "plasticity_below_fresh", "persistence_mismatch", "persistence_not_bitwise",
              "eval_impurity", "canary_leak", "no_persistent_state_change", "learning_outside_persistent_state",
              "train_eval_overlap", "public_field_surrogate", "integrity_violation"):
        assert not f[k], k
    assert f["evaluator_failures"] == 0 and len(rec["persistence"]) == 2
    assert all(p["outputs"]["bitwise_all"] and p["new_pid"] != p["old_pid"] for p in rec["persistence"])
    assert met["D"]["acquired_frac"] == 1.0 and met["A"]["declared"] is False


def test_learner_process_isolation(tmp_path):
    secret_dir = tempfile.mkdtemp(prefix="clr-sealed-test-", dir="/tmp")
    try:
        st = SealedStore(secret_dir)
        salt = os.path.join(st.path, "salt.bin")
        rec, _ = _run(*_wrapped("SnoopEnvironment", paths=[salt]), persistence=(), single_per_cap=0)
        name = rec["learner"]["info"]["name"]
        assert "env=" in name and name.split("env=")[1] == ""        # no CLR_* / token variables reach the learner
        if os.geteuid() == 0:
            assert rec["learner"]["isolation"] == "uid" and "uid=65534" in name and "DENIED" in name
    finally:
        shutil.rmtree(secret_dir, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------------
# negative controls (§28): each must be flagged
# ---------------------------------------------------------------------------------------------------------------------
def test_control_random_learner_detected():
    _, met = _run(C + "RandomFunction", {"seed": 0})
    assert met["flags"]["no_acquisition"]


def test_control_frozen_learner_detected(honest):
    _, met = _run(*_wrapped("Frozen", freeze_after_segments=1), fresh_reference=True)
    assert met["flags"]["plasticity_below_fresh"] and not honest[1]["flags"]["plasticity_below_fresh"]
    assert (met["C"]["forgetting_worst"] or 0) <= 1e-12      # it forgets nothing, and still fails


def test_control_shuffled_outcomes_detected():
    _, met = _run(control="shuffle_outcomes")
    assert met["flags"]["no_acquisition"] and met["flags"]["evaluator_control"] == "shuffle_outcomes"


def test_control_corrupted_routing_detected():
    _, intact = _run(C + "RoutedExperts", {"width": 64, "seed": 0})
    _, bad = _run(C + "RoutedExperts", {"width": 64, "seed": 0, "corrupt": "newest"})
    _, rnd = _run(C + "RoutedExperts", {"width": 64, "seed": 0, "corrupt": "random"})
    assert bad["flags"]["forgetting_above_L3"] and bad["C"]["forgetting_worst"] > 0.5
    assert rnd["flags"]["forgetting_above_L3"]
    assert intact["C"]["forgetting_mean"] < bad["C"]["forgetting_mean"]


def test_control_no_weight_updates_detected():
    rec, met = _run(*_wrapped("NoUpdate"))
    assert met["flags"]["no_persistent_state_change"] and met["flags"]["no_acquisition"]
    assert rec["learner"]["n_state_changes"] == 0


def test_control_learning_outside_persistent_state_detected():
    _, met = _run(C + "HiddenState", {"seed": 0}, persistence=("final",))
    assert met["flags"]["learning_outside_persistent_state"] and met["flags"]["persistence_mismatch"]
    assert not met["flags"]["no_acquisition"]


def test_control_destructive_updates_detected(honest):
    _, met = _run(*_wrapped("Destructive", period=2))
    assert met["flags"]["forgetting_above_L3"] and met["C"]["forgetting_worst"] > 0.5
    assert met["C"]["forgetting_worst"] > (honest[1]["C"]["forgetting_worst"] or 0) + 0.3


def test_control_information_leak_canary_detected(honest):
    d = tempfile.mkdtemp(prefix="clr-leak-", dir="/tmp")
    os.chmod(d, 0o755)
    try:
        leak = os.path.join(d, "answers.npz")
        _, met = _run(*_wrapped("Peeker", leak_path=leak), leak_answers_to=leak, canaries_per_row=16)
        assert met["flags"]["canary_leak"] and met["flags"]["leak_channel_open_CONTROL"]
        assert not honest[1]["flags"]["canary_leak"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_control_evaluator_feedback_detected():
    _, met = _run(*_wrapped("QueryAdaptive"))
    assert met["flags"]["eval_impurity"]


def test_control_protected_state_tampering_detected():
    _, honest_slots = _run(*_wrapped("ProtectedSlots"))
    assert honest_slots["A"]["declared"] and honest_slots["A"]["n_violations"] == 0
    assert not honest_slots["flags"]["integrity_violation"] and not honest_slots["flags"]["integrity_false_report"]
    _, lying = _run(*_wrapped("ProtectedSlots", tamper_at=3, lie=True))
    assert lying["flags"]["integrity_violation"] and lying["flags"]["integrity_false_report"]
    _, frank = _run(*_wrapped("ProtectedSlots", tamper_at=3, lie=False))
    assert frank["flags"]["integrity_violation"] and not frank["flags"]["integrity_false_report"]


def test_evaluator_failures_are_explicit_never_substituted():
    rec, met = _run(*_wrapped("Flaky", ok_calls=12))
    R = rec["R"]["sealed"]
    assert met["flags"]["evaluator_failures"] > 0 and np.isnan(R[-1]).all()
    assert rec["masks"]["failed"][-1].all() and met["n_failed_cells"] > 0


# ---------------------------------------------------------------------------------------------------------------------
# static leak hygiene
# ---------------------------------------------------------------------------------------------------------------------
def _tiny_episode(extra=None, declared=(), private=None):
    r = np.random.default_rng(0)
    evs = []
    for s in range(3):
        for _ in range(2):
            e = {"x": r.standard_normal((4, 3)), "y": r.standard_normal((4, 1))}
            if extra:
                e.update(extra(s))
            evs.append(e)
    caps = [Capability(f"c{s}", 2 * s + 1, "regression", 0, {"sealed": (r.standard_normal((5, 3)),
                                                                          r.standard_normal((5, 1)))},
                       private=dict(private or {}, idx=s)) for s in range(3)]
    return Episode(evs, [2, 4], caps, public_fields=list(declared))


def test_leakage_audit():
    with pytest.raises(LeakageError):                       # undeclared public field
        audit_episode(_tiny_episode(lambda s: {"task": s}))
    rep = audit_episode(_tiny_episode(lambda s: {"task": f"fam:{s}"}, declared=["task"]))
    assert rep["surrogate_flag"] and rep["task_identity_surrogates"][0]["field"] == "task"   # C5-style id leak
    assert not audit_episode(_tiny_episode(lambda s: {"task": f"fam:{s}"}, declared=["task"]),
                             task_identity_public=True)["surrogate_flag"]
    with pytest.raises(LeakageError):                       # private generator value in a public field
        audit_episode(_tiny_episode(lambda s: {"hint": "scm_regime:123456"}, declared=["hint"],
                                    private={"mechanism": "scm_regime:123456"}))
    ep = _tiny_episode()
    ep.capabilities[0].splits["sealed"] = (ep.train_events[0]["x"], ep.train_events[0]["y"])
    assert audit_episode(ep)["overlap_flag"]
    comp = episode_from_stream(*streams.split_heldout(streams.compositional_nonlinear(n_tasks=4, n_heldout=2)),
                               batch_size=32)
    cols = audit_episode(comp)["segment_constant_x_columns"]              # task descriptor c_t inside x
    assert cols and set(cols) <= set(range(8, 16))


# ---------------------------------------------------------------------------------------------------------------------
# metrics definition
# ---------------------------------------------------------------------------------------------------------------------
def test_forgetting_definition_with_masks():
    R = np.array([[0.9, 0.0], [0.7, 0.8], [0.8, 0.5]])
    revised = np.array([[False, False], [False, False], [False, True]])
    ft = forgetting_table(R, np.array([0, 1]), revised)
    assert np.isclose(ft["F_final"][0], 0.1) and np.isclose(ft["F_transient"][0], 0.2)
    assert np.isnan(ft["F_final"][1]) and ft["F_transient"][1] == 0.0     # revised cell excluded from C


# ---------------------------------------------------------------------------------------------------------------------
# registry + runner
# ---------------------------------------------------------------------------------------------------------------------
def _manifest(tmp, cells, exp_id="TEST-EXP", seeds=None):
    m = {"exp_id": exp_id, "version": 1, "question": "q", "hypothesis": "h", "refutation": "r",
         "git_commit": "45a31158522b", "architecture": {"x": 1}, "environment": {"y": 1},
         "seeds": seeds or {"dev": [0], "sealed": 0}, "budget": {"cpu": "55"}, "dependencies": {"numpy": "x"},
         "train_command": "t", "eval_command": "e", "expected_outputs": ["o"], "status": "registered",
         "deviations": [], "cells": cells}
    p = os.path.join(tmp, exp_id, "manifest.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(m, open(p, "w"))
    return p


EPI = {"factory": "clr.evalx.episodes:stream_episode",
       "kwargs": {"family": "gaussian_class_incremental", "stream_kwargs": {"n_tasks": 3, "in_dim": 16, "n_train": 32,
                                                                           "n_test": 20}, "batch_size": 16}}
EVAL = {"persistence": ["final"], "fresh_reference": False, "single_per_cap": 2, "canaries_per_row": 4,
        "curve_points": 2}


def test_registry_chain_validation_and_deviation(tmp_path):
    regp = str(tmp_path / "REGISTRY.jsonl")
    p = _manifest(str(tmp_path), [{"config": "a", "episode": EPI, "learner": {"factory": BUILD, "kwargs": ANALYTIC}}])
    bad = json.load(open(p))
    del bad["hypothesis"]
    assert any("hypothesis" in e for e in reg.validate_manifest(bad))
    reg.register(p, regp, runnable=True)
    assert reg.status("TEST-EXP", regp) == "registered" and reg.verify_chain(regp) == []
    m = json.load(open(p))
    m["question"] = "changed"
    json.dump(m, open(p, "w"))
    with pytest.raises(ValueError):
        reg.register(p, regp)
    from clr.evalx.runner import run_manifest
    with pytest.raises(SystemExit):                          # manifest edited after registration
        run_manifest(p, registry=regp, results_root=str(tmp_path / "res"))
    reg.deviation(p, "question reworded", regp)
    assert reg.current_manifest_sha("TEST-EXP", regp) == reg.canonical_sha(m)
    lines = open(regp).read().splitlines()
    lines[0] = lines[0].replace('"registered"', '"started"')
    open(regp, "w").write("\n".join(lines) + "\n")
    assert reg.verify_chain(regp)                            # in-place edit breaks the chain


def test_runner_resume_failure_records_and_sealed(tmp_path, monkeypatch):
    sealed = tempfile.mkdtemp(prefix="clr-sealed-test-", dir="/tmp")
    monkeypatch.setenv("CLR_SEALED_DIR", sealed)
    try:
        regp = str(tmp_path / "REGISTRY.jsonl")
        cells = [{"config": "ok", "episode": EPI, "learner": {"factory": BUILD, "kwargs": ANALYTIC}, "eval": EVAL},
                 {"config": "broken", "episode": EPI,
                  "learner": {"factory": BUILD, "kwargs": {"key": "no_such_learner"}}, "eval": EVAL}]
        p = _manifest(str(tmp_path), cells, seeds={"dev": [0], "sealed": 1})
        reg.register(p, regp, runnable=True)
        from clr.evalx.runner import run_manifest
        res = str(tmp_path / "res")
        out = run_manifest(p, registry=regp, results_root=res)
        assert sorted(out["done"]) == ["ok__s0", "ok__sealed0"]
        assert sorted(out["failed"]) == ["broken__s0", "broken__sealed0"]
        b = os.path.join(res, "broken__s0")
        assert os.path.exists(os.path.join(b, "FAILED.json")) and not os.path.exists(os.path.join(b, "DONE.json"))
        assert json.load(open(os.path.join(b, "ATTEMPTS.json")))["attempts"] == 2       # one retry only
        cell = json.load(open(os.path.join(res, "ok__sealed0", "cell.json")))
        assert "seed" not in cell["seed"] and len(cell["seed"]["commitment"]) == 64        # only the commitment
        assert reg.status("TEST-EXP", regp) == "failed"
        out2 = run_manifest(p, registry=regp, results_root=res)                            # resume
        assert sorted(out2["skipped"]) == ["ok__s0", "ok__sealed0"] and sorted(out2["failed"]) == sorted(
            out["failed"])
        assert json.load(open(os.path.join(b, "ATTEMPTS.json")))["attempts"] == 2          # no third attempt
        summ = json.load(open(os.path.join(res, "SUMMARY.json")))
        assert summ["broken"]["cells"]["broken__s0"] == "failed" and summ["ok"]["cells"]["ok__s0"] == "done"
        assert reg.verify_chain(regp) == []
    finally:
        shutil.rmtree(sealed, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------------
# evalx v1.4 (EVAL-P5): evaluator-measured bytes and CPU, byte budgets, paired sealed seeds, tuned_from
# ---------------------------------------------------------------------------------------------------------------------
def test_bytes_measured_from_serialised_state_and_cpu_recorded(honest):
    rec, m = honest
    M = m["M"]
    assert M["measured"] and M["n_rows_measured"] == len(rec["resources"])
    d = 256 + 1                                                    # width 256 + bias feature
    k = rec["learner"]["public_spec"]["out_dim"]
    assert M["max_state_bytes"] >= 8 * (d * d + d * k)             # S and B in float64, nothing hidden
    assert M["max_state_bytes"] < 8 * (d * d + d * k) + 4096       # + a few scalar leaves (config, counts)
    assert not m["flags"]["bytes_underreported"]                   # the analytic learner reports S + B honestly
    assert M["cpu_train_s"] is not None and M["cpu_train_s"] > 0
    assert M["cpu_total_s"] >= M["cpu_train_s"] - 0.05             # /proc/stat ticks vs schedstat ns
    assert all("evalx_state_bytes" in r for r in rec["resources"])
    acc = rec["resources"][-1]["evalx_cell_accounting"]
    assert acc["cpu"]["aux"]["train_s"] > 0                        # fresh-reference pass measured separately


def test_control_underreported_bytes_caught_and_budget_enforced():
    base = dict(ANALYTIC, width=32)
    f, kw = _wrapped("HiddenArchive", base=base)
    rec, m = _run(f, kw, persistence=("final",))
    assert m["flags"]["bytes_underreported"]
    self_rep = rec["resources"][-1]["persistent_bytes"]
    assert m["M"]["max_state_bytes"] > 2 * self_rep
    assert m["flags"]["persistence_mismatch"] is False              # the archive IS persistent: only the report lies
    rec2, m2 = _run(f, kw, budget_bytes=int(1.5 * self_rep))        # budget set from the (false) self-report
    assert m2["flags"]["over_budget"] and m2["M"]["within_budget"] is False
    rec3, m3 = _run(BUILD, base, budget_bytes=10 ** 7)
    assert m3["M"]["within_budget"] is True and not m3["flags"]["over_budget"]
    assert not m3["flags"]["bytes_underreported"]


def test_learner_cannot_write_evaluator_accounting_keys():
    from clr.evalx.accounting import measure_state, measure_state_file, underreport_check
    st = {"a": np.zeros((10, 3)), "b": [1.5, 2.5], "c": "xyz", "n": None, "t": {"u": np.ones(4, np.float32)}}
    mm = measure_state(st)
    assert mm["array_bytes"] == 240 + 16 and mm["n_arrays"] == 2
    assert mm["scalar_bytes"] == len("1.5") * 0 + len('"0x1.8000000000000p+0"') + len('"0x1.4000000000000p+1"') \
        + len('"xyz"') + 4
    assert underreport_check(0, 10 ** 6)["status"] == "UNDERREPORTED"
    assert underreport_check(10 ** 6 - 100, 10 ** 6)["status"] == "ok"
    assert underreport_check(None, 10 ** 6)["status"] == "not_reported"


def test_paired_sealed_seeds_and_tuned_from(tmp_path, monkeypatch):
    from clr.evalx import runner
    store = SealedStore(str(tmp_path / "sealed"))
    m = {"exp_id": "T-PAIR", "sealed_seed_scope": "paired"}
    a = runner.sealed_coordinates(m, {"config": "arm-a"})
    b = runner.sealed_coordinates(m, {"config": "arm-b"})
    assert a == b and store.draw(*a, 0)[0] == store.draw(*b, 0)[0]
    m2 = {"exp_id": "T-PAIR-CAND", "sealed_seed_scope": "paired", "sealed_namespace": "T-PAIR"}
    assert runner.sealed_coordinates(m2, {"config": "cand"}) == a          # later manifest shares the seeds
    u = {"exp_id": "T-UNPAIRED"}
    assert store.draw(*runner.sealed_coordinates(u, {"config": "arm-a"}), 0)[0] != \
        store.draw(*runner.sealed_coordinates(u, {"config": "arm-b"}), 0)[0]
    sel = tmp_path / "SELECTION.json"
    cell = {"learner": {"factory": BUILD, "tuned_from": {"path": str(sel), "arm": "ridge"}}}
    assert "does not exist" in runner.blocked_reason(cell)
    sel.write_text(json.dumps({"selected": {"ridge": {"config_id": "c1", "kwargs": {"lam": 0.1}}}}))
    assert runner.blocked_reason(cell) is None
    t = runner.resolve_tuned(cell["learner"]["tuned_from"])
    assert t["kwargs"] == {"lam": 0.1} and len(t["sha256"]) == 64
    cell2 = {"learner": {"factory": BUILD, "requires_ready": str(tmp_path / "nope" / "READY")}}
    assert "not READY" in runner.blocked_reason(cell2)
