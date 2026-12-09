"""Mode B universe: exact experience accounting (docs/UNIVERSE_MODE_B.md section 6; RECOVERY_DIRECTIVE 14). Every
counter is checked against an independent recount from the replayed main line. Software evidence only."""
from __future__ import annotations

import json

import numpy as np
import pytest

from crucible6.kernel.store import RunStore
from crucible6.telemetry.loader import load_run
from crucible6.universe import Universe, make_step
from crucible6.universe.branch import Evaluator
from crucible6.universe.runner import MAIN

from universe_helpers import tiny_spec

TICKS = 320


def recount(root) -> dict:
    """Independent recount: replay the logged actions from tick 0 with the reference step and count, per slot, the
    ticks it was alive at the start (active transitions), births and deaths (from consecutive states), and per
    rollout window whether the slot had any active row."""
    with RunStore(root / "store", MAIN) as st:
        cfg = st.cfg
        step = make_step(cfg, "ref")
        state = st.load(st.checkpoints()[0]["state_sha"])
        acts = st.actions(0, st.head_tick)
        params = st.params
    A = cfg.n_agents
    valid = np.zeros((acts.shape[0], A), bool)
    births = np.zeros(A, np.int64)
    deaths = np.zeros(A, np.int64)
    for t in range(acts.shape[0]):
        a0 = np.asarray(state["agent_alive"]) > 0
        valid[t] = a0
        state, ev = step(cfg, params, state, acts[t])
        a1 = np.asarray(state["agent_alive"]) > 0
        births += ~a0 & a1
        deaths += a0 & ~a1
        assert np.array_equal(~a0 & a1, np.asarray(ev["born"]) > 0)
        assert np.array_equal(a0 & ~a1, np.asarray(ev["died"]) > 0)
    return {"valid": valid, "births": births, "deaths": deaths, "ticks": acts.shape[0], "A": A}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = {}
    for newborn in ("inherit", "newcomer"):
        root = tmp_path_factory.mktemp(newborn) / "u"
        u = Universe.create(root, tiny_spec(newborn=newborn))
        assert u.run(TICKS) == "paused"
        out[newborn] = (root, u.acct.snapshot(), u.spec)
        u.close()
    return out


@pytest.mark.parametrize("newborn", ["inherit", "newcomer"])
def test_counts_equal_an_independent_recount(runs, newborn):
    root, snap, spec = runs[newborn]
    rc = recount(root)
    A, T = rc["A"], rc["ticks"]
    assert snap["world_ticks"] == T == TICKS and snap["slot_steps"] == T * A
    assert snap["agent_environment_transitions"] == int(rc["valid"].sum())
    assert snap["inactive_slot_steps"] == T * A - int(rc["valid"].sum())
    assert snap["slots"]["active"] == rc["valid"].sum(0).tolist()
    assert snap["slots"]["births"] == rc["births"].tolist()
    assert snap["slots"]["deaths"] == rc["deaths"].tolist()
    assert int(rc["deaths"].sum()) > 0 and int(rc["births"].sum()) > 0        # turnover happened
    minds = snap["minds"]
    pop = snap["population"]["all"]
    for k in ("active", "consumed", "discarded", "updates", "gradient_updates", "replayed", "bodies"):
        assert pop[k] == sum(m[k] for m in minds.values())
    assert pop["active"] == snap["agent_environment_transitions"]             # every active row belongs to a mind
    epochs = int(spec.ppo_hparams().update_epochs)
    R = spec.rollout
    for m in minds.values():
        if m["kind"] == "random":
            assert m["consumed"] == m["updates"] == m["gradient_updates"] == m["replayed"] == 0
            continue
        assert m["consumed"] + m["discarded"] == m["active"]                   # at an update boundary nothing pends
        assert m["gradient_updates"] == m["updates"] * epochs                  # one sequence per independent group
        assert m["replayed"] == (epochs - 1) * m["consumed"]                   # never counted as new experience
    if newborn == "inherit":
        assert len(minds) == A
        for s in range(A):
            m = minds[str(snap["slot_mind"][s])]
            assert m["slot"] == s and m["bodies"] == 1 + int(rc["births"][s]) and m["retired_tick"] is None
            assert m["active"] == int(rc["valid"][:, s].sum()) and m["discarded"] == 0
            if m["kind"] == "ppo":                                             # updates = rollouts with experience
                assert m["updates"] == int(sum(rc["valid"][i:i + R, s].any() for i in range(0, T, R)))
    else:
        assert len(minds) == A + int(rc["births"].sum())                      # every birth brings a new mind
        retired = [m for m in minds.values() if m["retired_tick"] is not None]
        assert len(retired) == int(rc["births"].sum())
        assert all(m["bodies"] == 1 for m in minds.values())
        assert sorted(snap["slot_mind"]) == sorted(int(k) for k, m in minds.items() if m["retired_tick"] is None)


@pytest.mark.parametrize("newborn", ["inherit", "newcomer"])
def test_epoch_increments_sum_to_the_cumulative_counters(runs, newborn):
    root, snap, _ = runs[newborn]
    lines = [json.loads(x) for x in (root / "telemetry" / "universe_epochs.jsonl").read_text().splitlines()]
    assert [ln["end_tick"] for ln in lines] == list(range(32, TICKS + 1, 32))
    inc = [ln["experience"]["increment"] for ln in lines]
    for k in ("world_ticks", "agent_environment_transitions", "inactive_slot_steps"):
        assert sum(i[k] for i in inc) == snap[k]
    for k in ("active", "consumed", "updates", "gradient_updates", "replayed"):
        assert sum(i["population"]["all"][k] for i in inc) == snap["population"]["all"][k]
    per_mind: dict = {}
    for ln in lines:
        for mid, d in ln["experience"]["minds_increment"].items():
            per_mind[mid] = per_mind.get(mid, 0) + d["active"]
    assert per_mind == {mid: m["active"] for mid, m in snap["minds"].items() if m["active"]}
    assert sum(ln["population"]["births"] for ln in lines) == sum(snap["slots"]["births"])
    assert sum(ln["population"]["deaths"] for ln in lines) == sum(snap["slots"]["deaths"])


def test_run_record_carries_the_exact_counters(runs):
    root, snap, _ = runs["inherit"]
    run = load_run(root / "telemetry" / "run_record.jsonl")
    start = run.lines[0]
    assert run.ok and start["record_type"] == "run_start" and start["phase"] == "development"
    assert start["condition"] == "plain_persistent" and start["discovery_protocol"] is False
    prog = [r for r in run.lines if r["record_type"] == "progress"]
    lines = [json.loads(x) for x in (root / "telemetry" / "universe_epochs.jsonl").read_text().splitlines()]
    assert len(prog) == len(lines)
    for p, ln in zip(prog, lines):                                # each progress record = its epoch's counters
        assert p["experience"]["run"]["agent_environment_transitions"] == \
            ln["experience"]["cumulative"]["agent_environment_transitions"]
        assert p["experience"]["run"]["environment_ticks"] == ln["end_tick"]
    ck = [r for r in run.lines if r["record_type"] == "checkpoint"]
    assert ck[-1]["agent_environment_transitions"] == snap["agent_environment_transitions"]
    assert ck[-1]["experience"]["run"]["evaluation_transitions"] == 0


def test_branches_are_evaluation_transitions_never_experience(runs):
    root, snap, _ = runs["inherit"]
    ev = Evaluator(root)
    sha = ev.checkpoints()[-2]["state_sha"]
    rep = ev.compare(sha, {"kind": "removal", "mode": "unbond", "cells": [[0, 0]]}, horizon=32, policy="frozen")
    assert rep["evaluation_transitions"] > 0
    u = Universe.open(root)
    assert u.acct.snapshot() == snap                              # the main line's counters are untouched
    assert u.acct.step_counters()["evaluation_transitions"] == 0
    u.close()
