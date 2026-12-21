"""Practice mode of the Level D protocol with invention (swm2.ws.practice_box): a learner started from a checkpoint
whose memory already holds failed tasks requests invention only for PRACTICE failures, continues the round numbering,
and keeps practice positions in its stream log. No network, no API, no sandbox needed (in-process, forked wakes)."""
import json

import numpy as np
import pytest

from swm2.ws import invent
from swm2.ws.data import Task
from swm2.ws.invent import InventionSet, save_ckpt, uninstall_all
from swm2.ws.invent_box import stub_record
from swm2.ws.learner import Config, WakeSleepLearner
from swm2.ws.practice_box import EXIT_REQUEST, Practice


@pytest.fixture(autouse=True)
def _clean_dsl():
    uninstall_all()
    invent.reset_guard_stats()
    yield
    uninstall_all()


def _noise_task(uid, rng, alt=False):
    """Random input -> unrelated random output: no program at a tiny budget."""
    def g(h, w):
        return rng.integers(0, 10, size=(h, w)).astype(np.int8)
    tr = [(g(4, 5), g(3, 3)) for _ in range(2)]
    t = {"uid": uid, "train": [[i.tolist(), o.tolist()] for i, o in tr], "test_in": [g(4, 5).tolist()]}
    if alt:
        t["alt"] = [[[g(4, 5).tolist(), g(3, 3).tolist()] for _ in range(2)]]
    return t


def test_practice_requests_only_practice_failures(tmp_path):
    rng = np.random.default_rng(0)
    box = tmp_path / "box"
    box.mkdir()
    # start state: a learner whose memory holds 3 failed pre-practice tasks
    L = WakeSleepLearner(Config(budget=200, time_limit=30, n_dreams=20))
    for k in range(3):
        d = _noise_task(f"e{k:012d}", rng)
        t = Task(d["uid"], [np.asarray(i, np.int8) for i, _ in d["train"]],
                 [np.asarray(o, np.int8) for _, o in d["train"]], [np.asarray(d["test_in"][0], np.int8)])
        L.memory.append({k2: v for k2, v in stub_record(t, 200, "x", 0).items()})
    save_ckpt(box / "start.pkl.gz", L, InventionSet(), {"E": 0})
    prac = [_noise_task(f"t{k:012x}", rng, alt=True) for k in range(4)]
    (tmp_path / "exp.json").write_text(json.dumps({"tasks": prac}))
    (box / "run.json").write_text(json.dumps({
        "n": 4, "budget": 200, "sleep_every": 4, "invent_every": 4, "invent": True, "ckpts": [0, 4], "workers": 1,
        "seed": 0, "n_dreams": 20, "clusters": 4, "neighbours": 2, "inputs": str(tmp_path / "exp.json"),
        "task_timeout": 120.0, "gate": {"budget": 200, "wide_budget": 200, "wide_n": 24, "min_tasks": 2},
        "probation": True, "repair_turns": 2, "design": "v3", "round0": 7, "lookup": None}))
    rc = Practice(box).run()
    assert rc == EXIT_REQUEST
    req = json.loads((box / "req_8.json").read_text())             # round numbering continues after round0 = 7
    assert req["round"] == 8 and req["E"] == 4
    uids = [u for c in req["clusters"] for u in c["uids"]]
    assert uids and set(uids) <= {t["uid"] for t in prac}           # never a pre-practice memory task
    lines = [json.loads(l) for l in (box / "stream.jsonl").open()]
    assert lines[0]["type"] == "practice_start" and lines[0]["base"] == 3 and lines[0]["round0"] == 7
    assert [l["pos"] for l in lines if l["type"] == "task"] == [1, 2, 3, 4]
    assert (box / "ckpt_E0.pkl.gz").exists() and (box / "probation_8.json").exists()
    # the trusted side answers with nothing usable; the round is gated, then the stream completes
    (box / "resp_8.json").write_text(json.dumps({"kind": "invent_response", "round": 8, "proposals": [
        {"pid": "r8c0s0", "cid": 0, "sample": 0, "status": "failed", "fail_reason": "no_block", "fn_name": None,
         "args": None, "ret": None, "doc": "", "source": None}]}))
    rc = Practice(box).run()
    assert rc == 0
    v = json.loads((box / "verdicts_8.json").read_text())
    assert [x["reason"] for x in v["verdicts"]] == ["teacher:no_block"]
    assert (box / "ckpt_E4.pkl.gz").exists()
