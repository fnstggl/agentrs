"""Acceptance E12 evidence: a run killed with SIGKILL at arbitrary points (mid-tick, between a chunk's payload and its
record, between a checkpoint's blobs and its record, from outside at a random moment) and then re-invoked with the
same command finishes with the same final state hash as an uninterrupted run, writes byte-identical logs and
checkpoint records, and the resumed run replays and verifies end to end. The job runs in a separate process with
durable (fsynced) writes and a stateful learner whose state is checkpointed beside the world."""
import hashlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from crucible6.kernel.store import RunStore
from crucible6.kernel.testing import dummy_step

SRC = Path(__file__).resolve().parents[1] / "src"
N_TICKS = 400

JOB = textwrap.dedent('''
    import json, os, signal, sys, time
    from crucible6.kernel import store as st, runner
    from crucible6.kernel.testing import CounterLearner, dummy_step, dummy_world, small_config

    root, run_id, n_ticks, crash, world = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
    if world == "dummy":
        cfg = small_config(agent_energy_init=100000)
        params, s0 = dummy_world(cfg, 7)
        step, ckpt, chunk = dummy_step, 100, 25
    else:
        from crucible6.config import WorldConfig
        cfg = WorldConfig()
        params, s0 = runner.generate_world(cfg, 7)
        step, ckpt, chunk = st.resolve_step("ref"), 40, 16
    L = CounterLearner(cfg, 5)

    def die():
        os.kill(os.getpid(), signal.SIGKILL)

    policy = L.act
    if crash.startswith("tick:"):
        T = int(crash.split(":")[1])
        def policy(state):
            if int(state["tick"]) == T:
                die()
            return L.act(state)
    elif crash.startswith("stage:"):
        name, k = crash.split(":", 1)[1].rsplit(":", 1)
        k, seen = int(k), [0]
        def hook(stage):
            if stage == name:
                seen[0] += 1
                if seen[0] == k:
                    die()
        st._FAULT_HOOK = hook
    elif crash == "slow":
        def policy(state):
            time.sleep(0.003)
            return L.act(state)

    store = st.RunStore(root, run_id)
    res = runner.run(cfg, 7, policy, n_ticks, store, checkpoint_every=ckpt, trace_level=3, step_fn=step,
                     params=params, state0=s0, chunk_ticks=chunk, save_learner=L.save, load_learner=L.load)
    print(json.dumps({"tick": res.tick, "sha": res.sha, "resumed_from": res.resumed_from,
                      "history": res.history_digest}))
''')


def _job(tmp: Path, root: Path, run_id: str, crash: str, n=N_TICKS, world="dummy", popen=False):
    script = tmp / "e12_job.py"
    if not script.exists():
        script.write_text(JOB)
    env = dict(os.environ, PYTHONPATH=str(SRC))
    cmd = [sys.executable, str(script), str(root), run_id, str(n), crash, world]
    if popen:
        return subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)


def _tree(path: Path):
    return {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(path.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e12base")
    r = _job(tmp, tmp / "store", "e12", "none")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    rd = tmp / "store" / "runs" / "e12"
    return out, _tree(rd / "log"), _tree(rd / "checkpoints")


CRASHES = [
    "tick:237",                              # inside the policy, mid-chunk, between checkpoints
    "stage:append:hashes_written:5",         # chunk payload on disk, record not yet written
    "stage:append:committed:4",              # chunk up to tick 100 committed, checkpoint 100 not yet recorded
    "stage:checkpoint:blobs_written:3",      # checkpoint 200 blobs written, record not yet written
    "stage:checkpoint:committed:2",          # right after checkpoint 100 is committed
]


@pytest.mark.parametrize("crash", CRASHES)
def test_resume_after_sigkill_reaches_same_final_hash(tmp_path, baseline, crash):
    base, base_log, base_ck = baseline
    root = tmp_path / "store"
    r1 = _job(tmp_path, root, "e12", crash)
    assert r1.returncode == -signal.SIGKILL, (r1.returncode, r1.stderr)
    r2 = _job(tmp_path, root, "e12", "none")
    assert r2.returncode == 0, r2.stderr
    out = json.loads(r2.stdout.strip().splitlines()[-1])
    assert out["tick"] == N_TICKS and out["sha"] == base["sha"] and out["history"] == base["history"]
    assert out["resumed_from"] is not None and out["resumed_from"] < N_TICKS
    rd = root / "runs" / "e12"
    assert _tree(rd / "log") == base_log
    assert _tree(rd / "checkpoints") == base_ck
    s = RunStore(root, "e12")
    rep = s.verify(dummy_step)
    assert rep["to_tick"] == N_TICKS and rep["tick_hashes"] == N_TICKS


def test_resume_after_external_sigkill(tmp_path, baseline):
    base, base_log, base_ck = baseline
    root = tmp_path / "store"
    p = _job(tmp_path, root, "e12", "slow", popen=True)
    logd = root / "runs" / "e12" / "log"
    t0 = time.time()
    while time.time() - t0 < 120 and p.poll() is None:
        if logd.is_dir() and len([x for x in logd.glob("*.json") if not x.name.startswith(".")]) >= 7:
            break
        time.sleep(0.01)
    p.send_signal(signal.SIGKILL)
    p.wait(timeout=60)
    assert p.returncode == -signal.SIGKILL
    r2 = _job(tmp_path, root, "e12", "none")
    assert r2.returncode == 0, r2.stderr
    out = json.loads(r2.stdout.strip().splitlines()[-1])
    assert out["sha"] == base["sha"] and out["tick"] == N_TICKS
    assert _tree(root / "runs" / "e12" / "log") == base_log
    assert _tree(root / "runs" / "e12" / "checkpoints") == base_ck
    RunStore(root, "e12").verify(dummy_step)


def test_repeated_crashes_then_resume(tmp_path, baseline):
    base, base_log, _ = baseline
    root = tmp_path / "store"
    for crash in ("stage:checkpoint:blobs_written:1", "tick:60", "stage:append:actions_written:3", "tick:330",
                  "stage:append:committed:2"):
        r = _job(tmp_path, root, "e12", crash)
        assert r.returncode == -signal.SIGKILL, (crash, r.stderr)
    r = _job(tmp_path, root, "e12", "none")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout.strip().splitlines()[-1])["sha"] == base["sha"]
    assert _tree(root / "runs" / "e12" / "log") == base_log
