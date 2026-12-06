"""Kernel persistence on real generated worlds with the reference backend: replay equals the original run bit for
bit, forged actions are caught at the exact tick, counterfactual forks, and SIGKILL + resume (E12) on the default
32x32 / 4-agent world."""
import json
import signal

import numpy as np
import pytest

from crucible6.config import ChemistryBudget, WorldConfig
from crucible6.kernel import canon, runner
from crucible6.kernel.store import ReplayDivergence, RunStore, resolve_step

ref = pytest.importorskip("crucible6.ref")
gen = pytest.importorskip("crucible6.gen")

from test_kernel_resume import _job, _tree  # noqa: E402
from test_kernel_store import rewrite_chunk_actions, same_state  # noqa: E402
from crucible6.kernel.testing import hash_policy  # noqa: E402

CONFIGS = {
    "default": WorldConfig(),
    "small_rich": WorldConfig(height=16, width=16, n_agents=6,
                              chemistry=ChemistryBudget(n_atoms=4, n_species=8, n_reactions=12)),
}


@pytest.fixture(scope="module", params=[("default", 7), ("default", 21), ("small_rich", 3)],
                ids=lambda p: f"{p[0]}-s{p[1]}")
def world(request):
    name, seed = request.param
    cfg = CONFIGS[name]
    params, s0, info = runner.generate_world(cfg, seed, with_info=True)
    return cfg, seed, params, s0


def _mem(cfg, params, s0, policy, n):
    states, evs, s = [s0], [], s0
    for _ in range(n):
        s, e = ref.step(cfg, params, s, policy(s))
        states.append(s)
        evs.append(e)
    return states, evs


def test_replay_real_world_bit_for_bit(tmp_path, world):
    cfg, seed, params, s0 = world
    n = 240
    pol = hash_policy(cfg, 11)
    store = RunStore(tmp_path, "w", durable=False)
    res = runner.run(cfg, seed, pol, n, store, checkpoint_every=80, trace_level=3, backend="ref",
                     params=params, state0=s0, chunk_ticks=32)
    states, evs = _mem(cfg, params, s0, pol, n)
    assert same_state(res.state, states[n])
    rep = store.verify()
    assert rep["tick_hashes"] == n and rep["checkpoints"] == 3
    sha0 = store.checkpoints()[0]["state_sha"]
    for t in (1, 50, 80, 199, 240):
        assert same_state(store.replay(sha0, t), states[t])
    assert store.tick_hashes(0, n) == [canon.state_hash(states[t], cfg) for t in range(1, n + 1)]
    rec_ev = store.events(0, n)
    for t in (0, 33, 239):
        assert all(np.array_equal(rec_ev[k][t], np.asarray(evs[t][k])) for k in evs[t])
    # the world conserved energy and atoms over the recorded run (contract 3.4), checked on the replayed state
    assert ref.invariants(cfg, params, s0, store.replay(sha0, n))["ok"]
    # the manifest identifies the world
    m = store.manifest
    assert m["spec_hash"] == cfg.spec_hash(seed) and m["params_hash"] == canon.params_hash(params, cfg)


def test_forged_action_caught_at_exact_tick_real_world(tmp_path, world):
    cfg, seed, params, s0 = world
    pol = hash_policy(cfg, 5)
    store = RunStore(tmp_path, "w", durable=False)
    runner.run(cfg, seed, pol, 120, store, checkpoint_every=60, trace_level=3, backend="ref", params=params,
               state0=s0, chunk_ticks=20)
    states, _ = _mem(cfg, params, s0, pol, 120)
    t = 45
    agent = int(np.flatnonzero(states[t]["agent_alive"])[0])
    rewrite_chunk_actions(store, "w", t, agent=agent)
    with pytest.raises(ReplayDivergence) as ei:
        store.verify()
    assert ei.value.tick == t + 1 and ei.value.kind == "tick_hash" and ei.value.last_verified_tick == t


def test_counterfactual_fork_real_world(tmp_path, world):
    cfg, seed, params, s0 = world
    store = RunStore(tmp_path, "w", durable=False)
    runner.run(cfg, seed, hash_policy(cfg, 1), 150, store, checkpoint_every=50, trace_level=2, backend="ref",
               params=params, state0=s0, chunk_ticks=25)
    sha50 = store.checkpoints()[1]["state_sha"]
    child = RunStore(tmp_path, store.fork(sha50, "intervene"), durable=False)
    cres = runner.run(cfg, seed, hash_policy(cfg, 2), 100, child, checkpoint_every=50, trace_level=2,
                      backend="ref", chunk_ticks=25)
    states, _ = _mem(cfg, params, store.load(sha50), hash_policy(cfg, 2), 100)
    assert cres.tick == 150 and same_state(cres.state, states[100])
    assert cres.sha != store.latest_checkpoint()["state_sha"]
    child.verify()
    store.verify()


def test_e12_sigkill_resume_real_world(tmp_path):
    base_root, root = tmp_path / "base", tmp_path / "crash"
    r0 = _job(tmp_path, base_root, "e12", "none", n=160, world="ref")
    assert r0.returncode == 0, r0.stderr
    base = json.loads(r0.stdout.strip().splitlines()[-1])
    r1 = _job(tmp_path, root, "e12", "tick:101", n=160, world="ref")
    assert r1.returncode == -signal.SIGKILL, r1.stderr
    r2 = _job(tmp_path, root, "e12", "none", n=160, world="ref")
    assert r2.returncode == 0, r2.stderr
    out = json.loads(r2.stdout.strip().splitlines()[-1])
    assert out["resumed_from"] == 80 and out["sha"] == base["sha"] and out["tick"] == 160
    for sub in ("log", "checkpoints"):
        assert _tree(root / "runs" / "e12" / sub) == _tree(base_root / "runs" / "e12" / sub)
    RunStore(root, "e12").verify(resolve_step("ref"))


def test_cross_backend_replay_jaxb(tmp_path):
    """A run recorded with the reference backend replays and verifies tick by tick on the batched backend, and
    vice versa (contract 3.3 through the kernel). Skipped until crucible6.jaxb is merged into this branch."""
    pytest.importorskip("crucible6.jaxb")
    cfg = CONFIGS["default"]
    params, s0 = runner.generate_world(cfg, 7)
    a = RunStore(tmp_path, "ref", durable=False)
    ra = runner.run(cfg, 7, hash_policy(cfg, 1), 200, a, checkpoint_every=50, trace_level=3, backend="ref",
                    params=params, state0=s0, chunk_ticks=25)
    assert a.verify(resolve_step("jaxb"))["tick_hashes"] == 200
    b = RunStore(tmp_path, "jaxb", durable=False)
    rb = runner.run(cfg, 7, hash_policy(cfg, 1), 200, b, checkpoint_every=50, trace_level=3, backend="jaxb",
                    params=params, state0=s0, chunk_ticks=25)
    assert rb.sha == ra.sha and rb.history_digest == ra.history_digest
