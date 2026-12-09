"""CAM adapter segment collection (WS-CAM R1, defect C6-CAM-1; docs/CAM_ADAPTER.md 3.5 and 3.5a).

sl's trainer collects a lock-step segment of seg_len decisions from every stream under the current weights and
updates on exactly that segment (train.py:425-441 at 190daabe6), so its replay reproduces the logged log-probabilities
(`mismatch` ~ 4e-8) at every update. Adapter 6.0 keeps that property in Crucible, where agents die and their slots
pause: every chunk an update learns from was opened after the previous update. These tests force deaths at every
phase of the update grid and check, at EVERY update: no stale row, exact replay, exact active-transition accounting;
plus byte-identical checkpoints mid-segment, fast == reference implementation, the legacy 5.0 path == the Phase 2
pilot's adapter byte for byte, and version isolation (5.0 and 6.0 never load each other's checkpoints).

A positive control runs the legacy 5.0 adapter on the same scripts: its stale rows and its replay mismatch are what
the tests would catch."""
import copy
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest
import torch

from crucible6 import schema
from crucible6.config import WorldConfig
from crucible6.env import VecEnv
from crucible6.env.experience import EpisodeClock, Transition, split_step
from crucible6.env.pool import WorldPool
from crucible6.learners import cam_adapter as CA
from crucible6.learners.cam_adapter import ADAPTER_VERSIONS, CamAdapter
from crucible6.learners.interface import UpdateBudget, validate_architecture_description

ROOT = Path(__file__).resolve().parents[2]
CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
TINY = {"model": {"d": 32, "dh": 48, "layers": 1, "heads": 2, "dk": 16, "dv": 16, "mem_slots": 16, "skills": 4,
                  "ds": 8, "da": 16, "ens": 2}, "seg_len": 4, "threads": 2}
T = TINY["seg_len"]
EXACT = 1e-6            # sl's replay of its own decisions: ~4e-8 in float32; staleness gives 1e-3 .. 1e-1


def make(version="6.0", impl="fast", seed=0, cfg=CFG, **extra):
    L = CamAdapter("CAM-baseline", overrides=dict(copy.deepcopy(TINY), **extra), impl=impl, adapter_version=version)
    L.initialize(cfg, seed)
    return L


def digest(sd: dict) -> str:
    h = hashlib.sha256()
    for k, v in sd.items():
        h.update(k.encode())
        h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ scripted deaths
def lives(n: int, steps: int, seed: int):
    """Per actor a list of booleans alive[t] and the steps where it dies (its last alive step, terminated) or where
    its dead slot is reset (the world reset step: done, inactive), as VecEnv reports them. Actor 0 never dies; actor 1
    dies at step 2T - 1 (on the update grid) and revives at 2T + 1; the rest live 1..3T steps and stay dead 0..2T
    steps, drawn from `seed`."""
    rng = np.random.default_rng(seed)
    alive = np.zeros((steps, n), bool)
    death = np.zeros((steps, n), bool)
    reset_dead = np.zeros((steps, n), bool)
    for i in range(n):
        t = 0
        while t < steps:
            if i == 0:
                life, gap = steps + 1, 0
            elif i == 1 and t == 0:
                life, gap = 2 * T, 1
            else:
                life, gap = int(rng.integers(1, 3 * T + 1)), int(rng.integers(0, 2 * T + 1))
            a = min(life, steps - t)
            alive[t:t + a, i] = True
            if t + a - 1 < steps and a == life:
                death[t + a - 1, i] = True
            t += a
            if gap:
                g = min(gap, steps - t)
                if t + g - 1 < steps and g == gap:
                    reset_dead[t + g - 1, i] = True            # the world resets on its last dead step
                t += g
    return alive, death, reset_dead


def drive(L, steps: int, script, obs_seed: int = 0, n: int = 8, every_ckpt: bool = False, start_reset: bool = True,
          stop=None):
    """Object-path harness (ObjectRunner._advance order: act, observe, reset_episode_state(done), update) over scripted
    lives and random observations. Returns every performed update's report and what must be identical between runs.
    stop(L, t): end after step t when it returns True (out["steps"] = steps run)."""
    alive, death, reset_dead = script
    shp = schema.obs_shapes(CFG)
    rng = np.random.default_rng(obs_seed)
    obs_of = lambda: {"grid": rng.random((n,) + shp["grid"], dtype=np.float32),       # noqa: E731
                      "vec": rng.standard_normal((n,) + shp["vec"]).astype(np.float32)}
    obs = obs_of()
    if start_reset:
        L.reset_episode_state(np.ones(n, bool))
    out = {"updates": [], "actions": [], "ckpts": [], "death_phase": set(), "revival_phase": set(), "skips": []}
    aligned = getattr(L, "_aligned", False)          # the pilot's own adapter module has no 6.0 path
    for t in range(steps):
        a = L.act(obs)
        out["actions"].append(np.asarray(a.physical_action_id).tobytes())
        nxt = obs_of()
        done = death[t] | reset_dead[t]
        act = alive[t]
        r = np.where(act, rng.standard_normal(n), 0.0).astype(np.float32)
        L.observe(Transition(obs, a, nxt, r, act & done, np.zeros(n, bool), act))
        if aligned:
            for i in np.flatnonzero(death[t]):
                out["death_phase"].add(L._epoch_steps % T)
            if t > 0:
                for i in np.flatnonzero(act & ~alive[t - 1]):
                    out["revival_phase"].add((L._epoch_steps - 1) % T)
        L.reset_episode_state(done)
        rep = L.update(UpdateBudget())
        if rep.performed:
            out["updates"].append(dict(step=t, gradient_updates=rep.gradient_updates,
                                       consumed=rep.consumed_transitions, replayed=rep.replayed_transitions,
                                       params=digest(L.model.state_dict()), **rep.metrics))
        else:
            out["skips"].append(rep.skipped_reason)
        if every_ckpt:
            out["ckpts"].append(hashlib.sha256(L.save_checkpoint()).hexdigest())
        obs = nxt
        if stop is not None and stop(L, t):
            steps = t + 1
            break
    out["steps"] = steps
    out["active"] = int(alive[:steps].sum())
    out["inactive"] = int((~alive[:steps]).sum())
    out["final"] = L.save_checkpoint()
    out["counters"] = dict(L.counters)
    return out


SCRIPTS = [lives(8, 96, s) for s in (0, 1, 2)]


@pytest.mark.parametrize("k", range(len(SCRIPTS)))
def test_no_stale_row_exact_replay_and_exact_accounting_at_every_update_under_forced_deaths(k):
    L = make(seed=k)
    out = drive(L, 96, SCRIPTS[k], obs_seed=k)
    ups = out["updates"]
    assert len(ups) >= 10
    assert out["death_phase"] == set(range(T)) and out["revival_phase"] == set(range(T))    # every grid phase
    for u in ups:
        assert u["adapter_version"] == "6.0"
        assert u["stale_rows"] == 0 and u["max_updates_spanned"] == 0 and u["rows_of_unknown_age"] == 0
        assert u["mismatch"] < EXACT, u                     # sl's replay is exact at every update, after deaths too
        assert u["epoch_training_steps"] % T == 0 and u["epoch_training_steps"] >= T
        assert u["rows"] >= 8 and u["consumed"] == u["rows"] * T == u["transitions"]
    c = out["counters"]
    assert c["observed_transitions"] == out["active"]       # only active slots are experience
    assert c["inactive_rollbacks"] == out["inactive"]       # every dead slot was rolled back, none recorded
    open_steps = sum(len(ch.steps) for ch in L.open)
    learned = sum(u["consumed"] for u in ups)
    dropped = sum(u["discarded_transitions"] for u in ups)
    assert dropped == c["segment_dropped_transitions"] and dropped > 0
    assert learned + dropped + open_steps + len(L.ready) * T + c["dropped_open_steps"] == out["active"]
    assert sum(u["replayed"] for u in ups) == c["replayed_transitions"]
    assert any("segment boundary" in (s or "") for s in out["skips"])   # updates wait for the grid
    seg = L.describe_architecture()["segment_collection"]
    assert seg["segment_dropped_transitions"] == dropped and seg["adapter_version"] == "6.0"


@pytest.mark.parametrize("k", range(len(SCRIPTS)))
def test_positive_control_legacy_5_0_has_stale_rows_under_the_same_deaths(k):
    """The defect the 6.0 tests guard against, reproduced: 5.0 carries open chunks across updates once actors fall
    out of phase, and its replay mismatch then measures the policy lag."""
    out = drive(make("5.0", seed=k), 96, SCRIPTS[k], obs_seed=k)
    ups = out["updates"]
    assert ups and all(u["adapter_version"] == "5.0" for u in ups)
    stale = [u for u in ups if u["stale_rows"] > 0]
    assert stale, "the scripted deaths must put 5.0's chunks out of phase"
    assert max(u["mismatch"] for u in stale) > 100 * EXACT
    assert all(u["mismatch"] < EXACT for u in ups if u["stale_rows"] == 0)
    assert out["counters"]["observed_transitions"] == out["active"]      # 5.0's accounting was exact too


def test_no_death_6_0_is_bit_identical_to_5_0_and_never_drops():
    """Without deaths every actor closes a chunk on the grid: 6.0 and 5.0 run the same segments (sl's lock-step
    collect -> update) and produce the same actions and parameters at every step and update."""
    n, steps = 8, 33
    script = (np.ones((steps, n), bool), np.zeros((steps, n), bool), np.zeros((steps, n), bool))
    a = drive(make("6.0", seed=5), steps, script, obs_seed=5)
    b = drive(make("5.0", seed=5), steps, script, obs_seed=5)
    assert a["actions"] == b["actions"] and len(a["updates"]) == steps // T
    strip = lambda u: {k: v for k, v in u.items() if k not in ("adapter_version", "epoch_training_steps",  # noqa: E731
                                                                 "discarded_transitions", "actors_dropped")}
    assert [strip(u) for u in a["updates"]] == [strip(u) for u in b["updates"]]
    assert all(u["discarded_transitions"] == 0 and u["mismatch"] < EXACT for u in a["updates"])


# ------------------------------------------------------------------------------------------------ checkpoints
def test_checkpoint_mid_segment_is_byte_identical_and_resumes_exactly():
    script = SCRIPTS[1]
    L = make(seed=7)
    # cut where an update is due later: off the grid, complete and open chunks pending, some actor dead
    cut = drive(L, 60, script, obs_seed=7, stop=lambda L_, t: t >= 20 and L_._epoch_steps % T and L_.ready and any(
        ch.steps for ch in L_.open) and not script[0][t].all())["steps"]
    assert cut < 60 and L.counters["updates"] >= 2
    blob = L.save_checkpoint()
    M = make(seed=99)
    M.load_checkpoint(blob)
    assert M.save_checkpoint() == blob
    assert M._epoch_steps == L._epoch_steps and [c.born for c in M.ready] == [c.born for c in L.ready]
    rest = tuple(x[cut:] for x in script)
    a = drive(L, 36, rest, obs_seed=8, start_reset=False)
    b = drive(M, 36, rest, obs_seed=8, start_reset=False)
    assert a["actions"] == b["actions"] and a["updates"] == b["updates"] and a["final"] == b["final"]
    assert len(a["updates"]) >= 3 and all(u["mismatch"] < EXACT and u["stale_rows"] == 0 for u in a["updates"])


def test_versions_never_load_each_others_checkpoints_and_are_visible():
    new, old = make("6.0", seed=1), make("5.0", seed=1)
    with pytest.raises(ValueError, match="adapter 5.0"):
        new.load_checkpoint(old.save_checkpoint())
    with pytest.raises(ValueError, match="adapter 6.0"):
        old.load_checkpoint(new.save_checkpoint())
    with pytest.raises(ValueError):
        CamAdapter("CAM-baseline", adapter_version="5.1")
    assert set(ADAPTER_VERSIONS) == {"5.0", "6.0"} and CA.ADAPTER_VERSION == "6.0"
    assert CamAdapter("CAM-baseline").adapter_version == "6.0"                  # the default is the fixed adapter
    for L, v in ((new, "6.0"), (old, "5.0")):
        d = L.describe_architecture()
        validate_architecture_description(d)
        assert d["adapter_version"] == v and d["segment_collection"]["adapter_version"] == v
        seg = [m for m in d["modifications"] if m["part"] == "segments"]
        assert len(seg) == 1 and seg[0]["change"].startswith(f"adapter {v}")
    assert "segment_dropped_transitions" in new.counters and "segment_dropped_transitions" not in old.counters


def test_update_waits_for_the_grid_and_never_runs_with_a_pending_decision():
    n = 8
    L = make(seed=3)
    shp = schema.obs_shapes(CFG)
    obs = {"grid": np.random.default_rng(0).random((n,) + shp["grid"], dtype=np.float32),
           "vec": np.zeros((n,) + shp["vec"], np.float32)}
    act = np.ones(n, bool)
    act[0] = False                                       # actor 0 dead throughout: 7 rows per grid point
    zero = np.zeros(n, bool)
    for t in range(2 * T + 1):
        a = L.act(obs)
        L.observe(Transition(obs, a, obs, np.zeros(n, np.float32), zero, zero, act))
        rep = L.update()
        if t == T - 1:
            assert not rep.performed and "of 8 complete" in rep.skipped_reason      # 7 < 8 rows on the first grid
        if t == 2 * T - 1:
            assert rep.performed and rep.metrics["rows"] == 14 and rep.metrics["discarded_transitions"] == 0
    L.act(obs)                                           # a decision is pending (act() without observe())
    L.ready = [object()] * 8                             # (test only) as if enough rows were complete
    L._epoch_steps = T                                    # on the grid
    assert "pending" in L.update().skipped_reason


# ------------------------------------------------------------------------------------------------ implementations
def test_fast_is_bit_identical_to_reference_under_forced_deaths():
    out = {impl: drive(make(impl=impl, seed=2), 96, SCRIPTS[2], obs_seed=2, every_ckpt=True)
           for impl in ("reference", "fast")}
    a, b = out["reference"], out["fast"]
    assert len(a["updates"]) >= 10
    assert a["actions"] == b["actions"] and a["updates"] == b["updates"]
    assert a["ckpts"] == b["ckpts"] and a["counters"] == b["counters"] and a["final"] == b["final"]


def _pilot_adapter_module():
    """The Phase 2 pilot's adapter (c6-phase2-dev-pilot-1 runs c6/exp-1 = integ-d692 4ae05cd9c, whose cam_adapter.py
    is c6/cam-2's), loaded from git under its own module name next to the current one."""
    try:
        src = subprocess.run(["git", "show", "4ae05cd9c:crucible6/src/crucible6/learners/cam_adapter.py"], cwd=ROOT,
                             capture_output=True, check=True).stdout.decode()
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("commit 4ae05cd9c is not reachable from this checkout")
    name = "crucible6.learners._cam_adapter_pilot_4ae05cd9c"
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "crucible6.learners"
    sys.modules[name] = mod
    exec(compile(src, f"<git 4ae05cd9c cam_adapter.py>", "exec"), mod.__dict__)
    return mod


@pytest.mark.parametrize("impl", ["reference", "fast"])
def test_legacy_5_0_reproduces_the_pilot_adapter_byte_for_byte(impl):
    """adapter_version="5.0" is selectable only to reproduce the Phase 2 pilot: same actions, update statistics,
    parameters and checkpoint bytes as the pilot's own adapter code, through deaths and stale chunks."""
    P = _pilot_adapter_module()
    assert P.ADAPTER_VERSION == 1 and CA.HEADER_VERSION["5.0"] == 1
    old = P.CamAdapter("CAM-baseline", overrides=copy.deepcopy(TINY))
    old.initialize(CFG, 4)
    new = make("5.0", impl=impl, seed=4)
    a = drive(old, 96, SCRIPTS[0], obs_seed=4, every_ckpt=True)
    b = drive(new, 96, SCRIPTS[0], obs_seed=4, every_ckpt=True)
    keys = ("pg", "vf", "ent", "wm", "kl", "clipfrac", "mismatch", "adv_std", "ret_mean", "rows", "transitions",
            "gradient_updates", "consumed", "replayed", "params", "step")
    assert a["actions"] == b["actions"]
    assert [{k: u[k] for k in keys} for u in a["updates"]] == [{k: u[k] for k in keys} for u in b["updates"]]
    assert any(u["stale_rows"] for u in b["updates"])                          # the pilot's staleness, reproduced
    assert a["ckpts"] == b["ckpts"] and a["final"] == b["final"] and a["counters"] == b["counters"]
    new2 = make("5.0", impl=impl, seed=0)
    new2.load_checkpoint(a["final"])                                            # pilot checkpoints load into 5.0
    assert new2.save_checkpoint() == a["final"]


# ------------------------------------------------------------------------------------------------ Family A
def test_exact_replay_at_every_update_on_family_a_with_real_deaths():
    """Real Family A worlds (gen.disc A-mixed, development seeds, intake signal) and their own deaths: >= 10 updates,
    exact replay and no stale row at every one; the same run under 5.0 goes stale."""
    from crucible6.gen import disc
    pl, _ = disc.build_pool("A-mixed", 2, "train")
    cfg = pl.cfg
    res = {}
    for v in ("6.0", "5.0"):
        L = CamAdapter("CAM-baseline", overrides=dict(copy.deepcopy(TINY), seg_len=8), adapter_version=v)
        L.initialize(cfg, 0)
        env = VecEnv(cfg, "jax", n_worlds=2, mode="intake", pool=pl, horizon=cfg.horizon)
        obs = env.reset(jax.random.PRNGKey(0))
        clock = EpisodeClock(2, env.horizon)
        L.reset_episode_state(np.ones(4, bool))
        ups, inactive = [], 0
        for t in range(400):
            a = L.act(obs)
            nxt, r, done, info = env.step(np.asarray(a.physical_action_id))
            tr, _ = split_step(obs, a, nxt, r, done, info, clock.step(info["world_done"]))
            inactive += int((~np.asarray(tr.active)).sum())
            L.observe(tr)
            L.reset_episode_state(np.asarray(done, bool).reshape(-1))
            wd = np.asarray(info["world_done"], bool)
            if wd.any():
                L.reset_trial_state(np.repeat(wd, 2))
            rep = L.update(UpdateBudget())
            if rep.performed:
                ups.append(rep.metrics)
            obs = nxt
        res[v] = (ups, inactive, dict(L.counters))
    ups, inactive, c = res["6.0"]
    assert inactive > 0 and c["inactive_rollbacks"] == inactive                 # real deaths happened
    assert len(ups) >= 10
    assert all(u["stale_rows"] == 0 and u["mismatch"] < EXACT for u in ups), [u["mismatch"] for u in ups]
    assert any(u["stale_rows"] for u in res["5.0"][0])                          # positive control
