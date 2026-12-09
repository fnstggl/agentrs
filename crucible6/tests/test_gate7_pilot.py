"""Gate 7 pilot driver (experiments/discovery/gate7/gate7_pilot.py; WS-G7): disjoint, mechanism-free pools with the
foreign-block check; smoke runs of every arm at tiny budgets (v1 and v2 worlds); learner isolation (the evaluation
engine gives the policy exactly VecEnv's observation; nothing of the record reaches a learner or a checkpoint);
exact accounting; the WAIT ablation; the start-cell-moved set; resume; the summary; the smoke experiment id.

These are SOFTWARE tests, never evidence of learning: tiny pools (a few worlds per family), 16-tick evaluation."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

C6 = Path(__file__).resolve().parents[1]
DRIVER = C6 / "experiments" / "discovery" / "gate7" / "gate7_pilot.py"
FORBIDDEN = (b"mtype", b"hidden_parameters", b"roles", b"distractor", b"hearth", b"vessel", b"opportunity",
             b"privileged", b"detector", b"D-hearth", b"D-vessel")
FAMS = ("D-hearth", "D-vessel")


def _load_driver():
    spec = importlib.util.spec_from_file_location("gate7_pilot_under_test", DRIVER)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


class _A:
    def __init__(self, **kw):
        self.__dict__.update(kw)


@pytest.fixture(scope="module")
def G(tmp_path_factory):
    m = _load_driver()
    m.BLOCK_START = 9070                                  # a smoke block (never the pilot's)
    m.FOREIGN_BLOCKS = ((0, 64), (7000, 7064))            # small foreign set for speed; the pilot block is in it
    m.FOREIGN_RECORD_GLOBS = ()
    m.POOLS = {"train": ("train", 3), "heldout": ("test-same", 2), "novel": ("test-novel", 1)}
    m.FAMILIAR_N = 2
    m.N_SLOTS = 2
    m.EVAL_TICKS = 16
    m.EVAL_EPISODES = {"heldout": 2, "novel": 1, "familiar": 1, "familiar_moved": 1, "heldout_ablated": 2}
    root = tmp_path_factory.mktemp("gate7")
    m.RESULTS = root / "results"                          # never the repository's results directory
    m.cmd_pools(_A(root=str(root), families=",".join(FAMS), workers=1))
    m._root = root
    return m


def _train(G, arm, fam="D-hearth", seed=0, budget=600, **kw):
    a = dict(root=str(G._root), arm=arm, family=fam, seed=seed, run_id=None, max_transitions=budget, resume=False,
             soft_wall_s=None)
    a.update(kw)
    return G.cmd_train(_A(**a))


def _records(G, run_id):
    from crucible6.telemetry.loader import load_run
    run = load_run(G.run_dir(run_id, G._root) / "run_record.jsonl")
    assert not run.chain_errors and not run.invalid_lines and not run.torn_lines
    return run


# ------------------------------------------------------------------------------------------------ pools
def test_pools_disjoint_mechanism_free_and_admitted(G):
    man = json.loads((G._root / "pools" / "manifest.json").read_text())
    assert man["experiment_id"] == G.SMOKE_ID                         # a test root never carries the pilot's id
    pools = man["pools"]
    assert {k for k in pools} == {f"{f}/{s}" for f in FAMS for s in ("train", "heldout", "novel", "familiar",
                                                                     "familiar_moved")}
    sets = [set(v["seeds_requested"]) | set(v["seeds_used"]) for v in pools.values() if v["set"] != "familiar"]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert not sets[i] & sets[j]
    assert man["disjoint_checked"]["foreign_requested"] > 0
    for k, v in pools.items():
        if "admission" in v:
            assert v["admission"]["passive_ok"] == v["n_worlds"]
            assert v["admission"]["detector_kind"] == ["cell_firing"]
    # environment-side files carry nothing of the hidden mechanism; the evaluator directory is private
    for f in sorted((G._root / "pools").rglob("pool-*.json")):
        raw = f.read_bytes()
        assert not any(w in raw for w in FORBIDDEN), f
    for f in sorted((G._root / "pools").rglob("pool-*.npz")):
        assert all(k.split("/", 1)[0][0] in "ps" for k in np.load(f).files)
    assert (G._root / "evaluator").stat().st_mode & 0o077 == 0
    for fam in FAMS:
        assert (G._root / "evaluator" / fam).stat().st_mode & 0o077 == 0


def test_pool_specs_skip_excluded_seeds_in_index_order(G):
    """PROTOCOL amendment A: a seed in the foreign set is skipped and the next index of the block taken."""
    base = G.pool_specs(("D-hearth",))
    split, seeds = base[("D-hearth", "train")]
    n = len(seeds)
    from crucible6.gen import disc
    nxt = int(disc.dev_seeds("D-hearth", n + 1, split, start=G.BLOCK_START)[n])
    got = G.pool_specs(("D-hearth",), exclude=frozenset({seeds[1]}))[("D-hearth", "train")][1]
    assert got == [seeds[0]] + seeds[2:] + [nxt]
    assert G.pool_specs(("D-hearth",), exclude=frozenset())[("D-hearth", "heldout")] == base[("D-hearth", "heldout")]
    man = json.loads((G._root / "pools" / "manifest.json").read_text())
    assert man["excluded_requested_by_walk"] == {} and man["replaced_sets"] == []


def test_bind_root_uses_the_pilot_id_only_for_the_pilot_root(G):
    assert G.bind_root(str(G.ROOT)) == G.PILOT_ID
    assert G.bind_root(str(G.ROOT / "smoke" / "x")) == G.SMOKE_ID
    assert G.bind_root(str(G._root)) == G.SMOKE_ID and G.P2.EXPERIMENT_ID == G.SMOKE_ID


def test_moved_set_moves_only_the_agents(G):
    _, fam_ws, _ = G.load_pool("D-hearth", "familiar", G._root)
    _, mv, _ = G.load_pool("D-hearth", "familiar_moved", G._root)
    for s0, s1 in zip(fam_ws.states, mv.states):
        assert not np.array_equal(s0["agent_pos"], s1["agent_pos"])
        for k in s0:
            if k not in ("agent_pos", "agent_dir"):
                assert np.array_equal(np.asarray(s0[k]), np.asarray(s1[k])), k
        for y, x in np.asarray(s1["agent_pos"]):
            assert np.asarray(s1["cell_matter"])[y, x].sum() == 0


def test_ablation_map_blocks_construction_actions_only(G):
    from crucible6 import schema
    from crucible6.gen import disc
    for fam in FAMS:
        cfg = disc.family_config(fam)
        m = G.ablation_map(cfg)
        blocked = set(np.flatnonzero(m != np.arange(len(m))).tolist())
        assert blocked == set(G.construction_actions(cfg))
        assert schema.a_heat(cfg) in blocked and schema.a_react(cfg) not in blocked
        assert all(schema.a_release(cfg, k) in blocked for k in range(cfg.chemistry.n_species))
        assert all(schema.a_grasp(cfg, k) not in blocked for k in range(cfg.chemistry.n_species))
        if getattr(cfg, "m2", None) is not None:
            assert schema.a_attach(cfg, 0) in blocked
        assert (m[sorted(blocked)] == schema.A_WAIT).all()


# ------------------------------------------------------------------------------------------------ smoke per arm
@pytest.mark.parametrize("arm", ["random", "frozen", "ppo", "ppo_icm", "wm_dreamer", "wait"])
def test_arm_smoke_run_record_and_accounting(G, arm):
    budget = 300 if arm == "wm_dreamer" else 600
    res = _train(G, arm, budget=budget)
    rid = G.run_id_of(arm, "D-hearth", 0)
    st = json.loads((G.run_dir(rid, G._root) / "state.json").read_text())
    assert st["status"] == "completed" and st["agent_environment_transitions"] >= budget
    run = _records(G, rid)
    types = [r["record_type"] for r in run.lines]
    assert types[0] == "run_start" and types[-1] == "run_end"
    start = run.lines[0]
    assert start["experiment_id"] == G.SMOKE_ID and start["phase"] == "development" and start["condition"] == arm
    assert start["world_distribution"]["family"] == "D-hearth" and start["source_commit"]
    assert start["run_config"]["extra"]["family"] == "D-hearth"
    evs = [r for r in run.lines if r["record_type"] == "evaluation"]
    cks = [r for r in run.lines if r["record_type"] == "checkpoint"]
    assert len(evs) == len(cks) >= 2 and cks[0]["agent_environment_transitions"] == 0
    for e in evs:
        assert e["frozen"] and e["knowledge_state_unchanged"] and e["kind"] == "competence"
        assert set(e["metrics"]["sets"]) == set(G.EVAL_SETS)
        ov = e["metrics"]["sets"]["heldout"]["overall"]
        assert {"primary", "return", "ep_len", "law0_cell", "law1_cell", "law0_agent"} <= set(ov)
        assert e["evaluation_transitions"] > 0
        assert all(w["world_id"].split("|")[0] in G.EVAL_SETS for w in e["per_world"])
    end = run.lines[-1]
    exp = end["experience"]["run"]
    assert exp["agent_environment_transitions"] + exp["inactive_slot_steps"] == exp["environment_ticks"] * 2
    assert exp["evaluation_transitions"] == sum(e["evaluation_transitions"] for e in evs)
    assert exp["agent_environment_transitions"] == st["agent_environment_transitions"]
    assert (exp["gradient_updates"] > 0) == (arm in G.LEARNING_ARMS)
    assert (exp["imagined_model_transitions"] > 0) == (arm == "wm_dreamer")      # separate counter, never experience
    assert end["compute"]["cpu_seconds"] > 0 and end["compute"]["peak_rss_bytes"] > 0
    for c in st["checkpoints"]:
        if c.get("path") and Path(c["path"]).exists():
            raw = Path(c["path"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == c["checkpoint_sha256"]
            assert not any(w in raw for w in FORBIDDEN)
    assert res["termination_reason"] == "budget_reached"
    if arm == "wait":                     # WAIT-only: never REACTs, and the ablation cannot change it
        for e in evs:
            s = e["metrics"]["sets"]
            assert s["heldout"]["overall"]["react_tries"] == 0
            assert s["heldout"]["overall"] == s["heldout_ablated"]["overall"]
        assert evs[0]["metrics"]["sets"] == evs[-1]["metrics"]["sets"]
    if arm in ("random", "frozen"):       # non-learning arms: identical evaluations at every checkpoint (CRN)
        assert evs[0]["metrics"]["sets"] == evs[-1]["metrics"]["sets"]


def test_v2_world_smoke_ppo(G):
    _train(G, "ppo", fam="D-vessel", budget=600)
    run = _records(G, G.run_id_of("ppo", "D-vessel", 0))
    start = run.lines[0]
    assert start["world_distribution"]["profile_n_actions"] == 36
    evs = [r for r in run.lines if r["record_type"] == "evaluation"]
    assert evs and all(e["knowledge_state_unchanged"] for e in evs)
    assert "law0_cell" in evs[-1]["metrics"]["sets"]["heldout"]["overall"]


# ------------------------------------------------------------------------------------------------ isolation
def test_evaluation_engine_gives_the_policy_exactly_vecenv_observations(G):
    """The frozen evaluator's policy input at t = 0 equals VecEnv's reset observation of the same worlds (the
    training observation function), keys {grid, vec} only, and the engine's policy never sees params."""
    import jax
    import jax.numpy as jnp

    from crucible6 import schema
    from crucible6.env.vecenv import VecEnv
    pool, ws, recs = G.load_pool("D-vessel", "heldout", G._root)
    cfg = ws.cfg
    seen = {}

    class SpyCore:
        def initial_hidden(self, n):
            return jnp.zeros((n, 1), jnp.float32)

        def policy_step(self, params, hidden, obs, first, key):
            seen["keys"] = sorted(obs)
            seen["shapes"] = {k: tuple(v.shape[1:]) for k, v in obs.items()}
            hidden = jnp.where(first[:, None], 0.0, hidden)
            seen.setdefault("obs0", obs)
            n = obs["grid"].shape[0]
            return hidden, jnp.zeros((n,), jnp.int32), jnp.zeros((n,)), jnp.zeros((n,))
    core = SpyCore()
    fn = G.episode_fn(cfg, core, 1, 1)
    pp, ps = ws.padded()
    jax.make_jaxpr(fn)({}, pp, ps, jax.random.PRNGKey(0), jnp.arange(schema.n_actions(cfg), dtype=jnp.int32),
                       jnp.zeros((len(ws),), jnp.int32))
    assert seen["keys"] == ["grid", "vec"]
    assert seen["shapes"] == {k: tuple(v) for k, v in schema.obs_shapes(cfg).items()}
    # numerically: the engine's observation function is VecEnv's
    fe = VecEnv(cfg, "jax", n_worlds=len(ws), mode="intake", pool=pool, horizon=cfg.horizon,
                order="sequential").functional()
    _, obs_env = fe.reset(jax.random.PRNGKey(0))
    from crucible6.env.observe import observe
    from crucible6.env.public import cell_solid, public_params
    obs_eng = jax.vmap(lambda p, s: observe(jnp, cfg, public_params(p), s, solid=cell_solid(jnp, cfg, p, s)))(
        {k: jnp.asarray(v) for k, v in pp.items()}, {k: jnp.asarray(v) for k, v in ps.items()})
    for k in ("grid", "vec"):
        assert np.array_equal(np.asarray(obs_env[k]), np.asarray(obs_eng[k]))


def test_evaluator_refuses_a_changed_knowledge_state(G, monkeypatch):
    from crucible6.learners.interface import EvaluationViolation
    _, ws, _ = G.load_pool("D-hearth", "train", G._root)
    ev = G.build_evaluator("ppo", "D-hearth", ws.cfg, 0, G._root)
    L = G.make_learner("ppo", ws.cfg, 0)
    blob = L.save_checkpoint()
    calls = {"n": 0}
    real = type(L).knowledge_state

    def drifting(self):
        calls["n"] += 1
        return real(self) + (b"x" if calls["n"] % 2 == 0 else b"")
    monkeypatch.setattr(type(L), "knowledge_state", drifting)
    with pytest.raises(EvaluationViolation):
        ev(blob)


# ------------------------------------------------------------------------------------------------ resume
def test_pause_and_resume_continue_the_record_and_the_ledger(G):
    _train(G, "ppo", seed=3, budget=1500, soft_wall_s=0.0)
    rid = G.run_id_of("ppo", "D-hearth", 3)
    d = G.run_dir(rid, G._root)
    st = json.loads((d / "state.json").read_text())
    assert st["status"] == "paused"
    assert "--resume" in st["resume_command"] and "taskset -c 28-29,84-85" in st["resume_command"]
    _train(G, "ppo", seed=3, budget=1500, resume=True)
    st2 = json.loads((d / "state.json").read_text())
    assert st2["status"] == "completed" and st2["agent_environment_transitions"] >= 1500
    assert len(st2["segments"]) == 2 and st2["segments"][1]["resumed"]
    run = _records(G, rid)
    types = [r["record_type"] for r in run.lines]
    assert types.count("run_start") == 1 and types[-1] == "run_end"


# ------------------------------------------------------------------------------------------------ controls / summary
def test_sitter_controls_and_summary(G):
    for arm, seeds, budget in (("random", (5, 6), 1200), ("wait", (0,), 600), ("ppo", (5, 6), 1200)):
        for s in seeds:
            rid = G.run_id_of(arm, "D-hearth", s)
            if not (G.run_dir(rid, G._root) / "state.json").exists():
                _train(G, arm, seed=s, budget=budget)
    out = G.cmd_controls(_A(root=str(G._root), families="D-hearth"))
    sit = out["D-hearth"]["sets"]["heldout"]
    assert all(w["metrics"]["primary_any_case"] == 0.0 for w in sit)        # D4 admission: never passive
    summ = G.cmd_summarize(_A(root=str(G._root)))
    assert summ["experiment_id"] == G.SMOKE_ID and summ["descriptive"] is True
    F = summ["families"]["D-hearth"]
    assert F["sitter"]["heldout"]["primary_any_case"] == 0.0
    ppo = F["arms"]["ppo"]
    ft = ppo["final"]
    assert ft == 1000                                     # reached by seeds 3, 5, 6 (seeds 0 / 1 stopped at 600)
    row = ppo["curve"][str(ft)]
    assert "vs_random" in row["heldout/primary"] and "vs_init_paired" in row["heldout/return"]
    assert "vs_sitter" in row["heldout/primary"] and "vs_wait" in row["heldout/primary"]
    assert row["ablation"] is not None and "moved_minus_familiar/return" in row
    assert "learns_at_all" in ppo and "upper_bounds_final" in ppo
    rnd = F["arms"]["random"]["curve"][str(F["arms"]["random"]["final"])]["heldout/return"]
    assert rnd["vs_init_paired"]["delta"] == 0.0                              # a non-learner never changes
    assert (G.RESULTS / "tables.md").exists() and (G.RESULTS / "summary.json").exists()
    for rid, r in summ["runs"].items():
        assert r["chain_ok"] and r["all_frozen_unchanged"]


def test_power_table_runs_with_the_pilot_estimator(G):
    res = G.power_table(n_sims=4, deltas=(0.1, 0.5), q0s=(0.0,), W=4, E=2, S=2)
    assert len(res["rows"]) == 4 and "q0=0.0/homogeneous/margin=0.05" in res["mde_power_0.8"]
