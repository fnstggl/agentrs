"""Step and compute accounting (directive Part III section 11; contract v5 sections 5-7):

* exact counts against a hand count on a tiny run with known deaths (fused rollout-only path and object path);
* PPO gradient-update / replayed-transition arithmetic; FLOP and CPU / wall / RSS counters present and sane;
* lifetime vs current-world ledger; budget schedule; the append-only, hash-chained run record (tamper detection,
  resume, refusal to overwrite);
* optional capabilities: unavailable vs failed vs ok; describe_architecture of every adapter.
"""
import copy
import json

import jax
import numpy as np
import pytest

from crucible6.benchmarks.compute_accounting import ComputeMeter, estimate_flops
from crucible6.benchmarks.runner import FusedRunner, ObjectRunner, RunConfig
from crucible6.benchmarks.step_accounting import (LOG_BUDGETS, ExperienceLedger, RunRecordError, RunRecordWriter,
                                                  budget_schedule, cut_to_throughput, read_run_record)
from crucible6.config import WorldConfig
from crucible6.env import VecEnv
from crucible6.env.experience import EpisodeClock, episode_flags
from crucible6.env.pool import WorldPool
from crucible6.learn import PPOHParams
from crucible6.learners.baselines import ConstantLearner, FrozenLearner, RandomLearner
from crucible6.learners.interface import (OPTIONAL_CAPABILITIES, CapabilityUnavailable, call_capability,
                                          validate_architecture_description)
from crucible6.learners.ppo_adapter import RecurrentPPO

CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
SMALL = PPOHParams(n_steps=8, n_minibatches=2, update_epochs=3, hidden=16, conv_channels=4, vec_hidden=8)


@pytest.fixture(scope="module")
def pool():
    return WorldPool.build(CFG, [11, 12, 13], workers=1)


def _with_energies(pool, energies):
    p = copy.deepcopy(pool)
    for s, e in zip(p.states, energies):
        s["agent_energy"][:] = e
    return p


# Hand count (WAIT only, basal cost 1, horizon 10, 2 world slots, sequential pool order; tests/test_env_vecenv.py):
# world 0 = pool world 0, energies (4, 8, 300): agent 0 acts on steps 0-3 and dies on step 3, agent 1 on steps 0-7
#   (dies on 7), agent 2 on 0-9 (truncated at the horizon, step 9)                         -> 4 + 8 + 10 = 22
# world 1 = pool world 1, energies (2, 2, 2): all act on steps 0-1 and die on step 1; the world resets to pool
#   world 2 (energy 300) which acts on steps 2-9                                            -> 6 + 24 = 30
HAND = {"agent_environment_transitions": 52, "inactive_slot_steps": 8, "environment_ticks": 20,
        "episodes_completed": 6, "terminated": 5, "truncated": 1}


def _hand_pool(pool):
    return _with_energies(pool, [[4, 8, 300], [2, 2, 2], [300, 300, 300]])


def test_fused_counts_match_the_hand_count(pool, tmp_path):
    p = _hand_pool(pool)
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=p, order="sequential", horizon=10).functional()
    res = FusedRunner(ConstantLearner(CFG, 0), fe, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id="hand-fused", out_dir=tmp_path / "f",
                                                             max_transitions=1, rollout_steps=10, budgets=(),
                                                             keep_checkpoints=False)).run()
    run = res["experience"]["run"]
    for k, v in HAND.items():                                          # terminated / truncated split exactly too
        assert run[k] == v, k
    assert run["gradient_updates"] == run["replayed_transitions"] == run["imagined_model_transitions"] == 0
    assert run["evaluation_transitions"] == 0


def test_object_counts_match_the_hand_count(pool, tmp_path):
    p = _hand_pool(pool)
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=p, order="sequential", horizon=10)
    res = ObjectRunner(ConstantLearner(CFG, 0), env, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id="hand-obj", out_dir=tmp_path / "o",
                                                               max_transitions=1, rollout_steps=10, budgets=(),
                                                               keep_checkpoints=False)).run()
    run = res["experience"]["run"]
    for k, v in HAND.items():
        assert run[k] == v, k


def test_episode_clock_and_flags():
    clock = EpisodeClock(2, horizon=3)
    hh = [clock.step(wd) for wd in ([False, True], [False, False], [True, False], [False, False])]
    assert [h.tolist() for h in hh] == [[False, False], [False, False], [True, False], [False, True]]
    term, trunc = episode_flags(np.array([[True, False], [True, True]]), np.array([[True, True], [False, True]]),
                                np.array([False, True]))
    assert term.tolist() == [[True, False], [False, False]] and trunc.tolist() == [[False, False], [False, True]]


def test_ppo_update_arithmetic_and_compute_counters(pool, tmp_path):
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10).functional()
    L = RecurrentPPO(CFG, 0, hp=SMALL)
    res = FusedRunner(L, fe, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id="ppo-acc", out_dir=tmp_path / "p", max_transitions=150, chunk=1,
                                       budgets=(), keep_checkpoints=False)).run()
    run, comp = res["experience"]["run"], res["compute"]
    U = run["learner_updates"]
    assert U == len(res["curve"]) >= 2
    assert run["gradient_updates"] == U * SMALL.update_epochs * SMALL.n_minibatches
    assert run["replayed_transitions"] == (SMALL.update_epochs - 1) * run["agent_environment_transitions"]
    assert run["environment_ticks"] == U * SMALL.n_steps * 2
    assert run["agent_environment_transitions"] + run["inactive_slot_steps"] == U * SMALL.n_steps * 6
    est = estimate_flops(L.core, L.state, 6, SMALL.n_steps)
    assert est.inference_per_actor_step > 0 and est.forward_per_sample > 0
    assert est.training_per_update == pytest.approx(3 * est.forward_per_sample * SMALL.update_epochs * 8 * 6)
    assert comp["training_flops"] == pytest.approx(U * est.training_per_update)
    assert comp["inference_flops"] == pytest.approx(U * SMALL.n_steps * 6 * est.inference_per_actor_step)
    assert comp["planning_flops"] == 0.0 and comp["gpu_seconds"] == 0.0
    assert comp["cpu_seconds"] > 0 and comp["wall_clock_seconds"] > 0 and comp["peak_rss_bytes"] > 10 ** 7
    d = L.describe_architecture()["compute_counters"]
    assert d["gradient_updates"] == run["gradient_updates"] and d["training_flops"] == pytest.approx(
        comp["training_flops"])


def test_compute_meter_measures_cpu_time():
    m = ComputeMeter()
    x = 0
    for i in range(2_000_000):
        x += i
    s = m.snapshot()
    assert s["cpu_seconds"] > 0.01 and s["wall_clock_seconds"] > 0 and s["gpu_seconds"] == 0.0


def test_ledger_lifetime_current_world_and_prior():
    led = ExperienceLedger("A", prior={"lifetime": {"agent_environment_transitions": 1000, "environment_ticks": 50},
                                       "worlds": ["W0"]})
    led.record_rollout(env_ticks=4, active=10, slot_steps=12, episodes=1, terminated=1, truncated=0)
    led.record_update(gradient_updates=8, replayed=20)
    led.enter_world("B")
    led.record_rollout(env_ticks=4, active=7, slot_steps=12, episodes=0, terminated=0, truncated=0)
    led.record_evaluation(transitions=30, env_ticks=6)
    s = led.snapshot()
    assert s["run"]["agent_environment_transitions"] == 17 and s["current_world"]["agent_environment_transitions"] == 7
    assert s["current_world"]["world_id"] == "B" and s["lifetime"]["agent_environment_transitions"] == 1017
    assert s["prior_environmental"]["agent_environment_transitions"] == 1000 and s["worlds"] == ["W0", "A", "B"]
    assert s["run"]["inactive_slot_steps"] == 7 and s["run"]["evaluation_transitions"] == 30
    assert s["lifetime"]["gradient_updates"] == 8 and s["current_world"]["gradient_updates"] == 0
    with pytest.raises(ValueError):
        led.record_rollout(env_ticks=1, active=13, slot_steps=12, episodes=0)    # more active than slots


def test_budget_schedule():
    assert LOG_BUDGETS[0] == 1_000 and LOG_BUDGETS[-1] == 100_000_000 and len(LOG_BUDGETS) == 11
    assert budget_schedule(50_000) == [1_000, 3_000, 10_000, 30_000]
    assert budget_schedule(10 ** 9) == list(LOG_BUDGETS)
    assert cut_to_throughput(1e4, 3600, already=5) == 36_000_005 and cut_to_throughput(1e6, 1e6) == 100_000_000


def test_run_record_is_append_only_and_tamper_evident(pool, tmp_path):
    """The harness writes through crucible6.telemetry (the single schema, WS-OBS): records validate, carry
    experiment_id and phase, form a hash chain; edits, removals and truncation are detected; a file is never
    silently reopened; resume appends a `resume` record."""
    from crucible6.telemetry import SchemaError
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10).functional()
    rc = RunConfig(experiment_id="test/v5/record", world_id="test/pool", run_id="rec", out_dir=tmp_path / "rec", max_transitions=60,
                   rollout_steps=10, budgets=(), keep_checkpoints=False)
    FusedRunner(ConstantLearner(CFG, 0), fe, rc).run()
    p = rc.out_dir / "run_record.jsonl"
    recs = read_run_record(p)
    assert recs[0]["record_type"] == "run_start" and recs[-1]["record_type"] == "run_end"
    assert recs[0]["experiment_id"] == "test/v5/record" and recs[0]["phase"] == "development"
    assert recs[0]["track"] == "D" and recs[0]["world_distribution"]["world_id"] == "test/pool"
    ident = recs[0]["identity"]
    assert {k for k, v in ident.items() if v is None} <= {"registry_entry"} and ident["learner_name"] == "constant"
    assert ident["learner_version"].endswith("ConstantLearner/v1") and ident["learner_seed"] == 0
    assert ident["experiment_id"] == "test/v5/record" and ident["world_distribution_id"] == "test/pool"
    assert len(ident["source_commit"]) == 40 and ident["development"] is True and ident["phase"] == "development"
    assert recs[0]["architecture"]["version"] == ident["learner_version"] and recs[0]["learner_trains"] is False
    assert recs[0]["evaluation_protocol"] is None and recs[-1]["status"] == "completed"
    from crucible6.telemetry import load_run                           # the Observatory's normalised view
    view = load_run(p)
    assert not view.chain_errors and not view.invalid_lines and view.experiment_id == "test/v5/record"
    assert view.header["architecture"]["version"] == ident["learner_version"]
    assert view.header["learner_seed"] == 0 and view.header["source"]["commit"] == ident["source_commit"]
    assert all(r["schema"] == "crucible6.run_record" for r in recs) and [r["seq"] for r in recs] == list(
        range(len(recs)))
    with pytest.raises(RunRecordError):
        RunRecordWriter(p, "rec")                                      # never silently reopened / overwritten
    with pytest.raises(RunRecordError):
        RunRecordWriter(p, "rec", resume=True)                         # a finished run is not reopened
    with pytest.raises(ValueError):
        RunConfig(run_id="x", out_dir=tmp_path / "x", max_transitions=1, world_id="w")   # experiment_id is required
    with pytest.raises(ValueError):
        RunConfig(experiment_id="e", run_id="x", out_dir=tmp_path / "x", max_transitions=1)   # world_id is required
    with pytest.raises(ValueError):
        RunConfig(experiment_id="e", run_id="x", out_dir=tmp_path / "x", max_transitions=1, world_id="w",
                  development=False)                                   # confirmatory needs a registry entry
    with pytest.raises(ValueError):
        RunConfig(experiment_id="e", run_id="", out_dir=tmp_path / "x", max_transitions=1, world_id="w")
    L = ConstantLearner(CFG, 0)
    L.seed = None                                                      # the learner seed is part of the identity
    with pytest.raises(ValueError, match="learner_seed"):
        FusedRunner(L, fe, RunConfig(experiment_id="e", world_id="w", run_id="noseed", out_dir=tmp_path / "ns",
                                     max_transitions=10, budgets=())).run()
    assert not (tmp_path / "ns" / "run_record.jsonl").exists()       # refused before anything is written
    # resume of an unfinished run
    q = tmp_path / "q.jsonl"
    start = {k: v for k, v in recs[0].items() if k not in ("schema", "schema_version", "run_id", "seq",
                                                             "record_type", "time_utc", "prev_sha256")}
    w = RunRecordWriter(q, "run-q")
    w.write("run_start", **start)
    with pytest.raises((RunRecordError, SchemaError)):
        w.write("bogus")
    with pytest.raises(RunRecordError):
        w.write("progress", seq=7, training_metrics=None, experience={}, compute={})      # reserved keys
    w.close()
    w2 = RunRecordWriter(q, "run-q", resume=True)
    w2.write("run_end", termination_reason="budget_reached", experience=recs[-1]["experience"],
             compute=recs[-1]["compute"])
    w2.close()
    assert [r["record_type"] for r in read_run_record(q)] == ["run_start", "resume", "run_end"]
    raw = p.read_bytes()
    lines = raw.split(b"\n")
    edited = json.loads(lines[1])
    edited["bytes"] = 1
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b"\n".join([lines[0], json.dumps(edited, sort_keys=True).encode()] + lines[2:]))
    with pytest.raises(RunRecordError):
        read_run_record(bad)                                            # in-place edit breaks the chain
    bad.write_bytes(b"\n".join(lines[:1] + lines[2:]))
    with pytest.raises(RunRecordError):
        read_run_record(bad)                                            # a removed line breaks seq / chain
    bad.write_bytes(raw[:-5])
    with pytest.raises(RunRecordError):
        read_run_record(bad)                                            # truncation


class _Declares(RandomLearner):
    def capabilities(self):
        return frozenset({"predict_future", "plan", "propose_goal"})

    def predict_future(self, observation_history, candidate_action_sequence, horizon):
        return {"horizon": horizon}

    def plan(self, observation, budget=None):
        raise RuntimeError("planner diverged")

    def propose_goal(self, observation):
        raise CapabilityUnavailable("propose_goal")


def test_capabilities_unavailable_failed_ok():
    R = RandomLearner(CFG, 0)
    for name in OPTIONAL_CAPABILITIES:
        assert call_capability(R, name).status == "unavailable"
    D = _Declares(CFG, 0)
    assert call_capability(D, "predict_future", None, None, 3) == ("predict_future", "ok", {"horizon": 3}, None)
    r = call_capability(D, "plan", None)
    assert r.status == "failed" and "planner diverged" in r.error
    assert call_capability(D, "propose_goal", None).status == "failed"          # declared but unavailable
    assert call_capability(D, "consolidate").status == "unavailable"
    with pytest.raises(ValueError):
        call_capability(D, "read_minds")


def test_describe_architecture_of_every_adapter():
    descs = {L.name: L.describe_architecture() for L in (RandomLearner(CFG, 0), FrozenLearner(CFG, 0, hp=SMALL),
                                                          RecurrentPPO(CFG, 0, hp=SMALL), ConstantLearner(CFG, 0))}
    for d in descs.values():
        validate_architecture_description(d)
        assert d["external_memory"]["bytes"] == 0 and d["capabilities"] == []
        assert d["declared_priors"]["pretrained_weights"] is None
    assert descs["random"]["parameter_count"] == 0 and not descs["random"]["trains"]
    assert descs["frozen"]["parameter_count"] == descs["recurrent_ppo"]["parameter_count"] > 0
    assert descs["recurrent_ppo"]["trains"] and descs["recurrent_ppo"]["training_mechanisms"]
    assert descs["constant"]["declared_priors"]["track"] == "D"
    with pytest.raises(ValueError):
        validate_architecture_description({k: v for k, v in descs["random"].items() if k != "parameter_count"})


def test_object_path_v3_parallel_random_samples_symbols():
    from crucible6.config import M2Config, M3Config
    cfg = WorldConfig(height=10, width=10, m2=M2Config(), m3=M3Config())
    R = RandomLearner(cfg, 0)
    from crucible6 import schema
    shapes = schema.obs_shapes(cfg)
    obs = {"grid": np.zeros((5,) + shapes["grid"], np.float32), "vec": np.zeros((5,) + shapes["vec"], np.float32)}
    a = R.act(obs)
    R.space.validate(type(a)(np.asarray(a.physical_action_id), np.asarray(a.communication_symbols)))
    assert np.asarray(a.communication_symbols).shape == (5, cfg.m3.bandwidth)
    with pytest.raises(NotImplementedError):
        RecurrentPPO(cfg, 0, hp=SMALL)                                   # factorised heads: PopLearner, pending


def test_evaluation_transitions_match_a_hand_count(pool):
    """Energy-2 worlds, WAIT only: every agent acts on exactly 2 ticks per episode and every world resets after 2
    ticks, so 10 evaluation steps on 2 world slots x 3 agents are 5 episodes per slot: 60 active evaluation
    transitions on 20 world ticks, on both evaluation paths and in all three evaluation modes' counting."""
    from crucible6.benchmarks.runner import FrozenEvaluator
    p = _with_energies(pool, [[2, 2, 2]] * 3)
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=p, horizon=10, order="sequential").functional()
    blob = ConstantLearner(CFG, 0).save_checkpoint()
    for path in ("fused", "object"):
        out = FrozenEvaluator(fe, lambda: ConstantLearner(CFG, 0), path=path)(blob)
        assert out["evaluation_transitions"] == 60 and out["evaluation_environment_ticks"] == 20
        assert out["metrics"]["first_episodes"] == 6 and out["metrics"]["ep_len"] == 2.0


@pytest.mark.parametrize("kind", ["wm_dreamer", "ppo_rnd"])
def test_learner_counters_on_the_fused_path_are_exact(pool, tmp_path, kind):
    """Cores that keep exact counters (WS-WM: core.accounting): the harness books the core's own gradient updates,
    replayed and imagined transitions and FLOPs, checks the core's count of real transitions against its own, and
    never adds replayed or imagined transitions to experience."""
    if kind == "wm_dreamer":
        from crucible6.learn.wm import DreamerHParams
        from crucible6.learners.world_model_adapter import WorldModelLearner
        L = WorldModelLearner(DreamerHParams(n_steps=8, deter=32, groups=4, classes=4, hidden=32, embed=32,
                                             conv_channels=4, vec_hidden=16, dec_hidden=32, replay_rollouts=2,
                                             seq_batch=4, train_steps=2, imag_starts=16, horizon=3))
    else:
        from crucible6.learners.curiosity_adapter import CuriosityLearner
        L = CuriosityLearner("rnd", SMALL)
    L.initialize(CFG, 0)
    a0 = L.core.accounting(L.state)
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10).functional()
    res = FusedRunner(L, fe, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id=kind,
                                       out_dir=tmp_path / kind, max_transitions=100, chunk=2, budgets=(),
                                       keep_checkpoints=False)).run()
    a1 = L.core.accounting(L.state)
    run, comp = res["experience"]["run"], res["compute"]
    assert run["agent_environment_transitions"] == a1["agent_environment_transitions"] - a0[
        "agent_environment_transitions"] > 0
    assert run["agent_environment_transitions"] + run["inactive_slot_steps"] == run["environment_ticks"] * 3
    assert run["terminated"] + run["truncated"] == run["episodes_completed"]
    for k, m in (("gradient_updates", "gradient_updates"), ("replayed_transitions", "replayed_transitions"),
                 ("imagined_model_transitions", "imagined_model_transitions")):
        assert run[k] == a1[m] - a0[m], k
    assert comp["training_flops"] == a1["training_flops"] - a0["training_flops"] > 0
    if kind == "wm_dreamer":
        assert run["imagined_model_transitions"] > 0
    else:
        assert run["imagined_model_transitions"] == 0
        assert run["replayed_transitions"] == (SMALL.update_epochs - 1) * run["agent_environment_transitions"]
