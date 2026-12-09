"""WS-CAM adapter tests (WORKSTREAMS_D section 3): observation isolation, action validity, byte-identical checkpoints,
real parameter updates (and a frozen control that does not change), describe_architecture, exact replay of CAM's own
learner, variants. CPU only; a small CAM configuration keeps the learning tests fast (the baseline configuration is
built for the parameter count)."""
import ast
import copy
from pathlib import Path

import jax
import numpy as np
import pytest
import torch

from crucible6 import schema
from crucible6.config import M2Config, M3Config, M4Config, WorldConfig
from crucible6.env import VecEnv, cell_solid, observe, public_params
from crucible6.env.capabilities import action_space
from crucible6.env.experience import EpisodeClock, Transition, split_step
from crucible6.env.observation import ObservationLayout
from crucible6.env.pool import WorldPool
from crucible6.learners.cam.codec import ActionCodec, ObsCodec
from crucible6.learners.cam_adapter import ABSENT_MECHANISMS, VARIANTS, CamAdapter
from crucible6.learners.interface import (ARCHITECTURE_KEYS, COMPUTE_COUNTER_KEYS, EvaluationViolation, FrozenView,
                                          Learner, UpdateBudget, UpdateReport, call_capability,
                                          validate_architecture_description)

SRC = Path(__file__).resolve().parents[1] / "src" / "crucible6"
CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
TINY = {"model": {"d": 32, "dh": 48, "layers": 1, "heads": 2, "dk": 16, "dv": 16, "mem_slots": 16, "skills": 4,
                  "ds": 8, "da": 16, "ens": 2}, "seg_len": 4, "threads": 2}
BASE_PARAMS = 25_521_102          # SLCore(base.yaml model) at 190daabe6; docs/CAM_AUDIT.md section 4.1
ARCH_KEYS, COMPUTE_KEYS = ARCHITECTURE_KEYS, COMPUTE_COUNTER_KEYS


@pytest.fixture(scope="module")
def pool():
    return WorldPool.build(CFG, [21, 22], workers=2)


def tiny(variant="CAM-baseline", seed=0, **extra):
    L = CamAdapter(variant, overrides=dict(copy.deepcopy(TINY), **extra))
    L.initialize(CFG, seed)
    return L


def step_env(L, env, clock, obs):
    """One object-path harness step (contract v5 5.1 / 4.1): act, VecEnv.step, split_step, observe."""
    a = L.act(obs)
    nxt, r, done, info = env.step(np.asarray(a.physical_action_id))
    hh = clock.step(info["world_done"])
    tr, _ev = split_step(obs, a, nxt, r, done, info, hh)        # the evaluator record never reaches the learner
    L.observe(tr)
    return nxt


def run(L, env, steps, seed=0):
    obs = env.reset(jax.random.PRNGKey(seed))
    clock = EpisodeClock(env.n_worlds, env.horizon)
    reports = []
    for _ in range(steps):
        obs = step_env(L, env, clock, obs)
        reports.append(L.update(UpdateBudget()))
    return obs, reports


def rep(r, k):
    assert isinstance(r, UpdateReport)
    return getattr(r, k)


def params_of(L):
    return {k: v.detach().clone() for k, v in L.model.state_dict().items()}


# ------------------------------------------------------------------------------------------------ description
def test_describe_architecture_reports_priors_parameters_memory_compute():
    L = CamAdapter("CAM-baseline")
    L.initialize(WorldConfig(), 0)
    d = L.describe_architecture()
    assert all(k in d for k in ARCH_KEYS)
    assert d["parameter_count"] == BASE_PARAMS == sum(p.numel() for p in L.model.parameters())
    assert sum(d["parameter_groups"].values()) == BASE_PARAMS
    assert d["contract_version"] == "crucible6.learner/v5" and d["trains"] is True
    pri = d["declared_priors"]
    assert pri["pretrained_weights"] is None and pri["language"] is None and pri["demonstrations"] is None
    mem = d["external_memory"]
    assert mem["bytes"] >= 0 and "episodic" in mem["kind"] and mem["mem_slots"] == 256
    assert all(k in d["compute_counters"] for k in COMPUTE_KEYS)
    assert d["capabilities"] == ["predict_action_effect"]
    assert d["source"]["commit"].startswith("190daabe6") and len(d["source"]["vendored_sha256"]) == 6
    assert {m["part"] for m in d["modifications"]} >= {"observation encoder", "action head", "symbol head"}
    assert "planning" in d["absent_mechanisms"] and d["flops_method"]
    assert isinstance(L, Learner)
    validate_architecture_description(d)


def test_variants_are_switches_with_hypotheses_and_absent_mechanisms_are_refused():
    base = CamAdapter("CAM-baseline").cfg
    for name, v in VARIANTS.items():
        assert v.hypothesis and v.prior_evidence
        cfg = CamAdapter(name).cfg
        diff = {k for k in cfg if cfg[k] != base[k]}
        assert diff == set(v.overrides), (name, diff)
    assert CamAdapter("CAM-no-world-model").cfg["wm_coef"] == 0.0
    assert CamAdapter("CAM-no-episodic-memory").cfg["mode"] == "gru"
    assert CamAdapter("CAM-no-skills").cfg["model"]["skills"] == 1
    for missing in ("CAM-no-planning", "CAM-no-causal-prediction", "CAM-improved-v1"):
        with pytest.raises(ValueError, match="absent mechanisms"):
            CamAdapter(missing)
    assert {"planning", "causal_prediction"} <= set(ABSENT_MECHANISMS)


# ------------------------------------------------------------------------------------------------ isolation
def test_act_accepts_only_the_packed_observation():
    L = tiny()
    shp = schema.obs_shapes(CFG)
    obs = {"grid": np.zeros((2,) + shp["grid"], np.float32), "vec": np.zeros((2,) + shp["vec"], np.float32)}
    L.act(obs)
    for extra in ("params", "state", "seed", "info", "world_seed"):
        with pytest.raises(ValueError):
            L.act(dict(obs, **{extra: np.zeros(1)}))
    with pytest.raises(TypeError):
        L.act([obs["grid"], obs["vec"]])
    with pytest.raises(ValueError):
        L.act({"grid": obs["grid"][..., :-1], "vec": obs["vec"]})
    o5 = ObservationLayout(CFG).split(obs)                      # the named v5 form is accepted and equivalent
    M1, M2 = tiny(seed=8), tiny(seed=8)
    np.testing.assert_array_equal(M1.act(obs).physical_action_id, M2.act(o5).physical_action_id)


def test_hidden_laws_reach_the_learner_only_through_observations(pool):
    """Two worlds with the same state but different hidden chemistry give the same observation, hence the same CAM
    input features and (same seed) the same decisions."""
    p, s = pool.params[0], pool.states[0]
    p2 = copy.deepcopy(p)
    p2["species_mu"] = p2["species_mu"] + 7                     # hidden laws (schema.HIDDEN_PARAMS)
    p2["rx_activation"] = p2["rx_activation"] + 3
    assert {"species_mu", "rx_activation"} <= set(schema.HIDDEN_PARAMS)
    o1 = observe(np, CFG, public_params(p), s, solid=cell_solid(np, CFG, p, s))
    o2 = observe(np, CFG, public_params(p2), s, solid=cell_solid(np, CFG, p2, s))
    np.testing.assert_array_equal(o1["grid"], o2["grid"])
    np.testing.assert_array_equal(o1["vec"], o2["vec"])
    L1, L2 = tiny(seed=3), tiny(seed=3)
    f1 = L1.obs_codec.features(o1["grid"], o1["vec"])
    f2 = L2.obs_codec.features(o2["grid"], o2["vec"])
    for a, b in zip(f1, f2):
        assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    np.testing.assert_array_equal(L1.act(dict(o1)).physical_action_id, L2.act(dict(o2)).physical_action_id)


def test_observe_reads_only_the_transition_fields():
    L = tiny()
    shp = schema.obs_shapes(CFG)
    obs = {"grid": np.zeros((3,) + shp["grid"], np.float32), "vec": np.zeros((3,) + shp["vec"], np.float32)}
    a = L.act(obs)
    seen = set()

    class Strict:
        _ok = {"declared_reward": np.ones(3, np.float32), "terminated": np.zeros(3, bool),
               "truncated": np.zeros(3, bool), "active": np.ones(3, bool), "observation_t_plus_1": obs,
               "observation_t": obs, "action_t": a}

        def __getattr__(self, k):
            if k not in self._ok:
                raise AttributeError(f"the learner asked for {k!r}")
            seen.add(k)
            return self._ok[k]

    L.observe(Strict())
    assert seen <= {"declared_reward", "terminated", "truncated", "active", "observation_t_plus_1"}


def test_adapter_code_imports_no_world_or_evaluator_internals():
    allowed = {"crucible6.schema", "crucible6.config", "crucible6.env.capabilities", "crucible6.env.observation",
               "crucible6.learners.interface", "crucible6.learners.cam.codec", "crucible6.learners.cam.sl_import",
               "crucible6.learners.cam.util", "crucible6.learners.cam.fastpath"}
    files = [SRC / "learners" / "cam_adapter.py"] + [f for f in (SRC / "learners" / "cam").glob("*.py")]
    for f in files:
        pkg = ["crucible6"] + list(f.relative_to(SRC).parent.parts)
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = pkg[: len(pkg) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
                mods = [mod] if node.module else [f"{mod}.{a.name}" for a in node.names]
                assert all(m in allowed for m in mods), (f.name, mods)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module]
                assert not any(n and n.startswith("crucible6") and n not in allowed for n in names), (f.name, names)
        text = f.read_text()
        assert "HIDDEN_PARAMS" not in text and "evalx" not in text and "camlive" not in text.lower()


# ------------------------------------------------------------------------------------------------ actions
@pytest.mark.parametrize("cfg", [WorldConfig(), WorldConfig(m2=M2Config()),
                                 WorldConfig(m2=M2Config(), m3=M3Config(channel="parallel")),
                                 WorldConfig(m2=M2Config(), m3=M3Config(), m4=M4Config())],
                         ids=["v1-discrete", "v2-sequential", "v3-parallel-symbols", "v4-sequential-symbols"])
def test_actions_are_valid_ids_of_the_configuration(cfg):
    codec = ActionCodec(cfg)
    space = action_space(cfg)
    n, bw = space.n_physical, space.communication_bandwidth
    assert codec.n == n == schema.n_actions(cfg) and codec.bandwidth == bw and codec.names == list(space.names)
    assert codec.kind == ("discrete" if (n <= 24 and bw == 0) else "sequential")
    for a in range(n):                                          # every id is reachable and round-trips
        sym = np.arange(bw, dtype=np.int32) % (cfg.n_symbols + 1) if bw else None
        labs = codec.to_labels(a, sym)
        if codec.kind == "sequential":
            pre = []
            for lab in labs:
                assert lab in codec.allowed(pre)
                pre.append(lab)
            assert codec.allowed(pre) == ["END"]
        got, s = codec.to_action(labs)
        assert got == a and (s is None if not bw else np.array_equal(s, sym))
    L = CamAdapter("CAM-baseline", overrides=copy.deepcopy(TINY))
    L.initialize(cfg, 5)
    shp = schema.obs_shapes(cfg)
    rng = np.random.default_rng(0)
    for _ in range(3):
        obs = {"grid": rng.random((4, 3) + shp["grid"], dtype=np.float32),
               "vec": rng.standard_normal((4, 3) + shp["vec"]).astype(np.float32)}
        act = L.act(obs)
        ids = np.asarray(act.physical_action_id)
        assert ids.shape == (4, 3) and ids.dtype == np.int32 and ((ids >= 0) & (ids < n)).all()
        if bw:
            s = np.asarray(act.communication_symbols)
            assert s.shape == (4, 3, bw) and ((s >= 0) & (s <= cfg.n_symbols)).all()
        else:
            assert act.communication_symbols is None
        space.validate(act)
        L.observe(Transition(obs, act, obs, np.zeros((4, 3), np.float32), np.zeros((4, 3), bool),
                             np.zeros((4, 3), bool), np.ones((4, 3), bool)))


def test_obs_codec_is_lossless_up_to_8_bit_quantisation():
    for cfg in (WorldConfig(), WorldConfig(m2=M2Config())):
        c = ObsCodec(cfg)
        shp = schema.obs_shapes(cfg)
        g = np.random.default_rng(1).random((5,) + shp["grid"], dtype=np.float32)
        img = c.images(g)
        assert img.shape == (5, c.G, c.G, 12) and img.dtype == np.uint8 and c.G <= 16
        flat = img.reshape(5, -1, 12)[:, : c.items].reshape(5, c.V, c.V, c.pages * 12)[..., : c.C]
        np.testing.assert_allclose(flat / 255.0, g, atol=0.5 / 255 + 1e-7)
        names = schema.obs_vec_fields(cfg)
        assert set(c.num_names) | set(c.excluded_vec) == set(names)
        assert all(n.startswith(("last_action_", "own_utter_")) for n in c.excluded_vec)


# ------------------------------------------------------------------------------------------------ learning
def test_parameters_change_under_update_with_exact_replay_and_a_frozen_control_does_not(pool):
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=8)
    L = tiny(seed=1)
    p0 = params_of(L)
    _, reps = run(L, env, 12)
    done = [r for r in reps if rep(r, "performed")]
    assert done, "no update ran"
    r0 = done[0]
    assert rep(r0, "gradient_updates") > 0 and rep(r0, "consumed_transitions") == 6 * 4
    # contract v5 6: replayed = presentations beyond first use (PPO: the second epoch, unless target KL stops it)
    assert rep(r0, "replayed_transitions") in (0, 6 * 4) and rep(r0, "training_flops") > 0
    assert rep(r0, "replayed_transitions") == 6 * 4 * (rep(r0, "gradient_updates") - 1)   # 1 minibatch / epoch
    assert rep(r0, "metrics")["mismatch"] < 1e-4               # CAM's learner replays the adapter's decisions exactly
    changed = [k for k, v in params_of(L).items() if not torch.equal(v, p0[k])]
    assert len(changed) >= 0.5 * len(p0)
    cc = L.describe_architecture()["compute_counters"]
    assert cc["gradient_updates"] == sum(rep(r, "gradient_updates") for r in done) and cc["inference_flops"] > 0
    assert cc["imagined_transitions"] == 0 and cc["planning_flops"] == 0

    F = tiny(seed=1, learning=False)                            # frozen control: same data, no learning
    q0 = params_of(F)
    _, freps = run(F, env, 12)
    assert not any(rep(r, "performed") for r in freps)
    assert all(torch.equal(v, q0[k]) for k, v in params_of(F).items())
    assert F.describe_architecture()["trains"] is False


def test_update_respects_the_gradient_step_budget(pool):
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=8)
    L = tiny(seed=2)
    obs = env.reset(jax.random.PRNGKey(0))
    clock = EpisodeClock(env.n_worlds, env.horizon)
    for _ in range(4):
        obs = step_env(L, env, clock, obs)

    def Budget(k):
        return UpdateBudget(gradient_steps=k)

    p0 = params_of(L)
    r = L.update(Budget(0))
    assert not rep(r, "performed") and "budget" in rep(r, "skipped_reason")
    assert all(torch.equal(v, p0[k]) for k, v in params_of(L).items())
    plan = L.planned_gradient_steps()
    assert plan == 2                                            # 2 epochs x ceil(6 rows / 32)
    r = L.update(Budget(plan))
    assert rep(r, "performed") and 0 < rep(r, "gradient_updates") <= plan


def test_inactive_actor_is_rolled_back_and_is_not_experience():
    L = tiny()
    shp = schema.obs_shapes(CFG)
    rng = np.random.default_rng(2)
    obs = {"grid": rng.random((3,) + shp["grid"], dtype=np.float32), "vec": np.zeros((3,) + shp["vec"], np.float32)}
    L.act(obs)
    L.observe(Transition(obs, None, obs, np.zeros(3, np.float32), np.zeros(3, bool), np.zeros(3, bool),
                         np.ones(3, bool)))
    before = {k: v.clone() for k, v in L.state.items()}
    a = L.act(obs)
    L.observe(Transition(obs, a, obs, np.ones(3, np.float32), np.zeros(3, bool), np.zeros(3, bool),
                         np.array([True, False, True])))
    for k, v in L.state.items():
        assert torch.equal(v[1], before[k][1]), k               # the dead slot's belief and memory are untouched
    assert len(L.open[1].steps) == 1 and len(L.open[0].steps) == 2
    assert L.describe_architecture()["other_counters"]["inactive_rollbacks"] == 1


# ------------------------------------------------------------------------------------------------ checkpoints
def test_checkpoint_save_load_is_byte_identical_and_resumes_exactly(pool):
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=8)
    L = tiny(seed=4)
    obs, reps = run(L, env, 7)                                   # one update done, partial chunks pending
    assert any(rep(r, "performed") for r in reps) and any(c.steps for c in L.open)
    blob = L.save_checkpoint()
    M = tiny(seed=99)                                           # a different seed: everything must come from the blob
    M.load_checkpoint(blob)
    assert M.save_checkpoint() == blob
    a1, a2 = L.act(obs), M.act(obs)                             # identical RNG, belief, memory, weights
    np.testing.assert_array_equal(a1.physical_action_id, a2.physical_action_id)
    assert L.save_checkpoint() == M.save_checkpoint()           # also with a pending (acted, unobserved) step
    with pytest.raises(ValueError):
        other = CamAdapter("CAM-no-world-model", overrides=copy.deepcopy(TINY))
        other.initialize(CFG, 0)
        other.load_checkpoint(blob)


# ------------------------------------------------------------------------------------------------ capability
def test_predict_action_effect_uses_the_world_model_without_side_effects():
    L = tiny(seed=6)
    shp = schema.obs_shapes(CFG)
    rng = np.random.default_rng(3)
    obs = {"grid": rng.random((2, 3) + shp["grid"], dtype=np.float32),
           "vec": rng.standard_normal((2, 3) + shp["vec"]).astype(np.float32)}
    L.act(obs)
    L.observe(Transition(obs, None, obs, np.zeros((2, 3), np.float32), np.zeros((2, 3), bool),
                         np.zeros((2, 3), bool), np.ones((2, 3), bool)))
    st = {k: v.clone() for k, v in L.state.items()}
    w = params_of(L)
    out = L.predict_action_effect(obs, np.full((2, 3), 1, np.int32))
    assert out["reward"].shape == (2, 3) and out["p_episode_end"].shape == (2, 3)
    assert out["next_observation_embedding"].shape == (2, 3, TINY["model"]["d"])
    assert (out["ensemble_disagreement"] >= 0).all()
    other = L.predict_action_effect(obs, np.full((2, 3), 0, np.int32))
    assert not np.allclose(other["next_observation_embedding"], out["next_observation_embedding"])
    assert all(torch.equal(v, st[k]) for k, v in L.state.items())
    assert all(torch.equal(v, w[k]) for k, v in params_of(L).items())
    assert call_capability(L, "predict_action_effect", obs, np.zeros((2, 3), np.int32)).status == "ok"
    assert call_capability(L, "plan", obs).status == "unavailable"


def test_flop_counter_sees_the_inference_fast_path_and_the_training_path_alike():
    """act() runs CAM in eval mode (nn.TransformerEncoderLayer's fused fast path), update() in train mode (SDPA): both
    paths must be counted, and identically for the same forward."""
    from crucible6.learners.cam.util import counting
    L = CamAdapter("CAM-baseline")
    L.initialize(WorldConfig(), 0)
    shp = schema.obs_shapes(WorldConfig())
    g = np.random.default_rng(0).random((3,) + shp["grid"], dtype=np.float32)
    b = L.sl.featurize.collate(L.obs_codec.features(g, np.zeros((3,) + shp["vec"], np.float32)), "cpu")
    out = {}
    for mode in ("eval", "train"):
        getattr(L.model, mode)()
        with torch.no_grad(), counting() as fc:
            L.model.encode(b)
        out[mode] = fc.flops
    L.model.eval()
    d, n_tok, dff = 192, 1 + 11 + 100, 384                     # family + 11 numbers + 10x10 image cells
    layer = 2 * n_tok * d * 3 * d + 4 * n_tok * n_tok * d + 2 * n_tok * d * d + 4 * n_tok * d * dff
    assert out["eval"] == out["train"] and out["eval"] >= 3 * 2 * layer


def _eval_rollout(L, env, obs, steps):
    """A frozen-evaluation rollout on the object path: act / observe every step, episode resets from `done`."""
    clock = EpisodeClock(env.n_worlds, env.horizon)
    ended, checked = None, 0
    for _ in range(steps):
        a = L.act(obs)
        if ended is not None:                                   # the actors whose episode ended start empty
            checked += 1
            assert (L.pending["pre"]["ptr"][ended] == 0).all() and (L.pending["pre"]["mg"][ended] <= -1e3).all()
        nxt, r, done, info = env.step(np.asarray(a.physical_action_id))
        tr, _ = split_step(obs, a, nxt, r, done, info, clock.step(info["world_done"]))
        L.observe(tr)
        d = np.asarray(done, bool).reshape(-1)
        L.reset_episode_state(d)
        ended = torch.as_tensor(np.flatnonzero(d)) if d.any() else None
        assert not L.update(UpdateBudget()).performed
        obs = nxt
    return obs, checked


def test_frozen_evaluation_leaves_knowledge_state_unchanged(pool):
    """Lead ruling + contract v5 5.4: in evaluation mode CAM acts and observes (its previous reward is the declared
    reward, exactly as in training), its episodic memory is reset at every episode start, and knowledge_state()
    (weights, optimiser, experience buffers, learner statistics) is unchanged by the rollout; no experience is
    collected and update() refuses."""
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=4)
    L = tiny(seed=7)
    obs, _ = run(L, env, 6)                                     # one update done, partial chunks open
    E = tiny(seed=0)
    E.load_checkpoint(L.save_checkpoint())
    E.set_evaluation_mode(True)
    assert E.evaluation_mode
    k0 = E.knowledge_state()
    n_obs, n_ev = E.counters["observed_transitions"], E.counters["evaluation_transitions"]
    _, checked = _eval_rollout(E, env, obs, 9)
    assert checked >= 1
    assert E.knowledge_state() == k0
    assert E.counters["observed_transitions"] == n_obs and E.counters["evaluation_transitions"] > n_ev
    E.act(obs)
    with pytest.raises(RuntimeError, match="before the previous decision"):
        E.act(obs)


def test_evaluation_mode_observe_never_touches_weights_or_buffers_and_training_resumes_identically(pool):
    """An evaluation interlude on the training learner itself changes nothing that training sees: afterwards the learner
    is byte-identical (checkpoint) to a twin that never evaluated, and both act identically."""
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=4)
    A, B = tiny(seed=3), tiny(seed=3)
    obs_a, _ = run(A, env, 6)
    env2 = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=4)
    obs_b, _ = run(B, env2, 6)
    np.testing.assert_array_equal(obs_a["grid"], obs_b["grid"])
    w = params_of(A)
    buf = (len(A.ready), [len(c.steps) for c in A.open], [[id(x) for x in c.steps] for c in A.open])
    A.set_evaluation_mode(True)
    shp = schema.obs_shapes(CFG)
    big = {"grid": np.random.default_rng(1).random((5, 4) + shp["grid"], dtype=np.float32),
           "vec": np.zeros((5, 4) + shp["vec"], np.float32)}       # a different actor count in evaluation
    for t in range(3):
        a = A.act(big)
        A.observe(Transition(big, a, big, np.ones((5, 4), np.float32), np.zeros((5, 4), bool), np.zeros((5, 4), bool),
                             np.ones((5, 4), bool)))
        assert all(torch.equal(v, w[k]) for k, v in params_of(A).items())
        assert (len(A.ready), [len(c.steps) for c in A.open], [[id(x) for x in c.steps] for c in A.open]) == buf
    A.set_evaluation_mode(False)
    c = dict(A.counters)
    A.counters.update(B.counters)                               # accounting differs by design (evaluation counted)
    assert A.save_checkpoint() == B.save_checkpoint()
    A.counters.update(c)
    np.testing.assert_array_equal(A.act(obs_a).physical_action_id, B.act(obs_b).physical_action_id)


def test_trial_and_episode_resets():
    """reset_trial_state clears belief and memory and cuts the trial objective at the last recorded step;
    reset_episode_state starts an episode inside a trial (harness-driven trials) or a trial (one-episode trials)."""
    shp = schema.obs_shapes(CFG)
    obs = {"grid": np.random.default_rng(4).random((3,) + shp["grid"], dtype=np.float32),
           "vec": np.zeros((3,) + shp["vec"], np.float32)}
    z = np.zeros(3, bool)
    for K in (None, 1):
        L = tiny(trial_episodes=K)
        for _ in range(2):
            a = L.act(obs)
            L.observe(Transition(obs, a, obs, np.zeros(3, np.float32), z, z, np.ones(3, bool)))
        L.reset_episode_state(np.array([True, False, False]))
        assert bool(L.pending_newep[0]) and bool(L.pending_reset[0]) == (K == 1)
        assert L.open[0].steps[-1]["trial_end"] == (K == 1)
        L.reset_trial_state(np.array([False, True, False]))
        assert bool(L.pending_reset[1]) and L.open[1].steps[-1]["trial_end"]
        assert not L.pending_reset[2] and not L.open[2].steps[-1]["trial_end"]
        a = L.act(obs)
        for i in (1,) + ((0,) if K == 1 else ()):
            assert int(L.pending["pre"]["ptr"][i]) == 0 and bool((L.pending["pre"]["mg"][i] <= -1e3).all())
        assert int(L.pending["pre"]["ptr"][2]) == 2


def test_flop_accounting_modes_do_not_change_numerics_and_calibration_is_exact_for_discrete_actions(pool):
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=8)
    out = {}
    for mode in ("exact", "calibrated", "off"):
        L = tiny(seed=11, flops=mode, flops_recalibrate={"act": 5, "update": 2})
        run(L, env, 13)                                         # 3 updates, 13 acts
        out[mode] = (L.save_checkpoint(), L.counters["training_flops"], L.counters["inference_flops"],
                     params_of(L), L._fcal)
    ex, ca, off = out["exact"], out["calibrated"], out["off"]
    for k, v in ex[3].items():                                  # accounting never changes the numerics
        assert torch.equal(v, ca[3][k]) and torch.equal(v, off[3][k])
    assert ca[1] == pytest.approx(ex[1], rel=1e-9) and ca[2] == pytest.approx(ex[2], rel=1e-9)
    assert ca[4]["update_exact"] < ca[4]["update_calls"] and ca[4]["act_exact"] < ca[4]["act_calls"]
    assert off[1] is None and off[2] is None


def test_goal_embedding_cache_is_bit_identical_to_recomputation():
    L = tiny(seed=12)
    for n in (3, 7):
        ge = L._goal_embedding(n)
        with torch.no_grad():
            fresh = L.model.encode_goal(L.sl.featurize.collate([L.gfeat] * n, "cpu"))
        assert torch.equal(ge, fresh) and L._goal_embedding(n) is ge
    L._wver += 1
    assert L._goal_embedding(7) is not ge


def test_knowledge_state_excludes_episode_state_but_tracks_learning(pool):
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=8)
    L = tiny(seed=13)
    k0 = L.knowledge_state()
    L.reset_episode_state()
    assert L.knowledge_state() == k0                            # episode state is not knowledge
    run(L, env, 1)
    assert L.knowledge_state() != k0                            # experience buffers are


def test_cam_runs_in_the_v5_object_harness_with_frozen_evaluation(pool, tmp_path):
    """End to end through WS-LI's harness: ObjectRunner trains CAM (act / observe / episode and trial resets / update
    every step, run record, log-spaced checkpoints) and FrozenEvaluator evaluates each checkpoint on the object path
    with a fresh CAM loaded from the bytes; its knowledge_state check passes and the training learner is untouched."""
    from crucible6.benchmarks.runner import FrozenEvaluator, ObjectRunner, RunConfig
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10)
    fe_eval = VecEnv(CFG, "jax", n_worlds=3, mode="viability", pool=pool, horizon=10, order="sequential").functional()
    L = tiny(seed=5)
    p0 = params_of(L)
    ev = FrozenEvaluator(fe_eval, lambda: tiny(seed=0), n_steps=12, path="object")
    r = ObjectRunner(L, env, RunConfig(run_id="cam", experiment_id="test/cam", world_id="test/pool",
                                       out_dir=tmp_path / "cam", max_transitions=90, budgets=(30, 60),
                                       keep_checkpoints=False), evaluator=ev).run()
    run_ = r["experience"]["run"]
    assert run_["learner_updates"] >= 1 and run_["gradient_updates"] == L.counters["gradient_updates"] > 0
    assert not all(torch.equal(v, p0[k]) for k, v in params_of(L).items())
    assert r["evaluations"] and all(e["knowledge_state_unchanged"] and e["evaluation_path"] == "object"
                                    for e in r["evaluations"])
    assert all(e["evaluation_transitions"] > 0 for e in r["evaluations"])
    blob = L.save_checkpoint()
    ev(blob)                                                    # evaluating again leaves the training learner as is
    assert L.save_checkpoint() == blob
