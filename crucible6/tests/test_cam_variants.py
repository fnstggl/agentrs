"""WS-CAMV tests (docs/CAM_VARIANTS.md): CAM-ensdis-1 is a separate learner, CAM-baseline is untouched, the drive OFF is
bit-identical to CAM-baseline, the signal is what the design says, and Phase-1 acceptance in the style of
tests/test_v5_conformance.py (isolation, action validity, byte-identical checkpoints, parameter updates, frozen
control, exact accounting). CPU only; a small CAM configuration keeps the learning tests fast."""
import ast
import copy
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
import pytest
import torch

from crucible6 import schema
from crucible6.benchmarks.evaluator_stream import EvaluatorStream, provenance_observer
from crucible6.benchmarks.runner import FrozenEvaluator, ObjectRunner, RunConfig
from crucible6.config import M2Config, WorldConfig
from crucible6.env import VecEnv
from crucible6.env.capabilities import Action, action_space
from crucible6.env.experience import Transition
from crucible6.env.observation import ObservationLayout
from crucible6.env.pool import WorldPool
from crucible6.learners import cam_adapter as CA
from crucible6.learners.cam.codec import UnsupportedLayout
from crucible6.learners.cam.sl_import import load as load_sl
from crucible6.learners.cam_adapter import ABSENT_MECHANISMS, CamAdapter
from crucible6.learners.cam_variants import ENSDIS, INTRINSIC_DEFAULTS, CamEnsDisAdapter
from crucible6.learners.interface import FrozenView, Learner, UpdateBudget, validate_architecture_description

SRC = Path(__file__).resolve().parents[1] / "src" / "crucible6"
CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
TINY = {"model": {"d": 32, "dh": 48, "layers": 1, "heads": 2, "dk": 16, "dv": 16, "mem_slots": 16, "skills": 4,
                  "ds": 8, "da": 16, "ens": 3}, "seg_len": 4, "threads": 2}
T = TINY["seg_len"]
EXACT = 1e-6            # sl's replay of its own decisions: ~4e-8 in float32 (CAM_ADAPTER 2)
BASE_PARAMS = 25_521_102


def base(seed=0, **extra):
    L = CamAdapter("CAM-baseline", overrides=dict(copy.deepcopy(TINY), **extra))
    L.initialize(CFG, seed)
    return L


def ensdis(seed=0, coef=None, **extra):
    L = CamEnsDisAdapter(overrides=dict(copy.deepcopy(TINY), **extra),
                         intrinsic=None if coef is None else {"coef": coef})
    L.initialize(CFG, seed)
    return L


def digest(sd: dict) -> str:
    h = hashlib.sha256()
    for k, v in sd.items():
        h.update(k.encode())
        h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def adam_digest(L) -> str:
    h = hashlib.sha256()
    for i, s in sorted(L.ppo.opt.state_dict()["state"].items()):
        for k in sorted(s):
            v = s[k]
            h.update(f"{i}/{k}".encode())
            h.update(v.contiguous().numpy().tobytes() if torch.is_tensor(v) else repr(v).encode())
    return h.hexdigest()


def lives(n: int, steps: int, seed: int):
    """Scripted lives (as tests/test_cam_adapter_chunks.py): actor 0 never dies, the others live 1..3T steps and stay
    dead 0..2T steps, so actors fall out of phase and adapter 6.0 drops open chunks."""
    rng = np.random.default_rng(seed)
    alive = np.zeros((steps, n), bool)
    death = np.zeros((steps, n), bool)
    reset_dead = np.zeros((steps, n), bool)
    for i in range(n):
        t = 0
        while t < steps:
            life, gap = (steps + 1, 0) if i == 0 else (int(rng.integers(1, 3 * T + 1)), int(rng.integers(0, 2 * T + 1)))
            a = min(life, steps - t)
            alive[t:t + a, i] = True
            if a == life and t + a - 1 < steps:
                death[t + a - 1, i] = True
            t += a
            if gap:
                g = min(gap, steps - t)
                if g == gap and t + g - 1 < steps:
                    reset_dead[t + g - 1, i] = True
                t += g
    return alive, death, reset_dead


def drive(L, steps=64, seed=0, n=8):
    """Object-path harness order (act, observe, reset_episode_state(done), update) over scripted lives and random
    observations and rewards. Returns what must match between two learners."""
    alive, death, reset_dead = lives(n, steps, seed)
    shp = schema.obs_shapes(CFG)
    rng = np.random.default_rng(seed + 100)
    obs_of = lambda: {"grid": rng.random((n,) + shp["grid"], dtype=np.float32),      # noqa: E731
                      "vec": rng.standard_normal((n,) + shp["vec"]).astype(np.float32)}
    obs = obs_of()
    L.reset_episode_state(np.ones(n, bool))
    out = {"actions": [], "updates": [], "params": [], "adam": [], "intr": [], "update_steps": []}
    for t in range(steps):
        a = L.act(obs)
        out["actions"].append(np.asarray(a.physical_action_id).copy())
        nxt = obs_of()
        done = death[t] | reset_dead[t]
        act = alive[t]
        r = np.where(act, (rng.random(n) < 0.2) * rng.standard_normal(n), 0.0).astype(np.float32)
        L.observe(Transition(obs, a, nxt, r, act & done, np.zeros(n, bool), act))
        out["intr"].append(getattr(L, "last_intrinsic", None))
        L.reset_episode_state(done)
        rep = L.update(UpdateBudget())
        if rep.performed:
            out["updates"].append(rep.metrics)
            out["update_steps"].append(t)
            out["params"].append(digest(L.model.state_dict()))
            out["adam"].append(adam_digest(L))
        obs = nxt
    out["active"] = int(alive.sum())
    return out


SHARED = ("pg", "vf", "ent", "wm", "kl", "clipfrac", "mismatch", "adv_std", "ret_mean", "rows", "transitions",
          "discarded_transitions", "early_stopped")


# ------------------------------------------------------------------------------------------------ CAM-baseline intact
def test_vendor_and_cam_baseline_are_untouched():
    sl = load_sl()                                    # verifies every vendored file's sha256 (VENDOR.json)
    vj = json.loads((SRC / "learners" / "cam" / "vendor" / "VENDOR.json").read_text())
    assert set(sl.sha256.values()) == {f["sha256"] for f in vj["files"].values()}
    assert ENSDIS not in CA.VARIANTS and "intrinsic_reward" in ABSENT_MECHANISMS
    assert CamAdapter("CAM-baseline").cfg.get("intrinsic") is None
    # constructing and training the variant leaves CAM-baseline's numerics exactly as they were
    before = drive(base(), steps=40)
    drive(ensdis(), steps=40)
    after = drive(base(), steps=40)
    assert before["params"] == after["params"] and before["adam"] == after["adam"]
    assert all(np.array_equal(x, y) for x, y in zip(before["actions"], after["actions"]))
    assert type(base().ppo) is sl.learner.PPO          # CAM-baseline keeps sl's own PPO class
    # nothing in the variant module edits the adapter or vendored modules (no attribute assignment on them)
    tree = ast.parse((SRC / "learners" / "cam_variants.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            for tgt in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                if not isinstance(tgt, (ast.Attribute, ast.Subscript)):
                    continue                                  # a local name, not an attribute of a module or class
                base_name = tgt
                while isinstance(base_name, (ast.Attribute, ast.Subscript)):
                    base_name = base_name.value
                assert not (isinstance(base_name, ast.Name) and base_name.id in ("CA", "CamAdapter", "sl")), \
                    ast.unparse(tgt)


@pytest.mark.parametrize("force_path", [False, True], ids=["off", "off-through-r_ppo-path"])
def test_drive_off_is_bit_identical_to_cam_baseline(force_path):
    """coef 0: the signal is computed (and reported) but PPO sees the declared reward: same actions, update statistics,
    parameters and Adam state at every update as CAM-baseline, under deaths. With the r_ppo path forced (the PPO
    subclass swaps rewards for GAE and the replay), still bit-identical: the plumbing is exact."""
    b = drive(base(), steps=96)
    Lv = ensdis(coef=0.0)
    Lv._force_r_ppo = force_path
    v = drive(Lv, steps=96)
    assert len(b["updates"]) == len(v["updates"]) >= 3
    assert all(np.array_equal(x, y) for x, y in zip(b["actions"], v["actions"]))
    assert b["params"] == v["params"] and b["adam"] == v["adam"]
    for mb, mv in zip(b["updates"], v["updates"]):
        assert {k: mb[k] for k in SHARED} == {k: mv[k] for k in SHARED}
        assert mv["intrinsic_coef"] == 0.0 and mv["intrinsic_count"] > 0
    Bk, Vk = base(), ensdis(coef=0.0)
    drive(Bk, steps=50)
    drive(Vk, steps=50)
    for cb, cv in zip(Bk.open + Bk.ready, Vk.open + Vk.ready):          # experience records equal on CAM's keys
        assert len(cb.steps) == len(cv.steps)
        for xb, xv in zip(cb.steps, cv.steps):
            assert {k: v for k, v in xv.items() if k not in ("r_int", "ens_u", "ens_d", "ens_m")}.keys() == xb.keys()
            assert all(np.array_equal(np.asarray(xb[k]), np.asarray(xv[k])) if k not in ("feat", "cands") else True
                       for k in xb)


def test_drive_on_changes_only_the_ppo_reward_and_replay_stays_exact():
    b = drive(base(), steps=96)
    v = drive(ensdis(), steps=96)
    # identical until the first update (the drive acts only through PPO's reward)
    assert b["update_steps"][0] == v["update_steps"][0]
    u0 = v["update_steps"][0]
    assert all(np.array_equal(b["actions"][t], v["actions"][t]) for t in range(u0 + 1))
    assert b["params"][0] != v["params"][0]                    # the first update already differs
    assert b["updates"][0]["pg"] != v["updates"][0]["pg"] and b["updates"][0]["mismatch"] < EXACT
    for mv in v["updates"]:
        assert mv["mismatch"] < EXACT                          # the replay reproduces collection exactly
        assert mv["intrinsic_coef"] == INTRINSIC_DEFAULTS["coef"]
        assert abs(mv["intrinsic_reward_sum"]) > 0
        assert sum(mv["intrinsic_by_action"]["count"]) == mv["rows"] * T
    L = ensdis()
    drive(L, steps=96)
    assert L._inorm["count"] == L.counters["observed_transitions"]   # normaliser: every active training decision


# ------------------------------------------------------------------------------------------------ the signal
def test_signal_is_controllable_ensemble_disagreement_as_specified():
    L = ensdis(seed=3)
    m = L.model
    shp = schema.obs_shapes(CFG)
    rng = np.random.default_rng(0)
    n = 5
    obs = {"grid": rng.random((n,) + shp["grid"], dtype=np.float32),
           "vec": rng.standard_normal((n,) + shp["vec"]).astype(np.float32)}
    L.reset_episode_state(np.ones(n, bool))
    a = L.act(obs)
    ens = L.pending["ens"]
    # brute force: SLCore.wm (unsplit) for every candidate's label embedding
    with torch.no_grad():
        emb = m.labels(L._cand_ids)
        C = emb.shape[0]
        brute = torch.stack([m.wm(L.state["h"], L.state["read"], emb[c].expand(n, -1))[0].var(0).mean(-1)
                             for c in range(C)], 1)
    d_all = L.ensemble_disagreement_all(L.state)
    np.testing.assert_allclose(d_all.numpy(), brute.numpy(), rtol=1e-4, atol=1e-9)
    phys = np.asarray(a.physical_action_id)
    assert np.array_equal(L._cand_phys[ens["chosen"].numpy()], phys)
    np.testing.assert_allclose(ens["u"].numpy(), (d_all[torch.arange(n), ens["chosen"]] - d_all.mean(1)).numpy(),
                               rtol=0, atol=0)
    active = np.array([1, 1, 0, 1, 1], bool)
    L.observe(Transition(obs, a, obs, np.zeros(n, np.float32), np.zeros(n, bool), np.zeros(n, bool), active))
    u = ens["u"].numpy().astype(np.float64)
    sig = np.sqrt(np.sum(u[active] ** 2) / active.sum())
    assert L.intrinsic_sigma() == pytest.approx(sig, rel=1e-12)
    np.testing.assert_allclose(L.last_intrinsic["r_int"], np.where(active, np.clip(u / sig, -5, 5), 0.0))
    for i in np.flatnonzero(active):
        assert L._last[i][0]["r_int"] == pytest.approx(L.last_intrinsic["r_int"][i])


def test_action_independent_uncertainty_cancels():
    """If the ensemble's predictions do not depend on the action (the action columns of every member's first layer
    are zero), every candidate has the same disagreement, so u = 0 however large the disagreement is: uncertainty
    the agent's action does not control earns nothing."""
    L = ensdis(seed=1)
    with torch.no_grad():
        for net in L.model.wm_next:
            net[0].weight[:, -L.model.c.da:] = 0.0
    shp = schema.obs_shapes(CFG)
    rng = np.random.default_rng(1)
    obs = {"grid": rng.random((6,) + shp["grid"], dtype=np.float32),
           "vec": rng.standard_normal((6,) + shp["vec"]).astype(np.float32)}
    L.reset_episode_state(np.ones(6, bool))
    L.act(obs)
    ens = L.pending["ens"]
    assert float(ens["d"].min()) > 0
    np.testing.assert_allclose(ens["u"].numpy(), 0.0, atol=1e-6 * float(ens["d"].max()))   # float32 rounding of the mean


# ------------------------------------------------------------------------------------------------ identity
def test_describe_architecture_names_the_variant_and_adds_no_parameter():
    L = CamEnsDisAdapter()
    L.initialize(WorldConfig(), 0)
    d = L.describe_architecture()
    validate_architecture_description(d)
    assert isinstance(L, Learner) and isinstance(L, CamAdapter)
    assert d["learner"] == ENSDIS and d["variant"]["name"] == ENSDIS and d["variant"]["version"] == 1
    assert d["variant"]["hypothesis"].startswith("H-ENSDIS-1") and d["variant"]["design"] == "docs/CAM_VARIANTS.md"
    assert d["parameter_count"] == BASE_PARAMS                      # no new parameter, head or loss
    assert "intrinsic_reward" not in d["absent_mechanisms"] and "planning" in d["absent_mechanisms"]
    assert d["hyperparameters"]["intrinsic"] == INTRINSIC_DEFAULTS
    assert d["adapter_version"] == "6.0" and d["intrinsic_drive"]["candidates"] == 22
    assert any(m["part"].startswith("PPO reward") for m in d["modifications"])
    b = CamAdapter("CAM-baseline")
    b.initialize(WorldConfig(), 0)
    db = b.describe_architecture()
    assert {k: v for k, v in d["hyperparameters"].items() if k != "intrinsic"} == db["hyperparameters"]
    with pytest.raises(ValueError):
        CamEnsDisAdapter(adapter_version="5.0")
    with pytest.raises(ValueError):
        CamEnsDisAdapter("CAM-baseline")
    with pytest.raises(UnsupportedLayout):
        CamEnsDisAdapter().initialize(WorldConfig(m2=M2Config()), 0)        # sequential grammar: not in version 1


def test_checkpoints_never_cross_between_baseline_and_variant():
    Lb, Lv, Lo = base(), ensdis(), ensdis(coef=0.0)
    for src, dst in ((Lv, base(1)), (Lb, ensdis(1)), (Lo, ensdis(1)), (Lv, ensdis(1, coef=0.0))):
        with pytest.raises(ValueError, match="does not match"):
            dst.load_checkpoint(src.save_checkpoint())


# ------------------------------------------------------------------------------------------------ Phase-1 acceptance
@pytest.fixture(scope="module")
def pool():
    return WorldPool.build(CFG, [11, 12, 13], workers=1)


def _rc(tmp_path, name, **kw):
    kw.setdefault("keep_checkpoints", False)
    return RunConfig(experiment_id="test/camv/acceptance", world_id="test/pool", run_id=name,
                     out_dir=tmp_path / name, **kw)


def _spied(L, log):
    layout = ObservationLayout(CFG)
    act, observe = L.act, L.observe

    def spy_act(o):
        if isinstance(o, dict):
            assert set(o) == {"grid", "vec"}
        a = act(o)
        assert isinstance(a, Action)
        log.append(("act", jax.tree_util.tree_map(np.asarray, o if isinstance(o, dict) else layout.merge(o)),
                    np.asarray(a.physical_action_id).copy()))
        return a

    def spy_observe(tr):
        assert type(tr) is Transition
        log.append(("observe", tuple(np.asarray(x) for x in (tr.declared_reward, tr.terminated, tr.truncated,
                                                              tr.active))))
        return observe(tr)
    L.act, L.observe = spy_act, spy_observe
    return L


def _same(a, b) -> bool:
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def test_phase1_acceptance_object_path(pool, tmp_path):
    L0 = ensdis()
    k_init = L0.knowledge_state()
    space = action_space(CFG)
    fe_eval = VecEnv(CFG, "jax", n_worlds=3, mode="viability", pool=pool, horizon=10, order="sequential").functional()
    logs, results, learners = {}, {}, {}
    for ev_on in (True, False):                         # isolation: the evaluator stream changes no learner input
        env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10,
                     step_observer=provenance_observer(CFG) if ev_on else None)
        log = []
        L = _spied(ensdis(), log)
        ev = FrozenEvaluator(fe_eval, lambda: ensdis(1), n_steps=10, path="object")
        stream = EvaluatorStream(tmp_path / f"stream-{ev_on}", "camed-obj", CFG, pool) if ev_on else None
        results[ev_on] = ObjectRunner(L, env, _rc(tmp_path / str(ev_on), "camed-obj", max_transitions=192,
                                                  rollout_steps=8, budgets=(96,)), evaluator=ev,
                                      evaluator_stream=stream).run()
        logs[ev_on], learners[ev_on] = log, L
    assert len(logs[True]) == len(logs[False]) > 0
    for x, y in zip(logs[True], logs[False]):
        assert x[0] == y[0] and _same(x[1:], y[1:])
    acts = np.stack([x[2] for x in logs[True] if x[0] == "act"])
    assert np.all(space.is_valid_physical(acts))                      # action validity
    res, L = results[True], learners[True]
    run = res["experience"]["run"]
    assert run["agent_environment_transitions"] >= 192 and run["evaluation_transitions"] > 0
    assert res["evaluations"] and all(e["knowledge_state_unchanged"] and e["evaluation_mode"] == "frozen_weights"
                                      for e in res["evaluations"])
    assert run["learner_updates"] >= 1 and run["gradient_updates"] > 0
    assert L.knowledge_state() != k_init                              # parameters were updated
    assert learners[False].knowledge_state() == L.knowledge_state()
    # exact accounting: every active transition observed is learned, dropped, open or waiting in a complete chunk
    c = L.counters
    open_steps = sum(len(ch.steps) for ch in L.open)
    assert c["observed_transitions"] == run["agent_environment_transitions"]
    assert L._inorm["count"] == c["observed_transitions"]
    learned = c["observed_transitions"] - open_steps - len(L.ready) * L.T - c["segment_dropped_transitions"]
    assert learned > 0 and learned % L.T == 0          # whole 32-step (here T-step) rows only
    # checkpoints: byte-identical round trip, identical acting after restore
    blob = L.save_checkpoint()
    L2, L3 = ensdis(1), ensdis(2)
    L2.load_checkpoint(blob)
    assert L2.save_checkpoint() == blob
    L3.load_checkpoint(blob)
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10)
    obs = ObservationLayout(CFG).split({k: np.asarray(v) for k, v in env.reset(jax.random.PRNGKey(5)).items()})
    np.testing.assert_array_equal(np.asarray(L2.act(obs).physical_action_id), np.asarray(L3.act(obs).physical_action_id))
    # frozen evaluation of the trained checkpoint never changes knowledge (normaliser included)
    out = FrozenEvaluator(fe_eval, lambda: ensdis(3), n_steps=10, path="object")(blob)
    assert out["knowledge_state_unchanged"] and out["frozen"] and out["evaluation_transitions"] > 0
    assert L.save_checkpoint() == blob


def test_exact_accounting_per_update():
    """observed = learned + dropped + open + complete-not-yet-learned, under deaths (adapter 6.0), with the drive on."""
    L = ensdis()
    v = drive(L, steps=96)
    learned = sum(u["transitions"] for u in v["updates"])
    dropped = L.counters["segment_dropped_transitions"]
    open_steps = sum(len(ch.steps) for ch in L.open)
    assert L.counters["observed_transitions"] == v["active"]
    assert v["active"] == learned + dropped + open_steps + len(L.ready) * T
    assert all(u["discarded_transitions"] >= 0 and u["stale_rows"] == 0 for u in v["updates"])


def test_mid_segment_checkpoint_resumes_bit_identically():
    La = ensdis()
    drive(La, steps=37)
    blob = La.save_checkpoint()
    Lb = ensdis(5)
    Lb.load_checkpoint(blob)
    assert Lb.save_checkpoint() == blob and Lb.knowledge_state() == La.knowledge_state()
    shp = schema.obs_shapes(CFG)
    rng = np.random.default_rng(9)
    for t in range(20):
        obs = {"grid": rng.random((8,) + shp["grid"], dtype=np.float32),
               "vec": rng.standard_normal((8,) + shp["vec"]).astype(np.float32)}
        r = rng.standard_normal(8).astype(np.float32)
        outs = []
        for L in (La, Lb):
            a = L.act(obs)
            L.observe(Transition(obs, a, obs, r, np.zeros(8, bool), np.zeros(8, bool), np.ones(8, bool)))
            L.update(UpdateBudget())
            outs.append(np.asarray(a.physical_action_id))
        assert np.array_equal(outs[0], outs[1])
    assert La.save_checkpoint() == Lb.save_checkpoint()


def test_frozen_control_and_evaluation_mode():
    L = ensdis(learning=False)                           # the frozen control: never learns, normaliser never moves
    p0, a0 = digest(L.model.state_dict()), adam_digest(L)
    out = drive(L, steps=24)
    assert not out["updates"] and L._inorm["count"] == 0 and not L.open[0].steps and not L.ready
    assert digest(L.model.state_dict()) == p0 and adam_digest(L) == a0
    assert L.describe_architecture()["trains"] is False
    Lw = ensdis()
    drive(Lw, steps=24)
    Lt = ensdis(7)                                       # the harness pattern: a fresh learner from the checkpoint
    Lt.load_checkpoint(Lw.save_checkpoint())
    k1, n1 = Lt.knowledge_state(), dict(Lt._inorm)
    assert n1["count"] > 0
    fv = FrozenView(Lt)
    shp = schema.obs_shapes(CFG)
    rng = np.random.default_rng(2)
    obs = {"grid": rng.random((4,) + shp["grid"], dtype=np.float32),
           "vec": rng.standard_normal((4,) + shp["vec"]).astype(np.float32)}
    fv.reset_episode_state(None)
    a = fv.act(obs)
    fv.observe(Transition(obs, a, obs, np.ones(4, np.float32), np.zeros(4, bool), np.zeros(4, bool), np.ones(4, bool)))
    assert Lt.last_intrinsic is None                     # evaluation computes nothing unless a probe asks
    Lt.diagnose = True
    a = fv.act(obs)
    fv.observe(Transition(obs, a, obs, np.ones(4, np.float32), np.zeros(4, bool), np.zeros(4, bool), np.ones(4, bool)))
    assert Lt.last_intrinsic is not None and Lt.last_intrinsic["training"] is False
    fv.close()
    assert Lt.knowledge_state() == k1 and Lt._inorm == n1


def test_extra_forward_is_counted_in_inference_flops():
    Lb, Lv = base(flops="exact"), ensdis(flops="exact")
    drive(Lb, steps=12)
    drive(Lv, steps=12)
    assert Lv.counters["inference_flops"] > Lb.counters["inference_flops"] > 0
    assert Lv.counters["training_flops"] > 0
