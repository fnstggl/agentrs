"""WS-WM optional capabilities: predict_future (observations, effects, uncertainty) and predict_action_effect on a toy
whose next observation is a known function of the action; CEM planning (wm_mpc) acts, plans and counts its planning
compute; unavailable capabilities are declared as such (distinct from failure)."""
import jax
import jax.numpy as jnp
import numpy as np

from crucible6.learn import RandomPolicy
from crucible6.learn.toy import bandit, echo_world
from crucible6.learn.train import FusedTrainer, rollout_metrics
from crucible6.learn.wm import DreamerHParams, DreamerLite, DreamerMPC

SMALL = DreamerHParams(n_steps=16, deter=64, groups=4, classes=4, hidden=64, embed=64, conv_channels=4, vec_hidden=16,
                       dec_hidden=32, replay_rollouts=4, seq_batch=8, train_steps=4, imag_starts=64, horizon=5,
                       wm_lr=3e-3, actor_lr=3e-4, critic_lr=1e-3, ent_coef=1e-3, plan_horizon=3, plan_candidates=8,
                       plan_iters=2, plan_elites=2)


def _echo():
    fe = echo_world(n_worlds=8, n_agents=2, n_actions=4, ep_len=8)
    zeros = jnp.zeros((8, 2, 1), jnp.int32)
    return fe._replace(step=lambda st, a: fe.step(st, a, zeros), utter_bandwidth=0, n_symbols=0)


def test_predict_future_learns_action_consequences_with_uncertainty():
    fe = _echo()
    L = DreamerLite(fe, 0, hp=SMALL)
    ls0 = L.init()
    ls, _, curve = FusedTrainer(fe, L, chunk=30).run(ls0, 60, jax.random.PRNGKey(1), jax.random.PRNGKey(2))
    assert curve[-1]["recon_grid"] < 0.2 * curve[0]["recon_grid"]
    # history: reset observation, then actions 3, 0 (observations show the last action)
    g0 = np.zeros((3, 3, 1), np.float32)
    hist = {"grid": jnp.asarray(np.stack([g0, g0, g0])), "vec": jnp.ones((3, 2), jnp.float32)}
    acts = jnp.asarray([3, 0])
    out = L.predict_future(ls, hist, acts, jnp.asarray([1, 2, 0]), key=jax.random.PRNGKey(3), n_samples=8)
    assert out["obs_mean"]["grid"].shape == (3, 1, 3, 3, 1) and out["obs_mean"]["vec"].shape == (3, 1, 2)
    assert out["obs_std"]["grid"].shape == (3, 1, 3, 3, 1) and out["uncertainty"].shape == (3, 1)
    for k in ("reward_mean", "reward_std", "continue_prob", "latent_entropy"):
        assert out[k].shape == (3, 1)
    gm = np.asarray(out["obs_mean"]["grid"])[:, 0, :, :, 0]
    assert abs(gm[0, 1, 1] - 1.0) < 0.25 and abs(gm[0, 0, 0]) < 0.2          # after action 1: centre cell lit
    assert abs(gm[1, 0, 0] - 0.5) < 0.2 and abs(gm[1, 1, 1]) < 0.25          # after action 2: corner cell at 0.5
    assert abs(gm[2, 1, 1]) < 0.25 and abs(gm[2, 0, 0]) < 0.2                # after action 0: nothing lit
    eff = np.asarray(out["effect"]["grid"])[:, 0, :, :, 0]
    assert eff[0, 1, 1] > 0.75                                                # effect = change against the history
    assert np.all(np.asarray(out["obs_std"]["grid"]) >= 0) and np.all(np.isfinite(np.asarray(out["uncertainty"])))
    # the untrained model's predictions are worse on the same query
    o0 = L.predict_future(ls0, hist, acts, jnp.asarray([1, 2, 0]), key=jax.random.PRNGKey(3), n_samples=8)
    err = lambda o: abs(float(o["obs_mean"]["grid"][0, 0, 1, 1, 0]) - 1.0)  # noqa: E731
    assert err(out) < err(o0)
    # several histories at once and the per-action form
    hist2 = {"grid": jnp.stack([hist["grid"]] * 2, 1), "vec": jnp.stack([hist["vec"]] * 2, 1)}
    o2 = L.predict_future(ls, hist2, jnp.stack([acts] * 2, 1), jnp.asarray([[1, 2], [0, 0]]),
                          key=jax.random.PRNGKey(3))
    assert o2["obs_mean"]["grid"].shape == (2, 2, 3, 3, 1)
    pa = L.predict_action_effect(ls, hist, acts, key=jax.random.PRNGKey(4))
    assert pa["obs_mean"]["grid"].shape == (4, 1, 3, 3, 1)
    assert float(pa["obs_mean"]["grid"][1, 0, 1, 1, 0]) > float(pa["obs_mean"]["grid"][3, 0, 1, 1, 0]) + 0.5


def test_capability_declarations_distinguish_unavailable():
    L = DreamerLite(bandit(n_worlds=2, n_agents=1), 0, hp=SMALL)
    caps = L.capabilities()
    assert set(caps) == {"predict_future", "predict_action_effect", "plan", "propose_goal", "discover_skill",
                         "consolidate"}
    assert caps["predict_future"]["status"] == "available" and caps["plan"]["status"] == "available"
    for c in ("propose_goal", "discover_skill", "consolidate"):
        assert caps[c]["status"] == "unavailable"
    d = L.declared_priors()
    assert d["track"] == "A" and d["pretrained_weights"] is None and d["demonstrations"] is None
    assert "no intrinsic reward" in d["rewards"] and d["architecture"]["param_count"] == L.param_count()
    assert d["architecture"]["param_counts"]["wm"] > d["architecture"]["param_counts"]["actor"] > 0


def test_mpc_plans_acts_and_counts_planning_compute():
    fe = bandit(n_worlds=8, n_agents=2, n_actions=4, ep_len=8)
    M = DreamerMPC(fe, 0, hp=SMALL)
    ls, _, curve = FusedTrainer(fe, M, chunk=40).run(M.init(), 80, jax.random.PRNGKey(1), jax.random.PRNGKey(2))
    acc = M.accounting(ls)
    hp = SMALL
    per_step = 16 * 16 * hp.plan_iters * hp.plan_candidates
    assert acc["planning_model_steps"] == 80 * per_step * hp.plan_horizon
    assert acc["planning_value_evals"] == 80 * per_step
    assert acc["planning_flops"] > 0 and acc["agent_environment_transitions"] == 80 * 16 * 16
    R = RandomPolicy(fe, 0)
    rnd = np.mean([r["reward_mean"] for r in rollout_metrics(fe, R, R.init(), 10, 16, jax.random.PRNGKey(1),
                                                             jax.random.PRNGKey(3))])
    last = np.mean([c["reward_mean"] for c in curve[-10:]])
    assert last > rnd + 0.15, (last, rnd)                   # planning over the learned reward model beats random
    obs = fe.reset(jax.random.PRNGKey(5))[1]
    a, _ = M.act(ls, obs, jax.random.PRNGKey(6))
    assert a.shape == (8, 2) and int(a.min()) >= 0 and int(a.max()) < 4
    hist = {"grid": obs["grid"][:, 0][:1], "vec": obs["vec"][:, 0][:1]}
    plan = M.plan(ls, hist, jnp.zeros((0,), jnp.int32), key=jax.random.PRNGKey(7))
    assert plan["actions"].shape == (hp.plan_horizon,) and np.isfinite(float(plan["score"]))
    assert abs(float(plan["first_step_probs"].sum()) - 1.0) < 1e-4
    assert "CEM" in M.declared_priors()["algorithm"]
