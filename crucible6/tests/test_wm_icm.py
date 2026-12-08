"""WS-WM PPO + ICM curiosity (learn.wm.icm) and the accounting wrapper over PPO + RND (learn.wm.curiosity): the
environment task is still learned, the curiosity bonus decays on repeated transitions, extrinsic and intrinsic signals
stay separate, phi is trained only by the inverse model, save/restore is byte-identical, the wrapper changes no
numerics, exact counters, no evaluator-side input."""
import jax
import jax.numpy as jnp
import numpy as np

from crucible6.learn import PPOHParams, PPORND, PPORNN, RandomPolicy, RNDHParams
from crucible6.learn.toy import bandit, echo_world
from crucible6.learn.train import FusedTrainer, make_rollout, rollout_metrics
from crucible6.learn.wm import icm as I
from crucible6.learn.wm.curiosity import Accounted, curiosity_icm, curiosity_rnd
from crucible6.learn.wm.icm import ICMHParams, PPOICM

SMALL = PPOHParams(lr=3e-3, n_steps=16, n_minibatches=2, update_epochs=4, hidden=32, conv_channels=4, vec_hidden=16,
                   ent_coef=0.003)
ICMS = ICMHParams(feat=16, hidden=32)
FE = bandit(n_worlds=8, n_agents=2, n_actions=4, ep_len=8)
N = 16
_ROLL = {}                     # compiled rollouts shared by the tests (one compile per learner architecture)


def _batch(L, ls, key):
    env_state, obs = FE.reset(key)
    carry = (env_state, obs, jnp.ones((N,), bool), L.initial_hidden(N), jax.random.fold_in(key, 1))
    ck = (L.name, repr(L.hparams()))
    if ck not in _ROLL:
        _ROLL[ck] = jax.jit(make_rollout(FE, L, 16))
    (env_state, obs, first, hidden, _), tr = _ROLL[ck](ls["params"], carry)
    fo = {k: v.reshape((N,) + v.shape[2:]) for k, v in obs.items()}
    b = {k: tr[k] for k in ("grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid")}
    b.update(init_hidden=L.initial_hidden(N), last_value=L.policy_value(ls["params"], hidden, fo, first),
             last_grid=fo["grid"], last_vec=fo["vec"])
    return b


def test_icm_learns_env_task_and_keeps_signals_separate():
    L = curiosity_icm(FE, 0, hp=SMALL, icm=ICMS)
    ls, _, curve = FusedTrainer(FE, L, chunk=40).run(L.init(), 80, jax.random.PRNGKey(1), jax.random.PRNGKey(2))
    R = RandomPolicy(FE, 0)
    rnd = np.mean([r["reward_mean"] for r in rollout_metrics(FE, R, R.init(), 10, 16, jax.random.PRNGKey(1),
                                                             jax.random.PRNGKey(3))])
    last = np.mean([c["reward_mean"] for c in curve[-5:]])
    assert last > 0.6 and last > rnd + 0.3, (last, rnd)
    for row in curve:
        assert {"reward_int", "reward_int_raw", "icm_inv_loss", "icm_fwd_loss", "reward_ext_mean"} <= set(row)
        assert 0.0 <= row["reward_ext_mean"] <= 1.0                       # the environment signal only
        assert abs(row["reward_ext_mean"] - row["reward_mean"]) < 1e-6    # = the trainer's environment-signal mean
    d = L.declared_priors()
    assert "intrinsic" in d["rewards"] and d["track"] == "A" and d["wrapped_learner"] == "ppo_icm"
    assert all(v["status"] == "unavailable" for v in L.capabilities().values())


def _echo():
    fe = echo_world(n_worlds=8, n_agents=2, n_actions=4, ep_len=8)
    zeros = jnp.zeros((8, 2, 1), jnp.int32)
    return fe._replace(step=lambda st, a: fe.step(st, a, zeros), utter_bandwidth=0, n_symbols=0)


def test_curiosity_bonus_decays_on_repeated_controllable_transitions():
    # echo world: the next observation shows the agent's own last action, so the transitions are learnable (on the
    # bandit the next cue is random: ICM's bonus would stay at the noise level there, the "noisy TV" case)
    fe = _echo()
    L = PPOICM(fe, 0, hp=SMALL, icm=ICMS)
    ls = L.init()
    env_state, obs = fe.reset(jax.random.PRNGKey(0))
    carry = (env_state, obs, jnp.ones((N,), bool), L.initial_hidden(N), jax.random.PRNGKey(1))
    (env_state, obs, first, hidden, _), tr = jax.jit(make_rollout(fe, L, 16))(ls["params"], carry)
    fo = {k: v.reshape((N,) + v.shape[2:]) for k, v in obs.items()}
    b = {k: tr[k] for k in ("grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid")}
    b.update(init_hidden=L.initial_hidden(N), last_value=L.policy_value(ls["params"], hidden, fo, first),
             last_grid=fo["grid"], last_vec=fo["vec"])
    raw0, _, _, _, mask, _ = L.intrinsic_jit(ls["params"], ls["extra"], b)
    m0 = float(raw0.sum() / jnp.maximum(mask.sum(), 1))
    for _ in range(15):
        ls, met = L.update(ls, b)
    raw1, _, _, _, mask, _ = L.intrinsic_jit(ls["params"], ls["extra"], b)
    m1 = float(raw1.sum() / jnp.maximum(mask.sum(), 1))
    assert m1 < 0.5 * m0, (m0, m1)
    assert met["icm_inv_acc"] > 0.6, met["icm_inv_acc"]        # actions 0 and 3 look alike: chance is 0.25
    # the bonus is 0 where o_{t+1} belongs to another episode (done) or the agent was dead
    assert float(jnp.max(jnp.where(b["done"], raw1, 0.0))) == 0.0


def test_phi_is_trained_only_by_the_inverse_model():
    L = PPOICM(FE, 1, hp=SMALL, icm=ICMS)
    p = L.init_params()["icm"]
    x = jax.random.normal(jax.random.PRNGKey(0), (32, L.d_in))
    a = jax.random.randint(jax.random.PRNGKey(1), (32,), 0, 4)

    def fwd_loss(p):
        return jnp.mean(I._icm_terms(L.core, p, x, x[::-1], a)[1])

    g = jax.grad(fwd_loss)(p)["params"]
    for name in ("enc1", "enc2"):
        assert all(float(jnp.max(jnp.abs(v))) == 0.0 for v in jax.tree_util.tree_leaves(g[name])), name
    assert any(float(jnp.max(jnp.abs(v))) > 0 for v in jax.tree_util.tree_leaves(g["fwd1"]))


def test_icm_parameters_change_and_save_restore_byte_identical():
    L = curiosity_icm(FE, 2, hp=SMALL, icm=ICMS)
    ls = L.init()
    ls2, _ = L.update(ls, _batch(L, ls, jax.random.PRNGKey(0)))
    for comp in ("ac", "icm"):
        a, b = jax.tree_util.tree_leaves(ls["params"][comp]), jax.tree_util.tree_leaves(ls2["params"][comp])
        assert sum(not np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b)) >= len(a) // 2, comp
    obs = FE.reset(jax.random.PRNGKey(4))[1]
    _, ls2 = L.act(ls2, obs, jax.random.PRNGKey(2))
    blob = L.save(ls2)
    ls3 = L.load(blob)
    assert L.save(ls3) == blob
    acc = L.accounting(ls3)
    assert acc["agent_environment_transitions"] == 16 * N and acc["consumed_transitions"] == 16 * N * 4
    assert acc["replayed_transitions"] == 16 * N * 3                     # epochs beyond the first use
    assert acc["imagined_model_transitions"] == 0 and acc["training_flops"] > 0


def test_accounted_wrapper_preserves_rnd_numerics_exactly():
    rnd = RNDHParams(feat=32, hidden=64)
    P = PPORND(FE, 3, hp=SMALL, rnd=rnd)
    W = curiosity_rnd(FE, 3, hp=SMALL, rnd=rnd)
    lp, _, cp = FusedTrainer(FE, P, chunk=4).run(P.init(), 4, jax.random.PRNGKey(1), jax.random.PRNGKey(2))
    lw, _, cw = FusedTrainer(FE, W, chunk=4).run(W.init(), 4, jax.random.PRNGKey(1), jax.random.PRNGKey(2))
    for x, y in zip(jax.tree_util.tree_leaves(lp["params"]), jax.tree_util.tree_leaves(lw["params"])):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    for x, y in zip(jax.tree_util.tree_leaves(lp["extra"]), jax.tree_util.tree_leaves(lw["extra"])):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    assert [r["reward_int_raw"] for r in cp] == [r["reward_int_raw"] for r in cw]
    acc = W.accounting(lw)
    assert acc["agent_environment_transitions"] == 4 * 16 * N
    assert acc["consumed_transitions"] == 4 * 16 * N * SMALL.update_epochs
    assert acc["replayed_transitions"] == 4 * 16 * N * (SMALL.update_epochs - 1)
    assert acc["gradient_updates"] == 4 * SMALL.update_epochs * SMALL.n_minibatches
    u = W.flop_units()
    assert u["intrinsic_row"] > 0 and u["aux_train_row"] > u["intrinsic_row"]
    # plain PPO through the wrapper: no intrinsic compute
    assert Accounted(PPORNN(FE, 0, hp=SMALL)).flop_units()["intrinsic_row"] == 0
    blob = W.save(lw)
    assert W.save(W.load(blob)) == blob


class _Recorder(dict):
    seen: set

    def __getitem__(self, k):
        self.seen.add(k)
        return dict.__getitem__(self, k)


def test_icm_update_reads_only_learner_side_batch_fields():
    L = PPOICM(FE, 5, hp=SMALL, icm=ICMS)
    ls = L.init()
    b = _batch(L, ls, jax.random.PRNGKey(0))
    seen = set()

    def f(params, opt_state, extra, batch, rng):
        rec = _Recorder(batch)
        rec.seen = seen
        return I._update_ex(L.core, params, opt_state, extra, rec, rng)

    jax.eval_shape(f, ls["params"], ls["opt_state"], L.init_extra(ls, N), b, ls["rng"])
    assert seen <= {"grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid", "init_hidden",
                    "last_value", "last_grid", "last_vec"}, seen
