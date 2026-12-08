"""WS-WM Dreamer-style learner (learn.wm.dreamer): learns a toy task better than random, parameters change under
update, byte-identical save/restore, separate exact real / replayed / imagined counters, no evaluator-side input."""
import ast
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucible6.env.functional import FunctionalEnv, ObjectEnv
from crucible6.learn import RandomPolicy
from crucible6.learn.toy import bandit
from crucible6.learn.train import FusedTrainer, make_rollout, rollout_metrics, train_python
from crucible6.learn.wm import DreamerHParams, DreamerLite
from crucible6.learn.wm import common as C
from crucible6.learn.wm import dreamer as D

SMALL = DreamerHParams(n_steps=16, deter=64, groups=4, classes=4, hidden=64, embed=64, conv_channels=4, vec_hidden=16,
                       dec_hidden=32, replay_rollouts=4, seq_batch=8, train_steps=4, imag_starts=64, horizon=5,
                       wm_lr=3e-3, actor_lr=3e-4, critic_lr=1e-3, ent_coef=1e-3)
FE = bandit(n_worlds=8, n_agents=2, n_actions=4, ep_len=8)
N = 16
_ROLL = {}                     # compiled rollouts shared by the tests (one compile per learner architecture)
BATCH_KEYS = {"grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid", "init_hidden",
              "last_value", "last_grid", "last_vec"}


def _batch(L, ls, key, fe=FE, n_steps=16):
    n = fe.n_worlds * fe.n_agents
    env_state, obs = fe.reset(key)
    carry = (env_state, obs, jnp.ones((n,), bool), L.initial_hidden(n), jax.random.fold_in(key, 1))
    ck = (id(fe), L.core, n_steps)
    if ck not in _ROLL:
        _ROLL[ck] = jax.jit(make_rollout(fe, L, n_steps))
    (env_state, obs, first, hidden, _), tr = _ROLL[ck](ls["params"], carry)
    fo = {k: v.reshape((n,) + v.shape[2:]) for k, v in obs.items()}
    b = {k: tr[k] for k in ("grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid")}
    b.update(init_hidden=L.initial_hidden(n), last_value=L.policy_value(ls["params"], hidden, fo, first),
             last_grid=fo["grid"], last_vec=fo["vec"])
    return b


def test_learns_contextual_bandit_better_than_random():
    L = DreamerLite(FE, 0, hp=SMALL)
    ls, _, curve = FusedTrainer(FE, L, chunk=35).run(L.init(), 140, jax.random.PRNGKey(1), jax.random.PRNGKey(2))
    R = RandomPolicy(FE, 0)
    rnd = np.mean([r["reward_mean"] for r in rollout_metrics(FE, R, R.init(), 20, 16, jax.random.PRNGKey(1),
                                                             jax.random.PRNGKey(3))])
    first = np.mean([c["reward_mean"] for c in curve[:5]])
    last = np.mean([c["reward_mean"] for c in curve[-10:]])
    assert abs(rnd - 0.25) < 0.05 and first < 0.4, (rnd, first)
    assert last > 0.5 and last > rnd + 0.2, (first, last, rnd)
    # the world model learned the action-conditioned reward of the agent's own observation
    assert curve[-1]["rew_loss"] < 0.7 * curve[0]["rew_loss"] and curve[-1]["wm_loss"] < curve[0]["wm_loss"]


def test_parameters_change_under_update_and_replay_fills():
    L = DreamerLite(FE, 1, hp=SMALL)
    ls = L.init()
    b = _batch(L, ls, jax.random.PRNGKey(0))
    ls2, m = L.update(ls, b)
    for comp in ("wm", "actor", "critic"):
        before, after = jax.tree_util.tree_leaves(ls["params"][comp]), jax.tree_util.tree_leaves(ls2["params"][comp])
        changed = sum(not np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(before, after))
        assert changed >= len(before) // 2, (comp, changed, len(before))
    assert any(not np.array_equal(np.asarray(x), np.asarray(y)) for x, y in
               zip(jax.tree_util.tree_leaves(ls["extra"]["slow_critic"]),
                   jax.tree_util.tree_leaves(ls2["extra"]["slow_critic"])))
    assert int(ls2["extra"]["rb"]["size"]) == 1 and int(ls2["extra"]["rb"]["ptr"]) == 1
    np.testing.assert_array_equal(np.asarray(ls2["extra"]["rb"]["action"][0]), np.asarray(b["action"]))
    np.testing.assert_allclose(np.asarray(ls2["extra"]["rb"]["vec"][0], np.float32), np.asarray(b["vec"]), atol=1e-3)
    assert int(ls2["n_updates"]) == 1 and np.isfinite(m["wm_loss"]) and np.isfinite(m["actor_loss"])
    # the update is pure: the batch (environment signal included) is not modified
    r = np.asarray(b["reward"]).copy()
    L.update(ls, b)
    np.testing.assert_array_equal(np.asarray(b["reward"]), r)


def test_save_restore_byte_identical():
    L = DreamerLite(FE, 2, hp=SMALL)
    ls = L.init()
    for i in range(2):
        ls, _ = L.update(ls, _batch(L, ls, jax.random.PRNGKey(10 + i)))
    obs = FE.reset(jax.random.PRNGKey(4))[1]
    _, ls = L.act(ls, obs, jax.random.PRNGKey(5))                  # non-zero recurrent carry
    for include in (True, False):
        blob = L.save(ls, include_replay=include)
        ls2 = L.load(blob)
        assert L.save(ls2, include_replay=include) == blob
        for k in ("params", "opt_state", "hidden", "rng", "n_updates"):
            for x, y in zip(jax.tree_util.tree_leaves(ls[k]), jax.tree_util.tree_leaves(ls2[k])):
                assert np.asarray(x).dtype == np.asarray(y).dtype
                np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        np.testing.assert_array_equal(np.asarray(ls["extra"]["counters"]), np.asarray(ls2["extra"]["counters"]))
        a1, _ = L.act(ls, obs, jax.random.PRNGKey(6))
        a2, _ = L.act(ls2, obs, jax.random.PRNGKey(6))
        np.testing.assert_array_equal(np.asarray(a1), np.asarray(a2))
        if not include:                                        # replay not stored: restored empty, lifetime kept
            assert int(ls2["extra"]["rb"]["size"]) == 0
    big = L.save(ls)
    assert len(big) > len(L.save(ls, include_replay=False))
    # continuing from the restored state reproduces the uninterrupted computation bit for bit
    b = _batch(L, ls, jax.random.PRNGKey(20))
    l1, _ = L.update(ls, b)
    l2, _ = L.update(L.load(big), b)
    assert L.save(l1) == L.save(l2)
    other = DreamerLite(FE, 2, hp=DreamerHParams(**dict(SMALL.to_dict(), horizon=6)))
    with pytest.raises(ValueError):
        other.load(big)


def test_real_replayed_imagined_counters_are_exact_and_separate():
    k_up = 3
    out = {}
    for name, hp in (("base", SMALL), ("more_replay", DreamerHParams(**dict(SMALL.to_dict(), train_steps=8)))):
        L = DreamerLite(FE, 3, hp=hp)
        if name == "base":                                # the fused (jitted) training path
            ls, _, curve = FusedTrainer(FE, L, chunk=k_up).run(L.init(), k_up, jax.random.PRNGKey(1),
                                                               jax.random.PRNGKey(2))
            assert sum(r["n_agent_environment_transitions"] for r in curve) == L.accounting(ls)[
                "agent_environment_transitions"]
            assert sum(r["n_imagined_model_transitions"] for r in curve) == L.accounting(ls)[
                "imagined_model_transitions"]
        else:                                             # the contract-level path (E.reset / E.step, act / update)
            ls, curve = train_python(ObjectEnv(FE), L, L.init(), k_up, jax.random.PRNGKey(1))
        acc = L.accounting(ls)
        T = hp.n_steps
        assert acc["agent_environment_transitions"] == k_up * T * N              # every bandit slot is alive
        assert acc["policy_steps"] == k_up * T * N
        assert acc["consumed_transitions"] == k_up * hp.train_steps * hp.seq_batch * T
        # replayed = re-presentations beyond the first use: at most N stored sequences per rollout can be first uses
        assert acc["consumed_transitions"] - k_up * N * T <= acc["replayed_transitions"] < acc["consumed_transitions"]
        assert acc["imagined_model_transitions"] == k_up * hp.train_steps * hp.imag_starts * hp.horizon
        assert acc["gradient_updates"] == k_up * 3 * hp.train_steps
        assert acc["planning_model_steps"] == 0 and acc["planning_flops"] == 0
        assert acc["training_flops"] > 0 and acc["inference_flops"] > 0
        out[name] = acc
    a, b = out["base"], out["more_replay"]
    # doubling replay and imagination doubles those counters and the training compute, never the real experience
    assert a["agent_environment_transitions"] == b["agent_environment_transitions"]
    assert b["consumed_transitions"] == 2 * a["consumed_transitions"]
    assert b["replayed_transitions"] > a["replayed_transitions"]
    assert b["imagined_model_transitions"] == 2 * a["imagined_model_transitions"]
    assert b["training_flops"] > 1.9 * a["training_flops"] and a["inference_flops"] == b["inference_flops"]
    # dead / padded slots are not experience
    L = DreamerLite(FE, 4, hp=SMALL)
    ls = L.init()
    bt = _batch(L, ls, jax.random.PRNGKey(0))
    valid = np.ones((16, N), bool)
    valid[5:, :3] = False
    ls, _ = L.update(ls, dict(bt, valid=jnp.asarray(valid)))
    acc = L.accounting(ls)
    assert acc["agent_environment_transitions"] == int(valid.sum()) and acc["policy_steps"] == 16 * N
    assert acc["consumed_transitions"] <= SMALL.train_steps * SMALL.seq_batch * 16


def test_replay_counts_first_use_exactly():
    L = DreamerLite(FE, 7, hp=SMALL)
    ls = L.init()
    rb = D._rb_insert(L.core, D._rb_init(L.core, N), _batch(L, ls, jax.random.PRNGKey(0)))
    uses = rb["uses"]
    total_rep = total_con = 0
    for i in range(6):                              # 6 x 8 draws over the 16 stored sequences: repeats certain
        seq, _, uses2, cnt = D._rb_sample(L.core, rb, uses, jax.random.PRNGKey(100 + i), SMALL.seq_batch)
        new_first = int(jnp.sum((uses == 0) & (uses2 > 0)))
        assert int(cnt["consumed"]) == SMALL.seq_batch * 16                       # every bandit step is valid
        assert int(cnt["replayed"]) == int(cnt["consumed"]) - new_first * 16      # first uses are not replays
        assert int(jnp.sum(uses2)) == int(jnp.sum(uses)) + SMALL.seq_batch
        uses = uses2
        total_rep += int(cnt["replayed"])
        total_con += int(cnt["consumed"])
    assert total_con - total_rep == int(jnp.sum(uses > 0)) * 16 and total_rep > 0
    # a new rollout written into a slot resets that slot's use counts (its transitions are new)
    rb2 = D._rb_insert(L.core, dict(rb, uses=uses, ptr=jnp.zeros((), jnp.int32)), _batch(L, ls, jax.random.PRNGKey(1)))
    assert int(jnp.sum(rb2["uses"][0])) == 0


def test_counters_do_not_overflow():
    c = C.zero_counters()
    big = (1 << 30) - 1
    for _ in range(5):
        c = C.add_counters(c, {"imagined_model_transitions": jnp.asarray(big, jnp.int32)})
    assert C.read_counters(c)["imagined_model_transitions"] == 5 * big


class _Recorder(dict):
    seen: set

    def __getitem__(self, k):
        self.seen.add(k)
        return dict.__getitem__(self, k)


def test_update_reads_only_learner_side_batch_fields():
    L = DreamerLite(FE, 5, hp=SMALL)
    ls = L.init()
    b = _batch(L, ls, jax.random.PRNGKey(0))
    seen = set()

    def f(params, opt_state, extra, batch, rng):
        rec = _Recorder(batch)
        rec.seen = seen
        return D._update_ex(L.core, params, opt_state, extra, rec, rng)

    jax.eval_shape(f, ls["params"], ls["opt_state"], L.init_extra(ls, N), b, ls["rng"])
    assert seen and seen <= BATCH_KEYS, seen
    assert seen <= {"grid", "vec", "first", "action", "reward", "done", "valid", "init_hidden"}


def _with_hidden_noise(fe: FunctionalEnv, salt: int) -> FunctionalEnv:
    """The same task with evaluator-side extras that differ by `salt`: a hidden state field and extra info fields
    (never observations)."""
    def reset(key):
        st, obs = fe.reset(key)
        return {"inner": st, "hidden_param": jnp.full((7,), float(salt))}, obs

    def step(st, actions):
        inner, obs, r, done, info = fe.step(st["inner"], actions)
        info = dict(info, ep_return=info["ep_return"] + salt, ep_secret=jnp.full(r.shape, float(salt)))
        return {"inner": inner, "hidden_param": st["hidden_param"] * 1.5}, obs, r, done, info

    return fe._replace(reset=reset, step=step)


def test_no_evaluator_side_input_reaches_the_learner():
    res = []
    for salt in (0, 12345):
        fe = _with_hidden_noise(FE, salt)
        L = DreamerLite(fe, 6, hp=SMALL)
        ls, curve = train_python(ObjectEnv(fe), L, L.init(), 3, jax.random.PRNGKey(1))
        res.append((L.save(ls, include_replay=True), curve))
    assert res[0][0] == res[1][0]                     # learner state bit-identical whatever the evaluator side holds
    assert res[0][1][-1]["ep_return"] != res[1][1][-1]["ep_return"]   # (the evaluator side did differ)


FORBIDDEN_IMPORTS = ("crucible6.evalx", "crucible6.gen", "crucible6.env.intervention", "crucible6.env.pool",
                     "crucible6.env.ladder", "crucible6.ref", "crucible6.kernel", "crucible6.law", "crucible6.formal")


def test_learner_modules_import_nothing_evaluator_side():
    root = Path(D.__file__).parent
    for f in sorted(root.glob("*.py")):
        if f.name == "sanity.py":          # the development run driver builds worlds (env.ladder, pools) but never
            src = f.read_text()            # imports the evaluator side, and no learner module imports it
            assert "evalx" not in src
            assert all("sanity" not in g.read_text() for g in root.glob("*.py") if g.name not in ("sanity.py",))
            continue
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = node.module if isinstance(node, ast.ImportFrom) else None
                names = [mod] if mod else [a.name for a in node.names]
                for n in names:
                    full = n
                    if isinstance(node, ast.ImportFrom) and node.level:
                        full = "crucible6.learn." + ("wm." if node.level == 1 else "") + (n or "")
                        if node.level >= 3:
                            full = "crucible6." + (n or "")
                    assert not any(full.startswith(p) for p in FORBIDDEN_IMPORTS), (f.name, full)
        src = f.read_text()
        assert '["info"]' not in src and "env_state" not in src, f.name
