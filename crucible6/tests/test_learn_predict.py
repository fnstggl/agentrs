"""PL.predict (contract v4 7.2): a declared prediction head over the learner's own coarse observation bins, queried by
the evaluator with an observation history, a recurrent state and a planned action sequence; pure (nothing stored or
updated), normalised, refused for learners without the head, and trained by the auxiliary loss on the agent's own
experience (toy: the next observation is a known function of the planned action)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucible6.learn import PPOHParams, PopLearner, PopulationSpec, make_pop_train
from crucible6.learn import nets
from crucible6.learn.toy import echo_world

HP = PPOHParams(lr=3e-3, n_steps=8, n_minibatches=2, update_epochs=4, hidden=32, conv_channels=4, vec_hidden=16,
                ent_coef=0.01)


def _leaves(x):
    return [np.asarray(v) for v in jax.tree_util.tree_leaves(x)]


def test_obs_bins():
    g = jnp.asarray([0.0, 1e-6, 0.3, 0.34, 0.5, 0.67, 1.0, 1.7, -1.0])
    assert np.asarray(nets.obs_bins(g, 4)).tolist() == [0, 1, 1, 2, 2, 3, 3, 3, 0]


def test_predict_shape_purity_refusal_and_learning():
    fe = echo_world()
    PL = PopLearner(fe, PopulationSpec("independent"), 0, hp=HP, predictive=True, pred_horizons=(1, 2))
    ls0 = PL.init(n_worlds=4)
    hist = {"grid": np.zeros((3, 4, 2, 3, 3, 1), np.float32), "vec": np.ones((3, 4, 2, 2), np.float32)}
    plan1 = np.tile(np.array([[1], [2]])[None], (4, 1, 1))                   # slot 0 plans action 1, slot 1 action 2
    snap = [x.copy() for x in _leaves(ls0)]
    out = PL.predict(ls0, hist, None, plan1, 1)
    assert out["probs"].shape == (4, 2, 3, 3, 1, 4)
    np.testing.assert_allclose(out["probs"].sum(-1), 1.0, rtol=1e-5)
    assert all(np.array_equal(a, b) for a, b in zip(snap, _leaves(ls0)))     # pure
    with pytest.raises(ValueError):
        PL.predict(ls0, hist, None, np.zeros((4, 2, 2), np.int32), 1)         # plan shape != h
    with pytest.raises(ValueError):
        PopLearner(fe, PopulationSpec("independent"), 0, hp=HP).predict(ls0, hist, None, plan1, 1)
    init, train = make_pop_train(fe, PL, n_steps=8)
    carry, m = train(init(ls0, jax.random.PRNGKey(0)), 150)
    assert np.isfinite(np.asarray(m["g0/pred_loss"])).all()
    assert float(np.mean(np.asarray(m["g0/pred_loss"])[-10:])) < 0.5 * float(np.asarray(m["g0/pred_loss"])[0])
    ls = carry["ls"]
    for h, plan in ((1, plan1), (2, np.concatenate([np.zeros_like(plan1), plan1], -1))):
        p = PL.predict(ls, hist, None, plan, h)["probs"]
        # slot 0 planned action 1 last: cell (1, 1) is 1.0 -> bin 3, cell (0, 0) is 0 -> bin 0;
        # slot 1 planned action 2 last: cell (0, 0) is 0.5 -> bin 2, cell (1, 1) is 0 -> bin 0
        assert p[:, 0, 1, 1, 0, 3].mean() > 0.8 and p[:, 0, 0, 0, 0, 0].mean() > 0.8, h
        assert p[:, 1, 0, 0, 0, 2].mean() > 0.8 and p[:, 1, 1, 1, 0, 0].mean() > 0.8, h
    assert PL.declared_priors()["architecture"]["prediction_head"]["declared"] is True
    PL2 = PopLearner(fe, PopulationSpec("independent"), 0, hp=HP, predictive=True)
    assert PL2.load(PL.save(ls)) is not None
