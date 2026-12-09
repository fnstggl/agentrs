"""Phase-boundary operators on learners with replay and weight-like statistics (WS-WM Dreamer core; the toy bandit
of learn.toy, no world generation): weight_only carries params and every `extra` entry but the replay buffer, with a
fresh optimiser and update count; replay_flush empties only the replay buffer; permuted keeps each leaf's values;
prior experience is inherited (meta attached for adapters that keep none). Docs/CONTINUAL_PROTOCOL.md section 7."""
import jax
import numpy as np
import pytest

from crucible6.continual import transfer as TR
from crucible6.learn.toy import bandit
from crucible6.learn.wm import DreamerHParams
from crucible6.learners.world_model_adapter import WorldModelLearner

WM = DreamerHParams(n_steps=8, deter=32, groups=4, classes=4, hidden=32, embed=32, conv_channels=4, vec_hidden=16,
                    dec_hidden=32, replay_rollouts=2, seq_batch=4, train_steps=2, imag_starts=16, horizon=3,
                    plan_horizon=2, plan_candidates=4, plan_iters=1, plan_elites=2)
FE = bandit(n_worlds=4, n_agents=2, n_actions=4, ep_len=8)


def make(seed):
    L = WorldModelLearner(WM)
    L.initialize(FE, int(seed))
    return L


def _leaves(t):
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(t)]


def _eq(a, b):
    la, lb = _leaves(a), _leaves(b)
    return len(la) == len(lb) and all(np.array_equal(x, y) for x, y in zip(la, lb))


def _trained(seed=0):
    """A learner whose params, optimiser, extra statistics and replay differ from its initial state."""
    L = make(seed)
    L.state = dict(L.state, params=jax.tree_util.tree_map(lambda x: x + 0.5, L.state["params"]),
                   opt_state=jax.tree_util.tree_map(lambda x: x + 1, L.state["opt_state"]),
                   n_updates=L.state["n_updates"] + 7,
                   extra=dict(L.state["extra"], rb=jax.tree_util.tree_map(lambda x: x + 1, L.state["extra"]["rb"]),
                              retnorm=L.state["extra"]["retnorm"] + 3.0))
    L.meta = {"experience": {"lifetime": {"agent_environment_transitions": 1234}, "worlds": ["cl-pool-x"],
                             "pretraining": None}}
    return L


@pytest.fixture(scope="module")
def initial():
    return make(0).save_checkpoint()


def test_weight_only_carries_weights_and_statistics_not_replay_or_optimiser(initial):
    prev, fresh = _trained(), make(0)
    L, info = TR.apply("weight_only", prev, make, 0, initial, 2)
    assert L is not prev and info["prior_inherited"]
    assert _eq(L.state["params"], prev.state["params"])
    assert _eq(L.state["opt_state"], fresh.state["opt_state"]) and int(L.state["n_updates"]) == 0
    assert _eq(L.state["extra"]["rb"], fresh.state["extra"]["rb"])               # replay: fresh
    assert float(L.state["extra"]["retnorm"]) == float(prev.state["extra"]["retnorm"])   # statistics: carried
    assert "extra.rb" in info["reset"]
    assert L.meta["experience"]["lifetime"]["agent_environment_transitions"] == 1234


def test_replay_flush_empties_only_the_replay_buffer(initial):
    prev, fresh = _trained(), make(0)
    params = prev.state["params"]
    L, info = TR.apply("replay_flush", prev, make, 0, initial, 2)
    assert L is prev and info["reset"] == ["extra.rb"]
    assert _eq(L.state["params"], params) and int(L.state["n_updates"]) == 7
    assert _eq(L.state["extra"]["rb"], fresh.state["extra"]["rb"])


def test_permuted_keeps_each_leafs_values(initial):
    prev = _trained()
    L, info = TR.apply("permuted", prev, make, 0, initial, 3)
    a, b = _leaves(prev.state["params"]), _leaves(L.state["params"])
    assert all(np.array_equal(np.sort(x.ravel()), np.sort(y.ravel())) for x, y in zip(a, b))
    assert any(not np.array_equal(x, y) for x, y in zip(a, b) if x.size > 1)
    L2, _ = TR.apply("permuted", _trained(), make, 0, initial, 3)
    assert _eq(L.state["params"], L2.state["params"])                            # deterministic rule
    L3, _ = TR.apply("permuted", _trained(), make, 0, initial, 4)
    assert not _eq(L.state["params"], L3.state["params"])                        # phase-salted


def test_continual_is_identity_and_fresh_is_the_recorded_initial_state(initial):
    prev = _trained()
    assert TR.apply("continual", prev, make, 0, initial, 2)[0] is prev
    L, info = TR.apply("fresh", prev, make, 0, initial, 2)
    assert L.save_checkpoint() == initial and not info["prior_inherited"]
    with pytest.raises(ValueError):
        TR.apply("joint", prev, make, 0, initial, 2)


# ------------------------------------------------------------------------------------------------ CAM (object path)
CAM_TINY = {"model": {"d": 32, "dh": 48, "layers": 1, "heads": 2, "dk": 16, "dv": 16, "mem_slots": 16, "skills": 4,
                      "ds": 8, "da": 16, "ens": 2}, "seg_len": 4, "threads": 1}


def _cam(seed=0, variant="CAM-baseline"):
    import copy

    from crucible6.config import WorldConfig
    from crucible6.learners.cam_adapter import CamAdapter
    L = CamAdapter(variant, overrides=copy.deepcopy(CAM_TINY))
    L.initialize(WorldConfig(height=12, width=12, n_agents=2, n_sources=3, horizon=10), int(seed))
    return L


def test_cam_weight_only_and_permuted():
    torch = pytest.importorskip("torch")
    initial = _cam(0).save_checkpoint()
    prev = _cam(0)
    with torch.no_grad():
        for p in prev.model.parameters():
            p.add_(0.25)
    prev.meta["experience"] = {"lifetime": {"agent_environment_transitions": 99}, "worlds": [], "pretraining": None}
    L, info = TR.apply("weight_only", prev, _cam, 0, initial, 2)
    sp, sl = prev.model.state_dict(), L.model.state_dict()
    assert all(torch.equal(sp[k], sl[k]) for k in sp)
    fresh = _cam(0)
    assert L.ppo.opt.state_dict()["state"] == fresh.ppo.opt.state_dict()["state"]
    assert L.meta["experience"]["lifetime"]["agent_environment_transitions"] == 99
    P, _ = TR.apply("permuted", prev, _cam, 0, initial, 2)
    pp = P.model.state_dict()
    for k, v in sp.items():
        if v.dtype.is_floating_point:
            assert torch.equal(torch.sort(v.reshape(-1)).values, torch.sort(pp[k].reshape(-1)).values)
    assert any(not torch.equal(sp[k], pp[k]) for k in sp if sp[k].numel() > 1)
    with pytest.raises(TR.OperatorUnavailable):
        TR.apply("replay_flush", prev, _cam, 0, initial, 2)
    with pytest.raises(TR.OperatorUnavailable):           # weights move only between identical variants
        TR._weights_cam(prev, _cam(0, "CAM-no-episodic-memory"))
