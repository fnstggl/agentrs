"""Signal-mode tests (INTERFACE_CONTRACTS 5, D6-7): environment-provided, declared, nothing else."""
import numpy as np
import pytest

from crucible6.config import WorldConfig
from crucible6.env import MODES, signal
from crucible6.env.handbuilt import blank_state

CFG = WorldConfig(n_agents=4)


def _pair():
    prev, nxt = blank_state(CFG), blank_state(CFG)
    prev["agent_alive"][:] = [1, 1, 1, 0]          # agent 3 died earlier
    nxt["agent_alive"][:] = [1, 1, 0, 0]           # agent 2 dies during this tick
    nxt["agent_last_denergy"][:] = [-1, 32, -7, 0]
    return prev, nxt


def test_modes_are_declared():
    assert MODES == ("observation_only", "viability", "survival")
    with pytest.raises(ValueError):
        signal(np, CFG, "evaluator_score", *_pair())


def test_signal_values():
    prev, nxt = _pair()
    np.testing.assert_array_equal(signal(np, CFG, "observation_only", prev, nxt), np.zeros(4, np.float32))
    np.testing.assert_allclose(signal(np, CFG, "viability", prev, nxt), [-1 / 16, 2.0, -7 / 16, 0.0])
    np.testing.assert_array_equal(signal(np, CFG, "survival", prev, nxt), [1, 1, 0, 0])
    for m in MODES:
        assert signal(np, CFG, m, prev, nxt).dtype == np.float32


def test_signal_jax_batched_matches_numpy():
    jnp = pytest.importorskip("jax.numpy")
    prev, nxt = _pair()
    bp = {k: jnp.stack([jnp.asarray(v)] * 3) for k, v in prev.items()}
    bn = {k: jnp.stack([jnp.asarray(v)] * 3) for k, v in nxt.items()}
    for m in MODES:
        out = np.asarray(signal(jnp, CFG, m, bp, bn))
        assert out.shape == (3, 4)
        np.testing.assert_allclose(out[1], signal(np, CFG, m, prev, nxt))
