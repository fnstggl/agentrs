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
    assert MODES == ("observation_only", "viability", "survival", "intake", "team_intake", "priced_intake")
    with pytest.raises(ValueError):
        signal(np, CFG, "evaluator_score", *_pair())


def test_signal_values():
    prev, nxt = _pair()
    np.testing.assert_array_equal(signal(np, CFG, "observation_only", prev, nxt), np.zeros(4, np.float32))
    np.testing.assert_allclose(signal(np, CFG, "viability", prev, nxt), [-1 / 16, 2.0, -7 / 16, 0.0])
    np.testing.assert_array_equal(signal(np, CFG, "survival", prev, nxt), [1, 1, 0, 0])
    for m in [m for m in MODES if m != "team_intake"]:          # team_intake: v3 worlds only
        lam = 0.5 if m == "priced_intake" else None              # priced_intake: lambda from the declared schedule
        assert signal(np, CFG, m, prev, nxt, lam=lam).dtype == np.float32


def test_signal_jax_batched_matches_numpy():
    jnp = pytest.importorskip("jax.numpy")
    prev, nxt = _pair()
    bp = {k: jnp.stack([jnp.asarray(v)] * 3) for k, v in prev.items()}
    bn = {k: jnp.stack([jnp.asarray(v)] * 3) for k, v in nxt.items()}
    for m in [m for m in MODES if m != "team_intake"]:          # team_intake: v3 worlds only
        lam = 0.5 if m == "priced_intake" else None              # priced_intake: lambda from the declared schedule
        out = np.asarray(signal(jnp, CFG, m, bp, bn, lam=lam))
        assert out.shape == (3, 4)
        np.testing.assert_allclose(out[1], signal(np, CFG, m, prev, nxt, lam=lam))


def test_intake_values():
    from crucible6 import schema
    prev, nxt = _pair()
    nxt["agent_last_action"][:] = [schema.a_react(CFG), schema.a_react(CFG), schema.A_MOVE, schema.a_react(CFG)]
    nxt["agent_last_ok"][:] = [1, 0, 1, 1]
    nxt["agent_last_denergy"][:] = [18, -2, -3, 40]
    r = signal(np, CFG, "intake", prev, nxt)
    # agent 0: successful REACT credited 18 + basal 1 + REACT cost 1 = 20; agent 1 failed; agent 2 did not REACT;
    # agent 3 was already dead
    np.testing.assert_allclose(r, [20 / 16, 0.0, 0.0, 0.0])
    assert "intake" in MODES
