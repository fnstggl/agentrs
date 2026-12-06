"""crucible6.formal.env.FormalEnv: the learner-facing API stub (contract v4 5.7)."""
from __future__ import annotations

import numpy as np

from crucible6.formal.env import FormalEnv, FormalEnvConfig
from crucible6.formal.registry import Registry
from formal_helpers import f0fd


def _env(**kw):
    fd = f0fd()
    reg = Registry(fd)
    return FormalEnv(fd, reg, FormalEnvConfig(**kw)), reg


def _push(env, *labels):
    out = None
    for lab in labels:
        out = env.step(env.labels.index(lab))
    return out


def test_goal_episode_accepts_and_registers():
    env, reg = _env()
    obs = env.reset(goal=(tuple("|- ( ph -> ( ps -> ph ) )".split()), ()))
    assert obs["stack"].shape == (16, 64) and obs["target_len"] == 10
    obs, sig, done, info = _push(env, "wph", "wps", "ax-1")
    assert done and info["verdict"].accepted and info["index"] == 0 and len(reg) == 1 and sig == 0
    assert obs["registry_count"] == 1


def test_step_failure_ends_episode_and_invalid_push_is_noop():
    env, reg = _env()
    env.reset()
    obs, _s, done, info = env.step(env.A_THM + 5)           # thm.5 does not exist yet
    assert not done and info["invalid_push"] == "forward_or_self_reference" and obs["stack_len"][0] == 0
    obs, _s, done, info = _push(env, "ax-mp")                # underflow
    assert done and info["verdict"].reason == "stack_underflow" and len(reg) == 0


def test_conjecture_mode_and_signal():
    fd = f0fd()
    reg = Registry(fd)
    events = []
    env = FormalEnv(fd, reg, FormalEnvConfig(), signal_fn=lambda ev: events.append(ev) or (
        1 if ev.get("kind") == "submitted" and ev["verdict"].accepted else 0))
    env.reset()
    for s in "|- x = x".split():
        env.step(env.A_SYM + env.symbols.index(s))
    env.step(env.A_END)
    assert env.target == ("|-", "x", "=", "x")
    _o, sig, done, info = _push(env, "vx", "ax-eqr")
    assert done and sig == 1 and reg.entries[0].stmt == ("|-", "x", "=", "x")


def test_conditional_goal_and_submit_without_target():
    env, reg = _env()
    env.reset(goal=(("|-", "ps"), (("|-", "ph"), ("|-", "(", "ph", "->", "ps", ")"))))
    _push(env, "wph", "wps")
    env.step(env.A_HYP + 0)
    env.step(env.A_HYP + 1)
    _o, _s, done, info = _push(env, "ax-mp")
    assert done and info["verdict"].accepted and info["verdict"].conditional and reg.entries[0].conditional
    env.reset()
    _push(env, "vx", "ax-eqr")
    _o, _s, done, info = env.step(env.A_SUBMIT)
    assert done and info["verdict"].accepted and info["index"] == 1


def test_action_budget_ends_episode():
    env, _reg = _env(episode_actions=3)
    env.reset()
    for _ in range(2):
        _o, _s, done, _i = _push(env, "wph")
        assert not done
    _o, _s, done, _i = _push(env, "wph")
    assert done
    assert isinstance(env.n_actions, int) and env.n_actions == env.A_SUBMIT + 1
    assert np.all(env._obs()["actions_left"] == 0)


def test_submission_event_says_whether_appended():
    fd = f0fd()
    reg = Registry(fd)
    events = []
    env = FormalEnv(fd, reg, FormalEnvConfig(), signal_fn=lambda ev: events.append(ev) or 0)
    for _ in range(2):
        env.reset(goal=(("|-", "x", "=", "x"), ()))
        _push(env, "vx", "ax-eqr")
    env.reset(goal=(("|-", "y", "=", "y"), ()))            # an alpha-variant: verified, not appended
    _push(env, "vy", "ax-eqr")
    subs = [e for e in events if e and e.get("kind") == "submitted"]
    assert [e["appended"] for e in subs] == [True, False, False] and [e["index"] for e in subs] == [0, 0, 0]
