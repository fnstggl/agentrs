"""N11 (review M4_E8v2_PREREG): learner-side goals for FormalEnv must be plain str. A goal held as numpy strings is
REJECTed by the kernel's exact-type trust boundary; through learn.formal_goals.plain_goal the same goal is ACCEPTed
(replayed known F0 proofs through FormalEnv actions)."""
import numpy as np

from crucible6.formal import f0, kernel
from crucible6.formal.env import FormalEnv, FormalEnvConfig
from crucible6.formal.registry import Registry
from crucible6.learn.formal_goals import PlainGoals, plain_goal


def _replay(fd, t, goal):
    reg = Registry(fd)
    env = FormalEnv(fd, reg, FormalEnvConfig(episode_actions=len(t.proof) + 2, max_hyps=max(8, len(t.ehyps))),
                    submitter="el-test")
    idx = {lab: i for i, lab in enumerate(env.labels)}
    acts = []
    for lab in t.proof:
        hi = kernel._index(lab, kernel.HYP)
        acts.append(idx[lab] if lab in idx else env.A_HYP + hi if hi is not None and hi >= 0 else None)
    if None in acts:
        return None
    env.reset(goal=goal)
    info = {}
    for a in acts:
        _o, _s, done, info = env.step(a)
        if done:
            break
    v = info.get("verdict")
    return bool(v is not None and v.accepted)


def test_plain_goal_types_and_formal_env_acceptance():
    fd = f0.load_f0()
    out, _ = f0.corpus()
    thms = [t for _, t, _ in out if all(not lab.startswith("thm.") for lab in t.proof)][:6]
    assert thms
    n_np_rejected = n_plain_accepted = 0
    for t in thms:
        np_goal = (np.array(t.stmt), [np.array(h) for h in t.ehyps])      # a sampler holding numpy strings
        g = plain_goal(np_goal)
        assert type(g[0]) is tuple and all(type(s) is str for s in g[0])
        assert all(type(h) is tuple and all(type(s) is str for s in h) for h in g[1])
        assert g == (tuple(t.stmt), tuple(tuple(h) for h in t.ehyps))
        raw = (tuple(np_goal[0]), tuple(tuple(h) for h in np_goal[1]))       # numpy strings inside builtin tuples
        r_raw, r_plain = _replay(fd, t, raw), _replay(fd, t, g)
        if r_raw is None:
            continue
        n_np_rejected += (r_raw is False)
        n_plain_accepted += (r_plain is True)
    assert n_plain_accepted >= 1 and n_np_rejected == n_plain_accepted
    assert plain_goal(None) is None
    wrapped = PlainGoals(lambda: (np.array(["a", "b"]), []))
    assert wrapped() == (("a", "b"), ())
    assert list(PlainGoals(iter([(np.array(["x"]), [])]))) == [(("x",), ())]
