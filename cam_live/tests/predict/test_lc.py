"""LC (cam_live.predict.lc): n-step TD targets, hindsight relabelling, the authority gate, selection, anti-collapse
terms, the EMA target, and that ServiceLab's hidden mechanics reach the learner only through what was observed."""
from __future__ import annotations

import math
import os
import random
import sys

import pytest
import torch

from cam_live.predict import lc as LC

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "..", "scripts")


def brute(t, rew, term, T, n, gamma, v, bootstrap=True):
    """Direct definition: sum_{k<m} gamma^k r_{t+k} up to the goal's completion, + gamma^m v[t+m] unless it
    completed inside the m steps."""
    m = min(n, T - t)
    y = 0.0
    for k in range(m):
        y += gamma ** k * rew[t + k]
        if term == t + k:
            return y
    return y + (gamma ** m * v[t + m] if bootstrap else 0.0)


def test_td_target_matches_the_definition():
    rng = random.Random(0)
    for _ in range(3000):
        T = rng.randint(1, 25)
        t = rng.randrange(T)
        term = rng.choice([None] + list(range(t, T)))
        rew = [rng.choice([0.0, 0.0, 0.5, 1.0]) for _ in range(T)]
        n = rng.randint(1, 20)
        g = rng.choice([0.0, 0.5, 0.9, 0.99])
        v = [rng.random() for _ in range(T + 1)]
        for bs in (True, False):
            assert LC.nstep_value(t, rew, term, T, n, g, v, bs) == pytest.approx(brute(t, rew, term, T, n, g, v, bs))
        # a single verified outcome as a goal: indicator rewards, terminal there
        j = rng.choice([None] + list(range(t, T)))
        ind = LC.indicator_rewards(j, T)
        assert sum(ind) == (0 if j is None else 1)
        assert LC.nstep_value(t, ind, j, T, n, g, v) == pytest.approx(brute(t, ind, j, T, n, g, v))


def test_td_target_terminal_truncation_and_invalid():
    ind = LC.indicator_rewards
    # completed inside the n steps: discounted terminal reward, no bootstrap
    assert LC.td_target(3, ind(5, 10), 5, 10, 4, 0.9) == (pytest.approx(0.81), None)
    # not completed inside: bootstrap from window t + n
    assert LC.td_target(3, ind(9, 10), 9, 10, 4, 0.9) == (0.0, 7)
    # partial verified progress inside the n steps is counted, then bootstrapped
    assert LC.td_target(3, [0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0], None, 10, 4, 0.9) == (pytest.approx(0.45), 7)
    # truncation at T is not termination: bootstrap from the window after the last decision
    assert LC.td_target(8, ind(None, 10), None, 10, 4, 0.9) == (0.0, 10)
    # one-step without bootstrap = immediate reward only (LA's one-step Q)
    assert LC.td_target(3, ind(3, 10), 3, 10, 1, 0.9, bootstrap=False) == (1.0, None)
    assert LC.td_target(3, ind(4, 10), 4, 10, 1, 0.9, bootstrap=False) == (0.0, None)
    with pytest.raises(ValueError):
        LC.td_target(5, ind(4, 10), 4, 10, 4, 0.9)          # a goal completed before t is not a sample for it
    with pytest.raises(ValueError):
        LC.td_target(10, ind(None, 10), None, 10, 4, 0.9)


def test_hindsight_goals_are_only_verified_future_outcomes():
    rng = random.Random(1)
    ach = [(1, "component healthy: cache"), (4, "component healthy: database"), (6, "component healthy: cache"),
           (6, "feature check passed: page caching")]
    obj = ("feature check passed: page caching", 6)
    allowed = {o for _, o in ach} | {obj[0]}
    n_rel = 0
    for _ in range(3000):
        t = rng.randrange(8)
        g, j, rel = LC.her_goal(ach, obj, t, rng, 0.5)
        assert g in allowed                                   # nothing that was not verified becomes a goal
        if rel:
            n_rel += 1
            assert j is not None and j >= t
            assert (j, g) in ach                              # the decision at which it was verified
            assert j == min(jj for jj, oo in ach if oo == g and jj >= t)    # its first verification at or after t
        else:
            assert (g, j) == obj
        if t > 6:
            assert not rel                                    # nothing verified later: the original objective
    assert 0.3 < n_rel / 3000 < 0.6
    assert LC.her_goal(ach, obj, 0, rng, 0.0)[2] is False
    assert all(LC.her_goal(ach, obj, 2, rng, 1.0)[2] for _ in range(50))
    # an unachieved objective stays unachieved; no fabricated success
    assert LC.her_goal([], ("feature check passed: x", None), 0, rng, 1.0) == ("feature check passed: x", None, False)


def test_realised_return():
    rew = [0.0, 0.0, 0.5, 0.0, 0.5, 0.0]
    assert LC.realised_return(1, rew, 4, 0.9) == pytest.approx(0.9 * 0.5 + 0.9 ** 3 * 0.5)
    assert LC.realised_return(1, rew, 4, 0.9, horizon=2) == pytest.approx(0.45)     # truncated after 2 decisions
    assert LC.realised_return(2, LC.indicator_rewards(None, 6), None, 0.9) == 0.0


def test_authority_gate_null_and_signal():
    rng = random.Random(2)
    # null 1: the realised return depends on the predicted state value, not on the preferred action - even though A
    # and G - V would share the -V term
    pos = 0
    for rep in range(300):
        g = LC.AuthorityGate(full=0.5, min_n=8)
        for i in range(60):
            v = rng.random()
            g.add(rng.gauss(0, 0.1) - 0.3 * v, v, v + rng.gauss(0, 0.2), f"o{i // 12}")
        pos += g.level() > 0
    assert pos / 300 < 0.08
    # null 2: an association that holds inside one objective with a random sign (a repeated action that happened to
    # pay there) does not replicate across objectives: the jackknife over objectives keeps the level at zero mostly
    pos = 0
    for rep in range(300):
        g = LC.AuthorityGate(full=0.5, min_n=8)
        for k in range(5):
            c = rng.gauss(0, 1)
            for _ in range(15):
                x = rng.gauss(0, 1)
                g.add(x, 0.5, c * x + 0.5 * rng.gauss(0, 1), f"o{k}")
        pos += g.level() > 0
    assert pos / 300 < 0.15
    # nothing achieved (G = 0 throughout): no authority, however the predictions move
    g = LC.AuthorityGate(full=0.5, min_n=8)
    for i in range(40):
        v = 0.5 - 0.01 * i
        g.add(0.2 - v, v, 0.0, f"o{i // 10}")
    assert g.level() == 0.0
    # a replicated association earns full authority, but only once >= 3 objectives and >= min_n decisions contribute
    g = LC.AuthorityGate(full=0.5, min_n=8)
    for i in range(30):
        x, v = rng.gauss(0, 1), rng.random()
        g.add(x, v, v + x + 0.3 * rng.gauss(0, 1), "o0" if i < 15 else "o1")
    assert g.level() == 0.0                                    # two objectives only
    for _ in range(15):
        x, v = rng.gauss(0, 1), rng.random()
        g.add(x, v, v + x + 0.3 * rng.gauss(0, 1), "o2")
    assert g.level() == 1.0
    # a sliding window over the newest objectives forgets an early, uninformative period
    r = LC.AuthorityGate(full=0.5, min_n=8, recent=3)
    for k in range(6):
        for _ in range(15):
            x, v = rng.gauss(0, 1), rng.random()
            y = v + rng.gauss(0, 1) if k < 3 else v + x + 0.3 * rng.gauss(0, 1)
            r.add(x, v, y, f"o{k}")
    assert len(r._active()) == 45 and r.level() == 1.0
    st = g.state_dict()
    h = LC.AuthorityGate()
    h.load_state_dict(st)
    assert h.corr() == pytest.approx(g.corr())


def test_select_probs():
    logp0 = torch.log_softmax(torch.tensor([2.0, 0.0, -1.0, 0.5]), -1)
    q = torch.tensor([0.1, 0.9, 0.2, 0.3])
    p, pi = LC.select_probs(logp0, q, 0.0, 0.3, 0.0)
    assert torch.allclose(pi, logp0.exp())                     # no authority: the backbone's prior
    p, pi = LC.select_probs(logp0, q, 20.0, 0.3, 0.05)
    assert float(p.sum()) == pytest.approx(1.0)
    assert int(p.argmax()) == 1
    assert float(p.min()) >= 0.05 / 4 - 1e-9                   # epsilon floor: exact propensities everywhere
    p1, _ = LC.select_probs(logp0, q, 5.0, 0.3, 0.0)
    p2, _ = LC.select_probs(logp0, q, 10.0, 0.3, 0.0)
    assert float(p2[1]) > float(p1[1])                         # more authority -> more mass on the higher value


def test_vicreg_and_spread():
    torch.manual_seed(0)
    spread = torch.randn(64, 32)
    collapsed = torch.randn(1, 32).expand(64, 32) + 1e-3 * torch.randn(64, 32)
    v_s, _ = LC.vicreg_terms(spread, 0.5)
    v_c, _ = LC.vicreg_terms(collapsed, 0.5)
    assert float(v_s) == pytest.approx(0.0, abs=1e-6)
    assert float(v_c) > 0.45
    assert LC.pairwise_rel_distance(spread) > 1.0
    assert LC.pairwise_rel_distance(collapsed) < 0.01


def test_ema_target():
    torch.manual_seed(0)
    m = torch.nn.Linear(3, 2)
    tg = LC.EMATarget({"m": m})
    w0 = m.weight.detach().clone()
    with torch.no_grad():
        m.weight.add_(1.0)
    tg.update(0.25)
    assert torch.allclose(tg.target["m"].weight, w0 + 0.25)
    assert not any(p.requires_grad for p in tg.target["m"].parameters())
    tg.hard_sync()
    assert torch.allclose(tg.target["m"].weight, m.weight)


def test_value_head_shapes_and_outcome_class():
    h = LC.GoalValueHead(16, 32, 3)
    assert h(torch.randn(5, 7, 16)).shape == (5, 7, 3)
    assert LC.outcome_class("ok", "none", 8) == LC.outcome_class("ok", "none", 8)
    assert 0 <= LC.outcome_class("failed", "dependency", 8) < 8


def test_servicelab_hidden_mechanics_reach_the_learner_only_through_observation():
    sys.path.insert(0, os.path.abspath(SCRIPTS))
    import lc_env
    import lc_items
    rng = random.Random(3)
    for seed in range(6):
        w = lc_env.World.make(seed)
        for f in lc_env.FEATURE_NAMES[:4]:
            env = lc_env.Episode(w, f, 20, informative=bool(seed % 2))
            texts, tried = [], set()
            acts = lc_env.all_actions()
            while not env.done:
                op, args = rng.choice(acts)
                res = env.step(op, args)
                spec = lc_items.action_spec(op, args)
                for it in lc_items.step_items(spec, res.status, res.failure_class, res.text, res.verified,
                                              0.0, len(env.installed), env.t, res.readings, env.pass_share()):
                    texts.append(it.text)
                if op == "install":
                    tried.add((args["component"], args["variant"]))
                if op == "inspect":
                    assert "variant" not in res.text and w.good_variant[args["component"]] not in res.text
                if res.failure_class == "dependency" and env.informative:     # names a prerequisite, nothing else
                    miss = res.text.rsplit(": ", 1)[1].replace(" is not installed", "")
                    assert miss in w.prereqs[args["component"]] and miss not in env.installed
            for c in lc_env.NAMES:
                good = w.good_variant[c]
                if (c, good) not in tried:              # the compatible variant was never tried: nothing says it
                    assert not any(f"{c} ({good}) installed" in t for t in texts)
                    assert not any(lc_env.component_outcome(c) == t for t in texts)
            # verified outcomes are exactly the state changes that happened; the objective's rewards sum to its share
            assert sum(t.startswith("component healthy: ") for t in texts) == len(env.installed)
            assert ("feature check passed: " + f) in texts if env.pass_share() >= 1.0 else True


def test_candidate_attention_starts_neutral_and_reads_the_core_states():
    torch.manual_seed(0)
    att = LC.CandidateAttention(16, n_heads=4)
    e_a, h = torch.randn(2, 5, 16), torch.randn(2, 7, 16)
    pad = torch.ones(2, 7, dtype=torch.bool)
    pad[1, 4:] = False
    assert torch.allclose(att(e_a, h, pad), torch.zeros(2, 5, 16))        # z unchanged at initialisation
    torch.nn.init.normal_(att.o.weight)
    o1 = att(e_a, h, pad)
    h2 = h.clone()
    h2[1, 5:] = 100.0                                                       # padded positions are never read
    assert torch.allclose(att(e_a, h2, pad)[1], o1[1], atol=1e-5)
    h3 = h.clone()
    h3[0, 2] += 1.0                                                         # a real token's state is read
    assert not torch.allclose(att(e_a, h3, pad)[0], o1[0])


def test_inrun_glm_learns_and_forgets_toward_the_prior():
    torch.manual_seed(0)
    g = LC.InRunGLM(24, k=8, prior_var=1.0, noise=0.05, forget=1.0, seed=1)
    z = torch.randn(200, 24)
    x = g.features(z)
    w = torch.randn(9, dtype=torch.float64)
    y = (x @ w).float()
    for i in range(150):
        g.update(x[i], float(y[i]))
    mu, var = g.predict(x[150:])
    assert float(torch.corrcoef(torch.stack([mu, y[150:]]))[0, 1]) > 0.95       # prequential fit of a linear target
    assert bool((var > 0).all())
    h = LC.InRunGLM(24, k=8, forget=0.5, seed=1)
    h.update(x[0], 1.0)
    for _ in range(40):
        h.update(torch.zeros(9, dtype=torch.float64), 0.0)                      # no information: back to the prior
    assert float(h.predict(x[:1])[0].abs()) < 1e-6


def test_betting_increment_bounded_and_null():
    rng = random.Random(4)
    for _ in range(500):
        n = 6
        pl = torch.softmax(torch.randn(n), -1)
        p0 = torch.softmax(torch.randn(n), -1)
        pb = 0.9 * torch.softmax(torch.randn(n), -1) + 0.1 / n
        a, r = rng.randrange(n), rng.random()
        x = LC.betting_increment(pl, p0, pb, a, r)
        assert -1.0 - 1e-9 <= x <= 1.0 + 1e-9
        assert LC.betting_increment(p0, p0, pb, a, r) == 0.0                     # pi_L = pi0: no evidence either way
        # E_b[x] = sum_a (pl - p0)(a) r(a) / B: equals (V_L - V_0) / B for any reward function r(a)
        rv = torch.rand(n)
        ex = sum(float(pb[i]) * LC.betting_increment(pl, p0, pb, i, float(rv[i])) for i in range(n))
        B = float(((pl - p0) / pb).abs().max())
        assert ex == pytest.approx(float(((pl - p0) * rv).sum()) / B, abs=1e-6)
