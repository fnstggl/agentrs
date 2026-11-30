"""LCL (predict.lcl): targets from executed, verified experience only; unbiased policy-specific evidence."""
import math
import random
from types import SimpleNamespace as NS

import torch

from cam_live.predict import lcl as L


def _rec(eid, achieved=(), negative=(), pending=(), r=None):
    qs, outs = [], []
    for kind, names in (("pos", achieved), ("neg", negative), ("pend", pending)):
        for n in names:
            q = NS(query_id=f"{eid}:{n}", categories=[L.VERIFIABLE], description=f"healthy {n}", metric=f"h.{n}")
            qs.append(q)
            if kind != "pend":
                outs.append(NS(query_id=q.query_id, verified=True, value=1.0 if kind == "pos" else 0.0,
                               status="observed"))
    diag = {"reward_signals": {"verified_progress_delta": r}} if r is not None else {}
    return NS(exp_id=eid, decision=NS(diagnostics=diag), result=NS(expected_outcomes=qs), pending_queries=[],
              outcomes=outs)


def test_read_trajectory_labels():
    recs = [_rec("a", negative=["x"]), _rec("b", achieved=["x"], r=0.5), _rec("c", achieved=["z"]),
            _rec("d", pending=["y"]), _rec("e")]
    st = L.read_trajectory(recs)
    assert [s.new for s in st] == [False, True, True, None, False]       # pending is no label
    assert st[1].achieved == ["healthy x"] and st[1].r_obj == 0.5 and st[0].r_obj == 0.0


def test_unverified_positive_is_not_achievement():
    r = _rec("a", achieved=["x"])
    r.outcomes[0].verified = False
    assert L.read_trajectory([r])[0].achieved == []


def test_nstep_parts():
    rew = [0.0, 0.0, 1.0, 0.0, 0.0]
    p, bi = L.nstep_parts(rew, 0, 3, 0.9, None, True)
    assert abs(p - 0.81) < 1e-9 and bi == 3
    p, bi = L.nstep_parts(rew, 0, 3, 0.9, 2, True)                     # terminal inside the window: no bootstrap
    assert abs(p - 0.81) < 1e-9 and bi is None
    p, bi = L.nstep_parts(rew, 3, 3, 0.9, None, True)                  # end of the stored trajectory
    assert p == 0.0 and bi is None


def test_first_achieved_and_realised():
    st = L.read_trajectory([_rec("a", achieved=["x"]), _rec("b", achieved=["y"], r=0.5), _rec("c", achieved=["x"])])
    assert L.first_achieved(st, 0) == [(0, "healthy x"), (1, "healthy y")]
    assert L.first_achieved(st, 1) == [(1, "healthy y")]                # x was first achieved before t = 1
    assert abs(L.realised([0, 0.5, 0.5], 1, 8, 0.9) - (0.5 + 0.45)) < 1e-9


def test_bet_increment_unbiased_and_bounded():
    rng = random.Random(0)
    pi_l = torch.tensor([0.7, 0.2, 0.1], dtype=torch.float64)
    pi_b = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    mu = 0.3 * pi_l + 0.7 * pi_b
    reward = [1.0, 0.0, 0.0]
    B = float(((pi_l - pi_b) / mu).abs().max())
    expect = float(((pi_l - pi_b) * torch.tensor(reward, dtype=torch.float64)).sum()) / B
    xs = []
    for _ in range(20000):
        a = int(torch.multinomial(mu, 1, generator=torch.Generator().manual_seed(rng.randrange(1 << 30))))
        x = L.bet_increment(pi_l, pi_b, mu, a, reward[a])
        assert abs(x) <= 1.0 + 1e-12
        xs.append(x)
    assert abs(sum(xs) / len(xs) - expect) < 0.02


def test_tilt_respects_feasibility_and_alpha_zero():
    pb = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    feas = torch.tensor([True, True, False])
    U = torch.tensor([0.0, 1.0, 5.0], dtype=torch.float64)
    p0 = L.tilt(pb, U, 0.0, 0.3, feas)
    assert float(p0[2]) == 0.0 and abs(float(p0[0]) - 0.625) < 1e-9
    p1 = L.tilt(pb, U, 4.0, 0.3, feas)
    assert float(p1[1]) > float(p0[1])


def test_state_mature_uses_executed_policy_evidence():
    st = L.LCLState(L.LCLConfig())
    for i in range(60):           # pi_L puts mass on action 0, which yields new verified outcomes; the base does not
        st.pending[f"d{i}"] = {"a": 0, "mu": [0.5, 0.5], "p_base": [0.2, 0.8], "pi_l": [0.9, 0.1],
                               "pi_x": [0.2, 0.8], "mode": "probe", "p_ver": 0.9}
        st.mature(f"d{i}", L.Step("e", 0.0, ["u"], True, True))
    assert st.tests["ordinary"].log_w > 0 and st.level("ordinary") > 0
    assert abs(st.tests["experiment"].log_w) < 1e-9       # pi_X == base: no evidence for the experimental policy
    assert st.alpha() > 0


def test_lifetime_clear_and_state_roundtrip():
    st = L.LCLState(L.LCLConfig())
    st.add_outcomes(["u1", "u2"])
    st.pending["x"] = {"a": 0}
    d = st.state_dict()
    st2 = L.LCLState(L.LCLConfig())
    st2.load_state_dict(d)
    assert st2.repertoire == ["u1", "u2"] and "x" in st2.pending
    from cam_live.credit.checkpoint import LIFETIME_CLEAR, LIFETIME_KEYS
    assert "lcl" in LIFETIME_KEYS["agent"] and LIFETIME_CLEAR["agent.lcl"]["pending"] == {}


def test_restart_betting_is_valid_under_the_null_and_recovers_after_improvement():
    rng = random.Random(1)
    alpha = 0.05
    false = 0
    for rep in range(200):                         # H0: E[x] = 0 (and < 0): wealth rarely reaches 1 / alpha
        b = L.RestartBetting(alpha)
        hit = False
        for _ in range(300):
            b.update(max(-1.0, min(1.0, rng.gauss(-0.02, 0.5))))
            hit = hit or b.log_w >= math.log(1 / alpha)
        false += hit
    assert false / 200 <= alpha + 0.03
    b, plain = L.RestartBetting(alpha), L.BettingTest(alpha, sign=1)
    for t in range(200):                           # bad early, informative later: the restarts recover
        x = -0.6 if t < 60 else 0.35
        b.update(x)
        plain.update(x)
    assert b.log_w >= math.log(1 / alpha) and b.log_w > plain.log_w
    st = b.state_dict()
    b2 = L.RestartBetting(alpha)
    b2.load_state_dict(st)
    assert abs(b2.log_w - b.log_w) < 1e-9


def test_support_weights_keep_learned_advantage_inside_the_prior_support():
    s = L.support_weights([-1.0, -4.0, -10.0, -20.0, None], -12.0, -6.0, [False, True, False, False, False])
    assert float(s[0]) == 1.0 and float(s[1]) == 0.0 and 0.0 < float(s[2]) < 1.0 and float(s[3]) == 0.0
    assert float(s[4]) == 1.0                    # no prior score: kept
    pb = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    feas = torch.ones(3, dtype=torch.bool)
    U = torch.tensor([0.0, 0.0, 3.0], dtype=torch.float64)
    sup = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
    p = L.tilt(pb, U, 4.0, 0.3, feas, sup)
    assert float(p[2]) <= float(pb[2]) + 1e-12     # never boosted outside the support, not even relatively
