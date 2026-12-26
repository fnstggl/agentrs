"""BOCPD on a known change, the robust variant, and conditional vs raw-error monitoring under input shift."""
import random

from swm2.revision.change_point import BOCPD, BetaBernoulli, ConditionalFlip, InputMarginal, Robust


def bern_stream(seed=0, t_change=150, n=260, p0=0.05, p1=0.5):
    r = random.Random(seed)
    return [int(r.random() < (p0 if t < t_change else p1)) for t in range(n)]


def test_bocpd_finds_a_known_change():
    xs = bern_stream()
    cp = BOCPD(BetaBernoulli(1, 15), hazard=1 / 250)
    first_alarm = None
    for t, e in enumerate(xs):
        cp.update(e, t)
        if first_alarm is None and cp.alarm(0, 5, 0.7):
            first_alarm = t
    assert first_alarm is not None and 150 <= first_alarm <= 185
    assert abs(cp.map_start() - 150) <= 12
    # run-length posterior is normalised
    assert abs(sum(p for _, p in cp.start_posterior()) - 1) < 1e-6


def test_no_alarm_on_a_stable_stream():
    for seed in range(5):
        xs = bern_stream(seed, t_change=10**9)
        cp = BOCPD(BetaBernoulli(1, 15), hazard=1 / 250)
        alarms = 0
        for t, e in enumerate(xs):
            cp.update(e, t)
            alarms += cp.alarm(0, 5, 0.7)
        assert alarms == 0


def test_robust_variant_downweights_an_isolated_outlier():
    xs = [0] * 100 + [1, 1] + [0] * 10
    std = BOCPD(BetaBernoulli(1, 50), hazard=1 / 100)
    rob = BOCPD(Robust(BetaBernoulli(1, 50), 0.1), hazard=1 / 100)
    p_std = p_rob = 0.0
    for t, e in enumerate(xs):
        std.update(e, t)
        rob.update(e, t)
        if t == 101:
            p_std, p_rob = std.p_start_after(90), rob.p_start_after(90)
    assert p_rob < p_std


def test_conditional_monitor_ignores_input_shift_that_raw_error_flags():
    """A well-calibrated soft rule: inputs move towards its uncertain region at t=150. The raw error rate jumps; the
    conditional mechanism does not change."""
    r = random.Random(3)
    raw = BOCPD(BetaBernoulli(1, 15), hazard=1 / 250)
    cond = BOCPD(Robust(ConditionalFlip(), 0.05), hazard=1 / 250)
    raw_alarm = cond_alarm = False
    for t in range(320):
        if t < 150:
            p = r.choice((0.02, 0.98))  # cases far from the boundary
        else:
            p = r.choice((0.3, 0.5, 0.7))  # cases near it
        y = int(r.random() < p)
        raw.update(int((p >= 0.5) != (y == 1)), t)
        cond.update((y, p), t)
        raw_alarm |= raw.alarm(0, 5, 0.7)
        cond_alarm |= cond.alarm(0, 5, 0.7)
    assert raw_alarm and not cond_alarm


def test_conditional_monitor_detects_a_real_change():
    r = random.Random(4)
    cond = BOCPD(Robust(ConditionalFlip(), 0.05), hazard=1 / 250)
    alarm_t = None
    for t in range(300):
        p = r.choice((0.03, 0.97))
        truth = p if t < 150 or r.random() < 0.7 else 1 - p  # 30% of cases flip from t = 150
        y = int(r.random() < truth)
        cond.update((y, p), t)
        if alarm_t is None and cond.alarm(0, 5, 0.7):
            alarm_t = t
    assert alarm_t is not None and 150 <= alarm_t <= 200


def test_input_marginal_detects_distribution_shift():
    r = random.Random(5)
    cp = BOCPD(InputMarginal([10, 4]), hazard=1 / 250)
    for t in range(300):
        if t < 150:
            obs = (r.randrange(10), r.randrange(4))
        else:
            obs = (r.choice((4, 5)), 0 if r.random() < 0.6 else r.randrange(4))
        cp.update(obs, t)
    assert cp.p_start_after(100) > 0.9
    assert abs(cp.map_start() - 150) <= 10
