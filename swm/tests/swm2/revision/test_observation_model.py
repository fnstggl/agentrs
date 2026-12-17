"""The reliability mixture P(y~|H) = (1 - eta) P_H(y~) + eta Q(y~), eta learned per source."""
import math
import random

from swm2.revision.evidence import AUDIT
from swm2.revision.observation_model import ObservationModel, mixture_loglik


def test_mixture_formula():
    om = ObservationModel(("s0",), base=(1, 9))  # prior mean eta ~ 0.1 (on the grid)
    st = om.state()
    e = st.eta("s0", 0)
    assert 0.07 < e < 0.13
    assert math.isclose(st.p_obs(0.9, "s0", 0), (1 - e) * 0.9 + 0.5 * e)
    lp, w_clean, e2 = st.loglik_and_update(0.9, 0, "s0", 0)
    assert math.isclose(lp, math.log((1 - e) * 0.1 + 0.5 * e)) and e2 == e
    assert math.isclose(1 - w_clean, 0.5 * e / ((1 - e) * 0.1 + 0.5 * e))  # responsibility of corruption
    assert math.isclose(mixture_loglik(0.9, 0, 0.1), math.log(0.9 * 0.1 + 0.05))


def test_eta_is_learned_per_source_and_audit_is_reliable():
    r = random.Random(0)
    om = ObservationModel(("s0", "s1"), base=(1, 49))
    st = om.state()
    for t in range(400):
        for s in ("s0", "s1"):
            y_true = int(r.random() < 0.5)
            p_true = 0.98 if y_true else 0.02
            y = y_true
            if s == "s1" and r.random() < 0.6:  # s1 reports a coin flip 60% of the time
                y = int(r.random() < 0.5)
            st.loglik_and_update(p_true, y, s, t)
    assert st.eta("s0", 400) < 0.05
    assert 0.35 < st.eta("s1", 400) < 0.8
    assert st.eta(AUDIT, 400) == 0.0


def test_elevated_onset_only_after_onset_and_only_for_its_scope():
    om = ObservationModel(("s0", "s1"), base=(1, 49), elevated=(1, 3))
    st = om.state(onset=100, scope="s1")
    assert st.eta("s1", 50) < 0.05
    assert 0.18 < st.eta("s1", 150) < 0.3  # Beta(1, 3) prior: mean 0.25
    assert st.eta("s0", 150) < 0.05


def test_a_surprising_label_is_cheaper_under_corruption():
    om = ObservationModel(("s0",))
    clean, noisy = om.state(), om.state(onset=0, scope="all")
    l_clean = clean.loglik_and_update(0.99, 0, "s0", 10)[0]
    l_noisy = noisy.loglik_and_update(0.99, 0, "s0", 10)[0]
    assert l_noisy > l_clean
