"""Posterior updates, the explicit unknown alternative and prospective-only credit."""
import math

from swm2.revision.evidence import EvidenceLog
from swm2.revision.hypotheses import AdaptiveConst, Hypothesis, Pred, Threshold, WithException
from swm2.revision.observation_model import ObservationModel
from swm2.revision.posterior import Posterior
from swm2.revision.priors import Priors

SOURCES = ("s0",)


def inc_rule():
    m = Threshold("amount", 500, 1, eps=0.02, widths=(5.0,))
    m.shared = True
    return m


def hyp(hid, cause, mech, created, dl=1.0, read=(0,)):
    om = ObservationModel(SOURCES)
    return Hypothesis(hid, cause, mech, om.state(), dl, created, provenance={"read_folds": read})


def test_posterior_prefers_the_hypothesis_that_predicts_better_and_sums_to_one():
    inc = inc_rule()
    log = EvidenceLog()
    exc = WithException(inc, Pred("flag", "==", "1"), AdaptiveConst(1, 1))
    post = Posterior(Priors())
    h_exc = hyp("H2|flag", "H2", exc, created=0)
    h_bad = hyp("H2|region", "H2", WithException(inc, Pred("region", "==", "n"), AdaptiveConst(1, 1)), created=0)
    om = ObservationModel(SOURCES)
    post.add(h_exc, om.state(), [], lambda o: inc.p1(o.x, o.t))
    post.add(h_bad, om.state(), [], lambda o: inc.p1(o.x, o.t))
    for t in range(60):
        flag = "1" if t % 6 == 0 else "0"
        x = {"amount": 100.0 + 7 * t, "flag": flag, "region": "n" if t % 2 else "s"}
        y = 0 if flag == "1" else 1  # every flagged case is rejected although its amount is low
        o = log.add(t, x, y, "s0", pred=inc.p1(x, t))
        post.step(o, inc.p1(o.x, o.t))
    w0, ws = post.weights()
    assert ws[0][0].hyp.hid == "H2|flag"
    assert abs(w0 + sum(w for _, w in ws) - 1) < 1e-9
    cp = post.cause_posterior(p_shift=0.0)
    assert abs(sum(cp.values()) - 1) < 1e-9
    assert cp["H2"] > 0.9


def test_unknown_keeps_nonzero_weight():
    inc = inc_rule()
    post = Posterior(Priors())
    from swm2.revision.hypotheses import ResidualCells
    u = hyp("unknown@0", "unknown", ResidualCells(inc, [("region",)], lambda f, x: x[f]), created=0, dl=8.0)
    post.add(u, ObservationModel(SOURCES).state(), [], lambda o: inc.p1(o.x, o.t))
    log = EvidenceLog()
    for t in range(30):
        x = {"amount": 100.0, "region": "n"}
        o = log.add(t, x, 1, "s0", pred=inc.p1(x, t))
        post.step(o, inc.p1(x, t))
    cp = post.cause_posterior()
    assert 0 < cp["unknown"] < 0.5


def _stream_with_surprise():
    """40 confirming cases, then one surprising case at t=40 (flag=1 rejected), more confirming cases."""
    inc = inc_rule()
    log = EvidenceLog()
    obs = []
    for t in range(41):
        flag = "1" if t == 40 else "0"
        x = {"amount": 200.0, "flag": flag}
        obs.append(log.add(t, x, 0 if t == 40 else 1, "s0", pred=inc.p1(x, t)))
    return inc, log, obs


def test_hypothesis_written_after_the_surprise_gets_no_credit_for_it():
    inc, log, obs = _stream_with_surprise()
    om = ObservationModel(SOURCES)
    # a post-hoc explanation written by someone who saw ALL the data (both folds): prospective credit only
    h = hyp("H2|flag|posthoc", "H2", WithException(inc, Pred("flag", "==", "1"), AdaptiveConst(0.1, 5.0)),
            created=41, read=(0, 1))
    post = Posterior(Priors())
    s = post.add(h, om.state(), log.window(0, 41), lambda o: inc.p1(o.x, o.t))
    assert s.n_ho == 0 and s.ll_ho == 0.0
    w_before = post.cause_posterior()["H2"]
    # the same structure proposed from fold 0 only is credited on the held-out fold, never on fold 0
    h2 = hyp("H2|flag|fold0", "H2", WithException(inc, Pred("flag", "==", "1"), AdaptiveConst(0.1, 5.0)),
             created=41, read=(0,))
    s2 = post.add(h2, om.state(), log.window(0, 41), lambda o: inc.p1(o.x, o.t))
    credited = [o for o in obs if o.fold == 1]
    assert s2.n_ho == len(credited)
    surprise_fold = obs[40].fold
    if surprise_fold == 0:  # the proposer read the surprise: no credit for it
        assert s2.ll_ho <= 1e-9
    else:
        assert s2.ll_ho > 0
    # prospective credit accrues only from new observations
    x = {"amount": 210.0, "flag": "1"}
    o = log.add(41, x, 0, "s0", pred=inc.p1(x, 41))
    post.step(o, inc.p1(x, 41))
    assert post.items["H2|flag|posthoc"].n_pr == 1
    assert post.items["H2|flag|posthoc"].ll_pr > 0
    assert post.cause_posterior()["H2"] > w_before


def test_description_length_penalises_complexity():
    inc = inc_rule()
    post = Posterior(Priors())
    om = ObservationModel(SOURCES)
    same = WithException(inc, Pred("flag", "==", "1"), AdaptiveConst(1, 1))
    post.add(hyp("simple", "H2", same, created=0, dl=1.0), om.state(), [], lambda o: inc.p1(o.x, o.t))
    post.add(hyp("complex", "H2", same.fresh(), created=0, dl=6.0), om.state(), [], lambda o: inc.p1(o.x, o.t))
    w = dict((s.hyp.hid, v) for s, v in post.weights()[1])
    assert math.isclose(w["simple"] / w["complex"], math.exp(5.0), rel_tol=1e-6)
