"""EIG picks the discriminating probe in a hand-built 4-hypothesis case:
threshold change vs flagged-account exception vs credit rule vs noise."""
import math

from swm2.revision.experiment_design import Probe, choose_probe, eig, sequence_value, value_of_information
from swm2.revision.hypotheses import AdaptiveConst, Hypothesis, Pred, Threshold, WithException
from swm2.revision.observation_model import ObservationModel
from swm2.revision.revision_policy import Policy

OM = ObservationModel(("s0",))


def hyp(cause, mech):
    return Hypothesis(cause, cause, mech, OM.state(), 0.0, 0)


def four():
    inc = Threshold("amount", 500, 1, eps=0.01, widths=(1.0,))
    change = Threshold("amount", 300, 1, eps=0.01, widths=(1.0,))  # H3: the threshold moved to 300
    exception = WithException(inc, Pred("flag", "==", "1"), AdaptiveConst(1, 99))  # H2: flagged -> reject
    credit = Threshold("score", 600, 0, eps=0.01, widths=(1.0,))  # H1: approve iff score > 600
    noise = inc  # H4: the world follows the rule, the labels were corrupted (the audit sees the truth)
    return [(hyp("H3", change), 0.25), (hyp("H2", exception), 0.25), (hyp("H1", credit), 0.25),
            (hyp("H4", noise), 0.25)]


A = Probe({"amount": 400.0, "flag": "1", "score": 400.0})  # H4 says approve, H3/H2/H1 reject
B = Probe({"amount": 400.0, "flag": "0", "score": 700.0})  # H3 rejects, the others approve
C = Probe({"amount": 100.0, "flag": "1", "score": 400.0})  # H3/H4 approve, H2/H1 reject: splits 2 / 2
D = Probe({"amount": 100.0, "flag": "0", "score": 700.0})  # everyone approves


def test_eig_values_and_choice():
    w = four()
    vals = {k: eig(w, p.x, 0) for k, p in zip("ABCD", (A, B, C, D))}
    assert vals["D"] < 0.05
    assert vals["C"] > vals["A"] and vals["C"] > vals["B"]
    assert math.isclose(vals["C"], math.log(2), abs_tol=0.08)  # predictions are 0.01 / 0.99, not 0 / 1
    best, g = choose_probe(w, [D, A, B, C], 0)
    assert best is C


def test_cost_changes_the_choice():
    w = four()
    expensive_c = Probe(C.x, cost=3.0)
    best, _ = choose_probe(w, [D, A, expensive_c], 0)
    assert best is A


def test_value_of_information():
    pol = Policy()
    post = {"H3": 0.25, "H2": 0.25, "H1": 0.25, "H4": 0.25}
    p1_a = {"H3": 0.01, "H2": 0.01, "H1": 0.01, "H4": 0.99}
    p1_c = {"H3": 0.99, "H2": 0.01, "H1": 0.01, "H4": 0.99}
    p1_d = {"H3": 0.99, "H2": 0.99, "H1": 0.99, "H4": 0.99}
    # an uninformative probe is worth nothing
    assert abs(value_of_information(post, p1_d, pol.min_loss)) < 1e-9
    # myopic VOI of C is >= 0 but here 0: halving four causes does not yet change the best action (abstain) ...
    assert value_of_information(post, p1_c, pol.min_loss) >= -1e-12
    # ... while C followed by A resolves H3 vs H4 and is worth a lot (why the engine gates on EIG, not myopic VOI)
    assert sequence_value(post, [p1_c, p1_a], pol.min_loss) > 0.1
