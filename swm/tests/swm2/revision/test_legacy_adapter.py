"""The adapter to the existing SWM diagnosis calls the REAL ``consolidation.model.diagnose`` and reproduces its
decisions on hand-built cases (including its known weakness: one rare deterministic exception is dismissed as an
unreliable observation)."""
from swm2.consolidation.evidence import EvidenceStore
from swm2.consolidation.model import Claim, ConsolidationConfig, diagnose, evaluate
from swm2.knowledge.schema import Scope
from swm2.revision.evidence import Schema
from swm2.revision.hypotheses import Threshold
from swm2.revision.legacy import build_store, legacy_decide

SCHEMA = Schema(numeric={"amount": (0.0, 1000.0), "score": (300.0, 850.0)},
                categorical={"region": ("n", "s", "e", "w"), "channel": ("web", "branch", "phone"),
                             "flag": ("0", "1")}, sources=("s0", "s1", "s2"))
RULE = Threshold("amount", 500, 1, widths=(5.0,))
REG, CH, SRC = ("n", "s", "e", "w"), ("web", "branch", "phone"), ("s0", "s1", "s2")


def base_cases(n=80):
    out = []
    for t in range(n):
        amount = 20.0 + (t * 37) % 960
        x = {"amount": amount, "score": 600.0, "region": REG[t % 4], "channel": CH[t % 3], "flag": "0"}
        out.append([t, x, 1 if amount < 500 else 0, SRC[t % 3]])
    return out


def direct(cases, outcome="approve", side="below"):
    """The same question asked of the real function without the adapter."""
    recs = []
    for t, x, y, src in cases:
        f = {"amount_bin": str(min(9, int(x["amount"] / 100))), "score_bin": str(min(9, int((x["score"] - 300) / 55))),
             "region": x["region"], "channel": x["channel"], "flag": x["flag"], "src": src,
             "side": "below" if x["amount"] < 500 else "above"}
        recs.append({"id": f"ep{t:05d}", "t": t, "scope": "loan", "learn": True, "features": f,
                     "steps": [{"key": "decide", "outcome": "approve" if y == 1 else "reject"}]})
    E = EvidenceStore.from_records(recs)
    claim, scope = Claim("decide", outcome, explicit=True), Scope(where={"side": [side]})
    ev = evaluate(E, claim, scope)
    return diagnose(E, claim, scope, ev, ConsolidationConfig())


def adapter(cases):
    store = build_store([tuple(c) for c in cases], SCHEMA, RULE)
    return legacy_decide(store, RULE)


def test_consistent():
    cases = base_cases()
    d, info = adapter(cases)
    assert d.kind == "consistent" == direct(cases).kind


def test_single_rare_exception_is_dismissed_as_unreliable():
    cases = base_cases()
    below = [c for c in cases if c[1]["amount"] < 500]
    below[10][1]["flag"], below[10][2] = "1", 0  # one flagged low-amount case rejected (a real exception)
    d, info = adapter(cases)
    assert d.kind == "unreliable_observation" == direct(cases).kind
    assert info["branch"] == "approve"


def test_repeated_flag_exception_is_a_missing_condition():
    cases = base_cases()
    below = [c for c in cases if c[1]["amount"] < 500]
    for k in (5, 15, 25):
        below[k][1]["flag"], below[k][2] = "1", 0
    d, _ = adapter(cases)
    dd = direct(cases)
    assert d.kind == "missing_condition" == dd.kind
    assert d.feature == "flag" == dd.feature and d.values == ["1"] == dd.values


def test_two_unrelated_contradictions_are_unreliable_observations():
    cases = base_cases()
    below = [c for c in cases if c[1]["amount"] < 500]
    below[3][2] = 0
    below[22][2] = 0
    d, _ = adapter(cases)
    assert d.kind == "unreliable_observation" == direct(cases).kind


def test_change_point():
    cases = base_cases(120)
    for c in cases:
        if c[0] >= 60 and c[1]["amount"] < 500:
            c[2] = 0  # from t = 60 every low-amount case is rejected
    d, _ = adapter(cases)
    dd = direct(cases)
    assert d.kind == "environment_changed" == dd.kind
    assert d.t_change == dd.t_change and 55 <= d.t_change <= 65
