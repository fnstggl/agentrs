"""The table of relate-confirm by rule."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import read as RD                                                                            # noqa: E402


def made(**change):
    I = lambda m, h=.005: {"bootstrap": [m, m - h, m + h], "t": [m, m - 1.5 * h, m + 1.5 * h]}
    out = {}
    for k in ("tables", "mech", "newmech"):
        c = {f"lead of learned at 32 over {t}": I(.03 if t == "the mixture" else .02) for t in ("the mixture", "mixture with fitted scales")}
        c |= {f"extra progress of learned 8 to 32 over {t}": I(-.05 if k == "tables" else .04) for t in ("the mixture", "mixture with fitted scales", "the fixed network")}
        c |= {"descent over none, active32": I(.05), "learned over descent, active32": I(.005), "learned over descent, restart32 long": I(.03), "learned over descent, restart128": I(.03), "harm by a donor's messages, learned": I(.09)}
        out[k] = {"claims": c}
    for (k, c), v in change.get("at", {}).items():
        out[k]["claims"][c] = v
    return out


def test_all_hold():
    o = RD.registered(made())
    assert len(o) == 7 and {v["verdict"] for v in o.values()} == {"SUPPORTED"}
    assert list(o["R1 lead at 32 rows over the stronger rival"]["parts"]) == [f"{k}, mixture with fitted scales" for k in ("tables", "mech", "newmech")]


def test_one_interval_is_not_enough_and_failures_show():
    c = "lead of learned at 32 over mixture with fitted scales"
    o = RD.registered(made(at={("newmech", c): {"bootstrap": [.02, .001, .04], "t": [.02, -.01, .05]}, ("mech", "extra progress of learned 8 to 32 over mixture with fitted scales"): {"bootstrap": [-.02, -.03, -.01], "t": [-.02, -.04, -.001]},
                               ("mech", "descent over none, active32"): {"bootstrap": [.004, .002, .006], "t": [.004, .001, .007]}}))
    v = {k[:3].strip(): x["verdict"] for k, x in o.items()}
    assert v["R1"] == "INCONCLUSIVE" and v["R2"] == "UNSUPPORTED" and v["R4"] == "UNSUPPORTED" and v["R3"] == "SUPPORTED"
