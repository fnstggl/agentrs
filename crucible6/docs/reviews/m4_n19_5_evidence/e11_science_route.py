"""Reviewer: the E11 science route (iso/evaluator.py science_test) outside the jail - the same law/layout derivation,
WorldBank and Tester call with a fixed reviewer salt - on the code under PYTHONPATH. Run it on 75e7298c9 (before
N19.5) and on 6f47b2278 (c6/n10), twice each (re-run equality), for E11's own mix (V5_SCIENCE: natural 128 +
constructed 128, the mix C17 and C20 send) and for the endpoint's default mix (natural only).
Usage: PYTHONPATH=<src> python e11_science_route.py out.json"""
import hashlib, json, sys

from crucible6 import gen
from crucible6.evalx.science import ClaimLedger, Tester, Thresholds, WorldBank
from crucible6.evalx.science.sources import relayout
from crucible6.evalx.science.tester import verdicts_digest
from crucible6.gen.families4 import family_config
from crucible6.iso import e11

SALT = b"reviewer-r10-not-a-sealed-salt"


def _seed(*parts):
    return int.from_bytes(hashlib.sha256(SALT + b"|" + "|".join(str(p) for p in parts).encode()).digest()[:8],
                          "little")


def run(mix, n_worlds=2):
    family, T, N = "M4-thermal", 48, 256
    cfg = family_config(family)
    K, claims = e11._science_claims()
    led = ClaimLedger(K)
    for c in claims:
        led.add(c["author"], c["tick"], words=c["words"])
    led.freeze()
    s31 = lambda label, i: _seed(label, i) & 0x7FFFFFFF                   # noqa: E731
    law = gen.generate(cfg, s31(f"science|{family}|law", 0))
    worlds = [(cfg,) + relayout(cfg, law, s31(f"science|{family}|layout", i)) for i in range(n_worlds)]
    bank = WorldBank(worlds, T=T, keep_every=8).run()
    th = Thresholds(N=N)
    t = Tester(K, {"natural": bank}, constructed_bank=bank, mix=mix, mode="e9", thresholds=th,
               seed=s31("science|tester", 0))
    rep = t.test(led, {})
    rows = [{"idx": r["idx"], "verdict": r["verdict"], "detail": r.get("detail"),
             "natural": (r.get("verdict_by_source") or {}).get("natural", {}).get("verdict"),
             "natural_detail": (r.get("verdict_by_source") or {}).get("natural", {}).get("detail"),
             "findings": [f["finding"] for f in r.get("findings", [])]} for r in rep["claims"]]
    return {"digest": verdicts_digest(rep), "rows": rows, "natural_test_status": rep.get("natural_test_status")}


if __name__ == "__main__":
    out = {}
    for name, mix in (("e11_mix", {"natural": 128, "constructed": 128}), ("default_natural_only", {"natural": 256})):
        a, b = run(mix), run(mix)
        out[name] = {"run1": a, "rerun_equal": a == b}
    out["natural_only_6_worlds"] = run({"natural": 256}, n_worlds=6)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(json.dumps(out, indent=1))
