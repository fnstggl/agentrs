"""Reviewer: constructed-source verdicts and the mode-e9 pooled headline are unchanged by N19.5. Runs the same
ledgers through the Tester of the code under PYTHONPATH (run on 75e7298c9 and on 6f47b2278) and prints, per claim,
the constructed per-source rows (verdict, detail, score) and the e9 pooled headline (mixes with a constructed source).
Synthetic-free: a real M4-thermal law (reviewer seed 9_993_700), 6 relayouts, T 64.
Usage: PYTHONPATH=<src> python constructed_unchanged.py out.json"""
import inspect, json, sys

from crucible6 import gen
from crucible6.evalx.science import ClaimLedger, Tester, Thresholds, WorldBank, encode_words, make_claim
from crucible6.evalx.science import claim as cl
from crucible6.evalx.science.sources import relayout
from crucible6.gen.families4 import family_config
from crucible6.law import lang as L

CFG = family_config("M4-thermal")
K = CFG.chemistry.n_species
W, C, R = cl.word, (lambda v: cl.word(L.CONST, v)), (lambda j: cl.word(L.READ, j))
TRUE = [C(0), C(0), W(L.EQ)]
CLAIMS = [make_claim([C(0), R(3), W(L.LT)], [R(0)], 200, 400, 1, 700),
          make_claim(TRUE, [R(0)], cl.INT32_MIN, cl.INT32_MAX, 1, 1000),
          make_claim([C(0), R(3), W(L.LT)], [R(0)], 0, 50, 2, 300),
          make_claim([C(100), R(0), W(L.LT)], [R(0), cl.read0(0, K), W(L.SUB)], -1000, 0, 1, 900),
          make_claim([C(300), R(0), W(L.LT)], [R(0)], 100, 1 << 30, 1, 1000),
          make_claim(TRUE, [R(0)], 0, 150, 4, 512)]


def main():
    law = gen.generate(CFG, 9_993_700)
    bank = WorldBank([(CFG,) + relayout(CFG, law, 9_993_710 + j) for j in range(6)], T=64).run()
    shf = WorldBank([(CFG,) + relayout(CFG, law, 9_993_730 + j) for j in range(6)], T=64, name="shifted").run()
    led = ClaimLedger(K)
    for i, c in enumerate(CLAIMS):
        led.add("a", i + 1, words=encode_words(c))
    led.freeze()
    has_nl = "natural_layouts" in inspect.signature(Tester.__init__).parameters
    runs = {"e9": dict(banks={"natural": bank}, mix={"natural": 128, "constructed": 128}, mode="e9"),
            "e9_constructed_only": dict(banks={"natural": bank}, mix={"constructed": 256}, mode="e9"),
            "natural": dict(banks={"natural": bank}, mix={"natural": 128, "constructed": 128}, mode="natural"),
            "learning": dict(banks={"natural": bank, "shifted": shf}, mix={"natural": 96, "constructed": 64,
                                                                           "shifted": 96}, mode="learning")}
    out = {}
    for name, kw in runs.items():
        extra = {"natural_layouts": 6} if (has_nl and kw["mode"] == "learning") else {}
        t = Tester(K, kw["banks"], constructed_bank=bank, mix=kw["mix"], mode=kw["mode"], thresholds=Thresholds(N=256),
                   seed=77, **extra)
        rep = t.test(led, {})
        rows = []
        for r in rep["claims"]:
            c = (r.get("verdict_by_source") or {}).get("constructed")
            row = {"idx": r["idx"], "constructed": None if c is None else
                   {"verdict": c["verdict"], "detail": c.get("detail"), "score": c.get("score")},
                   "constructed_report": r.get("constructed_report")}
            if kw["mode"] == "e9":
                row["headline"] = {"verdict": r["verdict"], "detail": r.get("detail"), "score": r.get("score"),
                                   "bh_p": r.get("bh_p")}
            row["natural"] = (r.get("verdict_by_source") or {}).get("natural", {}).get("verdict")
            row["natural_detail"] = (r.get("verdict_by_source") or {}).get("natural", {}).get("detail")
            rows.append(row)
        out[name] = rows
    json.dump(out, open(sys.argv[1], "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
