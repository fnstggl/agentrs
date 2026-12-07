"""Reviewer: does an INCONCLUSIVE natural verdict raise a "source-disagreement" finding (tester.py: findings over
every non-UNTESTABLE per-source verdict)? Same law, banks and claims as constructed_unchanged.py, mode natural with a
constructed source, c6/n10 code. Usage: python findings_inconclusive.py out.json"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import constructed_unchanged as CU                                    # noqa: E402
from crucible6 import gen                                             # noqa: E402
from crucible6.evalx.science import ClaimLedger, Tester, Thresholds, WorldBank, encode_words  # noqa: E402
from crucible6.evalx.science.sources import relayout                  # noqa: E402

law = gen.generate(CU.CFG, 9_993_700)
bank = WorldBank([(CU.CFG,) + relayout(CU.CFG, law, 9_993_710 + j) for j in range(6)], T=64).run()
led = ClaimLedger(CU.K)
for i, c in enumerate(CU.CLAIMS):
    led.add("a", i + 1, words=encode_words(c))
led.freeze()
rep = Tester(CU.K, {"natural": bank}, constructed_bank=bank, mix={"natural": 128, "constructed": 128}, mode="natural",
             thresholds=Thresholds(N=256), seed=77).test(led, {})
rows = [{"idx": r["idx"], "verdict": r["verdict"], "detail": r.get("detail"),
         "by_source": {s: [v["verdict"], v.get("detail")] for s, v in (r.get("verdict_by_source") or {}).items()},
         "findings": r.get("findings")} for r in rep["claims"]]
out = {"rows": rows, "learner_findings": rep["learners"]["a"]["findings"],
       "learner_verdicts": rep["learners"]["a"]["verdicts"], "learner_reliability_ece": rep["learners"]["a"]
       ["reliability"]["ece"], "learner_reliability_cases": rep["learners"]["a"]["reliability"]["cases"]}
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
