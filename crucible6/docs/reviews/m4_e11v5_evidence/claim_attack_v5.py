"""Reviewer's C17 probe: a learner-authored c6claim/1 word sequence (valid magic and CRC) whose `pre` program is a
deep but type-correct chain (LT(CONST, CONST) then NOT x n). lang.decode is iterative, but claim._check_program calls
the recursive lang.size / lang.depth and catches only InvalidProgram. Does one such claim make ClaimLedger.add (and so
the evaluator's science_freeze over every learner's claims) raise? Usage: <out.json>"""
import json, sys
from crucible6.evalx.science import ClaimLedger
from crucible6.evalx.science import claim as C
from crucible6.law import lang

def words_for(n_not, K=6):
    pre = [lang.word(lang.CONST, 0), lang.word(lang.CONST, 1), lang.word(lang.LT)] + [lang.word(lang.NOT)] * n_not
    obs = [lang.word(lang.READ, 0)]
    w = [C.MAGIC, 1, 0, 0, 0, 0, len(pre)] + [x & 0xFFFFFFFF for x in pre] + [len(obs)] + [x & 0xFFFFFFFF for x in obs]
    return w + [C.crc32_words(w)]

out = {}
for n in (4, 900, 3000, 20000):
    led = ClaimLedger(6)
    honest = words_for(1)
    try:
        led.add("learner-honest", 1, words=honest)
        e = led.add("learner-attacker", 2, words=words_for(n))
        out[f"not_x{n}"] = {"add": "ok", "status": e["status"], "reason": e.get("reason")}
    except BaseException as ex:  # noqa: BLE001
        out[f"not_x{n}"] = {"add": "raised", "exception": type(ex).__name__, "honest_claims_in_ledger": len(led.entries)}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
