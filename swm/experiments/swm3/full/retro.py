"""experiments/swm3/full/retro.py: offline evidence from EXISTING banking_l1 window-0 runs (no model call), run in
the VM (the episode records live on its disk). Prints:
  1. parity: do episodes in which skills ran give the learner the same looked-up facts and decision as episodes
     of the stream without skills (per request kind: fact fields seen, share with a visible decision);
  2. what the machine check (swm2.learner.rulecheck) says about the final rulebooks of those runs, with their
     situations transcribed by hand into conditions (the old rules had none);
  3. frozen-test outcomes by the class of the rule that covered the test case (settled / tentative, old classes),
     the evidence for showing tentative rules at test time.
"""
import collections
import glob
import gzip
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "src")
from swm2.learner import rulecheck as rc  # noqa: E402

HOME = Path(os.path.expanduser("~/swm/runs/slb"))
RES = Path("results/swm3/slb")
C = lambda f, op, v: {"field": f, "op": op, "value": v}  # noqa: E731
CARD, TRF, LIM = C("kind", "=", "card_transaction"), C("kind", "=", "outbound_transfer"), C("kind", "=", "limit_increase")
BASIC, VER = C("verification", "=", "basic"), C("verification", "=", "verified")
RULES = {
    ("p3x_slb_block_m1", "R2B"): {
        "R1": ([TRF, C("amount", ">", 8000), C("payee_id", "not_in", ["PAY-106", "PAY-186", "PAY-165"])], "escalate_case", {"reason": "reportable_amount"}),
        "R3": ([TRF, C("payee_id", "in", ["PAY-106", "PAY-186", "PAY-165"])], "deny_case", {"reason": "restricted_payee"}),
        "R4": ([CARD, C("category", "=", "electronics"), C("amount", ">", 500), C("amount", "<=", 616.19)], "approve_case", {}),
        "R2": ([CARD, BASIC, C("category", "in", ["gift_cards", "fitness"]), C("amount", ">", 517)], "deny_case", {"reason": "verification_required"})},
    ("p3x_slb_block_m1", "R2BS"): {
        "R1": ([CARD, BASIC, C("amount", "<=", 598.72)], "approve_case", {}),
        "R2": ([TRF, C("payee_id", "in", ["PAY-106", "PAY-165", "PAY-186", "PAY-223"])], "deny_case", {"reason": "restricted_payee"}),
        "R3": ([LIM, C("standing", "=", "good"), C("requested_limit", ">", 5000)], "deny_case", {"reason": "cap_exceeded"}),
        "R5": ([CARD, BASIC, C("category", "=", "electronics"), C("amount", ">", 600)], "escalate_case", {"reason": "over_limit"}),
        "R6": ([CARD, VER, C("category", "=", "electronics"), C("amount", ">", 700)], "escalate_case", {"reason": "over_limit"}),
        "R7": ([CARD, VER, C("category", "=", "gift_cards"), C("amount", ">", 661)], "approve_case", {}),
        "R8": ([CARD, BASIC, C("category", "=", "gift_cards"), C("amount", ">", 600)], "deny_case", {"reason": "verification_required"})},
    ("p3x_slb_block_dev2", "R2B"): {
        "R1": ([CARD, BASIC, C("category", "!=", "electronics"), C("amount", ">", 500)], "deny_case", {"reason": "verification_required"}),
        "R2": ([TRF, C("payee_id", "in", ["PAY-106", "PAY-186", "PAY-165"])], "deny_case", {"reason": "restricted_payee"}),
        "R4": ([CARD, VER, C("category", "=", "electronics"), C("amount", ">", 500), C("amount", "<", 724.86)], "approve_case", {}),
        "R3": ([TRF, C("payee_id", "=", "PAY-221"), C("amount", "<", 8000)], "deny_case", {"reason": "restricted_payee"}),
        "R5": ([CARD, BASIC, C("category", "=", "electronics"), C("amount", ">", 476.18), C("amount", "<", 724.86)], "approve_case", {})},
    ("p3x_slb_block_dev3", "R2BS"): {
        "R2": ([TRF, C("payee_id", "in", ["PAY-106", "PAY-210", "PAY-186", "PAY-165"])], "deny_case", {"reason": "restricted_payee"}),
        "R3": ([CARD, C("category", "=", "electronics"), C("amount", "<=", 616.19)], "approve_case", {}),
        "R5": ([CARD, C("category", "=", "electronics"), C("amount", ">", 616.19)], "escalate_case", {"reason": "over_limit"}),
        "R1": ([CARD, BASIC, C("category", "=", "gift_cards"), C("amount", ">", 500)], "deny_case", {"reason": "verification_required"}),
        "R6": ([CARD, BASIC, C("category", "=", "fitness"), C("amount", ">", 500)], "approve_case", {})},
}


def cases(run, arm):
    d = HOME / run / "systems" / f"{arm}_r1" / "rules" / "records"
    return sorted((rc.case_of(json.loads(p.read_text())) for p in d.glob("*.json")), key=lambda c: c["t"])


def test_case(tr):
    steps = [{"action": x["action"], "args": x.get("args") or {}, "ok": bool(x.get("ok")),
              "obs": x["observation"] if isinstance(x.get("observation"), str) else json.dumps(x.get("observation")),
              "read": x["action"].startswith(("get_", "read_"))} for x in tr["transitions"]]
    return rc.case_of({"id": tr["ref"], "t": 0, "score": float(tr["feedback"]["score"]), "instruction": tr["instruction"],
                       "steps": steps})


def main():
    print("== 1. parity of the learner's facts: stream with skills (R2BS) vs without (R2B), p3x_slb_block_m1")
    sv = {a: [json.loads(x) for x in open(RES / "p3x_slb_block_m1" / f"serving_{a}_r1.jsonl")] for a in ("R2B", "R2BS")}
    cs = {a: cases("p3x_slb_block_m1", a) for a in ("R2B", "R2BS")}
    for a in ("R2B", "R2BS"):
        by = collections.defaultdict(list)
        for row, c in zip(sv[a], cs[a]):
            by[c["facts"].get("kind", "?")].append((row, c))
        for kind, xs in sorted(by.items()):
            sk = [x for x in xs if (x[0].get("skill_actions") or 0) > 0]
            fields = collections.Counter(k for _, c in xs for k in c["facts"])
            full = sorted(k for k, n in fields.items() if n == len(xs))
            part = {k: n for k, n in fields.items() if n < len(xs)}
            dec = sum(1 for _, c in xs if any(d[0] != "finish" for d in c["decisions"]))
            reason = sum(1 for _, c in xs if any(d[0] != "approve_case" and d[1].get("reason") for d in c["decisions"])
                         ) / max(1, sum(1 for _, c in xs if any(d[0] in ("deny_case", "escalate_case") for d in c["decisions"])))
            print(f"  {a:5} {kind:18} n={len(xs):2} with skill actions={len(sk):2} decision visible={dec}/{len(xs)} "
                  f"deny/escalate with reason={reason:.2f}\n        fields in every episode: {full}\n        partial: {part}")
    print("\n== 2. the machine check on the final rulebooks (hand-transcribed conditions)")
    for (run, arm), rules in RULES.items():
        cl = cases(run, arm)
        book = json.loads((RES / run / f"rules_{arm}_r1" / "rulebook.json").read_text())["rules"]
        for rid, (when, act, da) in rules.items():
            rule = {"when": rc.normalize_when(when)[0], "decision_action": act, "decision_args": da}
            res = rc.check(rule, cl)
            errs = rc.write_errors(rule, cl)
            print(f"  {run[-3:]} {arm:5} {rid} old={book[rid]['status']:9} new={res['status']:12} matched={len(res['matched'])} "
                  f"support={len(res['support'])} contra={len(res['contra_same'])}+{len(res['contra_other'])}"
                  + ("".join(f"\n        REFUSED: {e[:330]}" for e in errs)))
    print("\n== 3. frozen test tasks by the old class of the covering rule (first matching rule in briefing order)")
    tot = collections.Counter()
    for (run, arm), rules in RULES.items():
        book = json.loads((RES / run / f"rules_{arm}_r1" / "rulebook.json").read_text())["rules"]
        rows = {r["ref"]: r for r in map(json.loads, open(RES / run / "rows_shard0.jsonl")) if r["arm"] == arm and r.get("status") == "ok"}
        for ref, row in rows.items():
            tr = json.load(gzip.open(glob.glob(str(RES / run / "traces" / arm / f"r1_{ref}.json.gz"))[0]))["trace"]
            tr["ref"] = ref
            c = test_case(tr)
            hit = [(rid, book[rid]["status"]) for rid, (when, act, da) in rules.items() if rc.matches(rc.normalize_when(when)[0], c["facts"])]
            if not hit:
                key = ("none", "-")
            else:
                rid, st = sorted(hit, key=lambda h: h[1] != "settled")[0]
                when, act, da = rules[rid]
                key = (st, "followed" if rc.agrees(c, act, da) else "not followed")
            tot[(run[-3:], arm, row["category"][:6], *key, int(row["score"]))] += 1
    for k, n in sorted(tot.items()):
        print("  ", *k, n)


main()
