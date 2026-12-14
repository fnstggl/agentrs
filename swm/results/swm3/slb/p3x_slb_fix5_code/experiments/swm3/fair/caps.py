"""experiments/swm3/fair/caps.py LEDGER -> JSON on stdout: the caps of stream s2 from what stream s1 cost.

The pre-registered rule (results/swm3/slb/p3x_slb_fair_PREREG.md, "Budget"): remaining = 3.97 - ledger total of
p3x_slb_fair_*; test reserve = 1.25 x s1's test spend (split over 2 shards, scaled by the number of s2 arms / 4);
learning pool = remaining - reserve. If pool >= 1.03 x s1's learning total, every arm gets pool x (its s1 cost / s1
learning total). Otherwise arms are funded in the order R1B, R2B, R2BS, R1BS at 1.06 x their s1 cost while the pool
(recomputed with the smaller test reserve) lasts; an arm that cannot get at least 1.0 x its s1 cost is not started.
"""
import json
import sys

ORDER = ("R1B", "R2B", "R2BS", "R1BS")
TOTAL = 3.97


def main() -> int:
    spent, learn, test = 0.0, {a: 0.0 for a in ORDER}, 0.0
    for line in open(sys.argv[1]):
        if "p3x_slb_fair_" not in line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        rid = str(r.get("run_id", ""))
        if not rid.startswith("p3x_slb_fair_"):
            continue
        c = float(r.get("cost_usd", 0.0))
        spent += c
        for a in ORDER:
            if rid == f"p3x_slb_fair_s1_{a}_r1_learn":
                learn[a] += c
        if rid.startswith("p3x_slb_fair_s1_test_s"):
            test += c
    if min(learn.values()) <= 0 or test <= 0:
        print("caps.py: stream s1 is not in the ledger", file=sys.stderr)
        return 1
    remaining, lt = TOTAL - spent, sum(learn.values())
    reserve = 1.25 * test
    pool = remaining - reserve
    if pool >= 1.03 * lt:
        arms = list(ORDER)
        caps = {a: pool * learn[a] / lt for a in arms}
    else:
        arms, caps = [], {}
        for a in ORDER:
            k = len(arms) + 1
            need = sum(caps.values()) + 1.25 * test * k / 4
            room = remaining - need
            if room >= 1.0 * learn[a]:
                caps[a] = min(1.06 * learn[a], room)
                arms.append(a)
            else:
                break
        reserve = 1.25 * test * len(arms) / 4
    out = {"spent_before": round(spent, 4), "remaining": round(remaining, 4), "s1_learn": {a: round(v, 4) for a, v in learn.items()},
           "s1_test": round(test, 4), "arms": " ".join(a for a in ("R1B", "R2B", "R1BS", "R2BS") if a in arms),
           "learn_caps": ",".join(f"{a}:{int(caps[a] * 10000) / 10000:.4f}" for a in arms),
           "test_cap_per_shard": int(reserve / 2 * 10000) / 10000 if arms else 0.0}
    print(json.dumps(out))
    return 0 if arms else 1


if __name__ == "__main__":
    raise SystemExit(main())
