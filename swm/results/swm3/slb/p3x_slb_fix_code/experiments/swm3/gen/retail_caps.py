"""experiments/swm3/gen/retail_caps.py LEDGER SHARDS: the caps of p3x_slb_gen_retail_l1_m1 from what remains of the task cap.

Estimates per run id at the banking_l1 ledger rates of p3x_slb_full_m1 / _m2 (USD): learning per serving task R1
0.000923, R2B 0.001317, R2BS 0.001135 (x 720 serving tasks); a test task 0.000638 (R0) + 0.000563 (R1) + 0.000420
(R2B) + 0.000305 (R2BS) (x 384 test tasks, split over SHARDS shards). remaining = 6.95 - ledger total of p3x_slb_gen_* (DeepSeek).
h = remaining / estimate. If h < 1.15 with four test arms, R0 is dropped from the retail TEST arms (it has no
stream and is in no criterion) and h is recomputed. Every cap = estimate x min(h, 2), rounded DOWN to a cent, so the
caps never add up to more than what remains. Prints JSON."""
import json
import math
import sys

TOTAL, N_SERV, N_TEST, SHARDS = 6.95, 720, 384, int(sys.argv[2])
LEARN = {"R1": 0.000923, "R2B": 0.001317, "R2BS": 0.001135}
TEST = {"R0": 0.000638, "R1": 0.000563, "R2B": 0.000420, "R2BS": 0.000305}
spent = 0.0
for line in open(sys.argv[1]):
    if "p3x_slb_gen_" not in line:
        continue
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if str(r.get("run_id", "")).startswith("p3x_slb_gen_") and r.get("provider") == "deepseek":
        spent += float(r.get("cost_usd", 0.0))
remaining = TOTAL - spent
arms = ["R0", "R1", "R2B", "R2BS"]


def est(arms_: list[str]) -> tuple[dict[str, float], float]:
    le = {a: N_SERV * LEARN[a] for a in LEARN}
    return le, N_TEST * sum(TEST[a] for a in arms_) / SHARDS


le, te = est(arms)
h = remaining / (sum(le.values()) + SHARDS * te)
if h < 1.15:
    arms = ["R1", "R2B", "R2BS"]
    le, te = est(arms)
    h = remaining / (sum(le.values()) + SHARDS * te)
f = min(h, 2.0)
down = lambda x: math.floor(x * 100) / 100  # noqa: E731
caps = {a: down(le[a] * f) for a in le}
print(json.dumps({"spent_before": round(spent, 4), "remaining": round(remaining, 4), "h": round(h, 4),
                  "shards": SHARDS, "test_arms": " ".join(arms), "learn_caps": ",".join(f"{a}:{c:.2f}" for a, c in caps.items()),
                  "test_cap_per_shard": f"{down(te * f):.2f}",
                  "estimate": {"learn": {a: round(v, 4) for a, v in le.items()}, "test_per_shard": round(te, 4)},
                  "caps_sum": round(sum(caps.values()) + SHARDS * down(te * f), 4)}, indent=1))
