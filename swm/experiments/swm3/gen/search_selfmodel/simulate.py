"""(a)+(b) Offline simulation of acquisition and allocation policies from the logged Haiku proposals.

Each simulated call is a logged proposal of the SAME family, resampled from the pool of its (round, examples-held)
cell; the learner logic (live members, agreement, lone waits, split buys, wrong answers as constraints, fallback) is a
re-implementation of EnsembleCarcLearner.act (no transfer, no escalation). Calls within a conversation are drawn
independently given the round (no within-conversation persistence) -- checked by calibrating the CURRENT policy
against the observed solve rate and charge.

Scenarios for the unobserved cell (a reply written while seeing >= 3 examples in rounds 1-2):
  S0 verification only: the reply is a logged round-r reply written with 2 examples, judged on all held examples.
  S1 induction as in repairs: the reply is drawn from the family's logged round-3 replies written with 3 examples.
Uncertainty: two-level bootstrap (families, then instances within family to rebuild the pools).
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, __import__("os").path.dirname(__file__))
from common_sm import WORK, load  # noqa: E402

K, MIN_AGREE, MAX_CALLS, MAX_BUY, ATTEMPT_CAP, MAX_COST = 5, 3, 20, 5, 8, 16


def rows():
    P = load()
    extra = {(o["run"], o["step"], o["idx"]): o for o in
             (json.loads(x) for x in (WORK / "analysis" / "pe_all.jsonl").read_text().splitlines())}
    for p in P:
        e = extra.get((p["run"], p["step"], p["idx"]))
        p["pe_all"] = e["pe_all"] if e else p["pair_exact"][:5]
        p["cap"] = min(p["n_pairs_known"], MAX_BUY)
    return P


def pclass(row, n):
    if row is None or not row.get("has_prog"):
        return "zero"
    return "part" if sum(row["pe_all"][:n]) >= 1 else "zero"


class Pools:
    def __init__(self, calls, scenario, markov=False):
        self.sc, self.markov = scenario, markov
        self.cell = defaultdict(list)
        self.mcell = defaultdict(list)
        by = defaultdict(dict)
        for p in calls:
            by[(p["run"], p["step"])][p["idx"]] = p
        for p in calls:
            self.cell[(p["round"], min(p["n_held"], 3))].append(p)
            if p["parent"] is not None and p["parent"] in by[(p["run"], p["step"])]:
                q = by[(p["run"], p["step"])][p["parent"]]
                self.mcell[(p["round"], min(p["n_held"], 3), pclass(q, p["n_held"]))].append(p)
        self.any2 = [p for p in calls if p["n_held"] == 2]
        self.all = calls
        self.seeded = [p for p in calls if p["round"] == 1 and p["old_prog"] and p["n_held"] >= 3]
        self.seeded_global = []
        self.seed_mode = "E0"

    def draw_seeded(self, rng, n):
        """A fresh conversation seeded with a program that reproduced the old examples, at n >= 3 examples.
        E0: like a post-purchase repair of a partially passing program in this family (no seeding benefit);
        E1: this family's own logged seeded restarts (back-off E0); E2: E1, back-off to all families' restarts."""
        L = None
        if self.seed_mode in ("E1", "E2"):
            L = self.seeded or (self.seeded_global if self.seed_mode == "E2" else None)
        if not L:
            L = self.mcell.get((3, 3, "part")) or self.mcell.get((4, 3, "part")) or self.cell.get((3, 3)) \
                or self.cell.get((4, 3))
        if not L:
            return self.draw(rng, 3, n)
        return L[rng.randrange(len(L))]

    def draw(self, rng, r, n, parent=None):
        if self.markov and r >= 2 and parent is not None:
            key = (r if n <= 2 else max(r, 3) if self.sc == "S1" else r, min(n, 3), pclass(parent, n))
            L = self.mcell.get(key)
            if L and (n <= 2 or r >= 3 or self.sc == "S1"):
                return L[rng.randrange(len(L))]
        if n <= 2:
            L = self.cell.get((r, 2)) or self.any2 or self.all
        elif r >= 3 or self.sc == "S1":
            L = self.cell.get((max(r, 3), 3)) or self.cell.get((3, 3)) or self.cell.get((4, 3)) \
                or self.cell.get((r, 2)) or self.any2 or self.all
        else:   # S0, rounds 1-2 with >= 3 examples: a 2-example reply judged on all held examples
            L = self.cell.get((r, 2)) or self.any2 or self.all
        return L[rng.randrange(len(L))]


def ok(m, n, wrong):
    return m["test_out_key"] is not None and all(m["pe_all"][:n]) and len(m["pe_all"]) >= n \
        and m["test_out_key"] not in wrong


def simulate(pools, cap, rng, policy):
    """-> (solved, charge, calls, bought, wrong)."""
    first = policy.get("first", 2)
    dry_buy = policy.get("dry_buy", 2)
    rounds_max = policy.get("rounds", 4)
    k = policy.get("k", K)
    n = 0
    bought = wrong_n = calls = 0
    W = set()
    slots = [None] * k
    extra = []
    lone_waves = dry_waves = 0
    buy_due = False
    submits = 0
    fb_i = 0
    seed_pending = False

    def buy():
        nonlocal n, bought
        n += 1
        bought += 1

    while True:
        live = [m for m in slots if m is not None and ok(m["row"], n, W)]
        can_buy = n < cap and bought < MAX_BUY
        calls_left = MAX_CALLS - calls
        if buy_due:
            buy_due = False
            if can_buy and (calls_left > 0 or len(live) > 1):
                buy(); continue
        if not live and n < first and can_buy:
            buy(); continue
        groups = Counter(m["row"]["test_out_key"] for m in live)
        pick = None
        if live and policy.get("ef") and can_buy:
            top = groups.most_common(1)[0][0]
            seed = next(m for m in live if m["row"]["test_out_key"] == top)
            seed_pending = True
            buy(); continue
        if live and policy.get("ef") and policy.get("ef_cap", "now") == "now":
            top = groups.most_common(1)[0][0]
            pick = next(m for m in live if m["row"]["test_out_key"] == top)
        elif live:
            top = groups.most_common(1)[0][0]
            pick = next(m for m in live if m["row"]["test_out_key"] == top)
            if len(groups) == 1 and (len(live) >= MIN_AGREE or calls_left <= 0 or lone_waves >= 2):
                pass
            elif len(groups) > 1:
                if can_buy and policy.get("split", "buy") == "buy":
                    buy(); continue
            else:
                pick = None
            if pick is not None and policy.get("no_submit_below") and n < min(cap, policy["no_submit_below"]) \
                    and can_buy:
                buy(); continue
        if pick is not None:
            submits += 1
            if pick["row"]["right_output"]:
                return True, bought + wrong_n, calls, bought, wrong_n
            wrong_n += 1
            W.add(pick["row"]["test_out_key"])
            if submits >= ATTEMPT_CAP:
                return False, MAX_COST, calls, bought, wrong_n
            buy_due = True
            continue
        if calls_left > 0:
            lone_waves += 1 if live else 0
            budget = min(calls_left, k)
            jobs = 0
            for i in range(k):
                if jobs >= budget:
                    break
                m = slots[i]
                if m is not None and ok(m["row"], n, W):
                    continue
                if policy.get("ef") and seed_pending and n >= 3:
                    row = pools.draw_seeded(rng, n)
                    if m is not None:
                        extra.append(m)
                    slots[i] = {"row": row, "rounds": 1, "seeded": True}
                    calls += row["n_calls"]
                    jobs += 1
                    continue
                if policy.get("ef") and m is not None and not m["row"].get("has_prog"):
                    r = 1                                   # abstained conversations are restarted
                elif m is not None and m["rounds"] < rounds_max and not (
                        policy.get("restart_zero") and pclass(m["row"], n) == "zero"):
                    r = m["rounds"] + 1
                else:
                    r = 1
                if m is not None and m.get("seeded") and r >= 2:
                    row = pools.draw(rng, min(r + 2, 4), max(n, 3), m["row"])
                else:
                    row = pools.draw(rng, r, n, m["row"] if (m is not None and r >= 2) else None)
                if m is not None:
                    extra.append(m)
                slots[i] = {"row": row, "rounds": r}
                calls += row["n_calls"]
                jobs += 1
            seed_pending = False
            if not any(m is not None and ok(m["row"], n, W) for m in slots):
                dry_waves += 1
                if dry_waves >= dry_buy:
                    buy_due, dry_waves = True, 0
            else:
                dry_waves = 0
            continue
        pool = [m for m in [s for s in slots if s] + extra if m["row"]["test_out_key"] is not None]
        if policy.get("fallback") == "vote":      # distinct outputs ranked by how many programs give them (x passed+1)
            score = Counter()
            for m in pool:
                score[m["row"]["test_out_key"]] += 1 + sum(m["row"]["pe_all"][:n])
            pool.sort(key=lambda m: (-score[m["row"]["test_out_key"]], -sum(m["row"]["pe_all"][:n])))
            ranked = pool
        else:
            ranked = sorted(pool, key=lambda m: -sum(m["row"]["pe_all"][:n]))
        while fb_i < len(ranked):
            m = ranked[fb_i]; fb_i += 1
            if m["row"]["test_out_key"] not in W:
                submits += 1
                if m["row"]["right_output"]:
                    return True, bought + wrong_n, calls, bought, wrong_n
                wrong_n += 1
                W.add(m["row"]["test_out_key"])
                if submits >= ATTEMPT_CAP:
                    return False, MAX_COST, calls, bought, wrong_n
                break
        else:
            return False, MAX_COST, calls, bought, wrong_n


POLICIES = {
    "P0 current (2 first, 3rd after 2 dry waves)": {},
    "P1 buy 3 before first wave": {"first": 3},
    "P1b buy all (<=5) before first wave": {"first": 5},
    "P2 3rd after 1 dry wave": {"dry_buy": 1},
    "P3 never submit with 2 when more exist": {"no_submit_below": 3},
    "P1+P2": {"first": 3, "dry_buy": 1},
    "A1 restarts only (1 round)": {"rounds": 1},
    "A2 2 rounds then restart": {"rounds": 2},
    "A3 10 slots x 2 rounds": {"k": 10, "rounds": 2},
    "A4 20 slots x 1 round": {"k": 20, "rounds": 1},
    "A5 3 rounds then restart": {"rounds": 3},
    "F1 fallback ranked by output vote": {"fallback": "vote"},
    "A6 restart a slot whose program passed 0 examples": {"restart_zero": True},
    "A6+P1": {"restart_zero": True, "first": 3},
    "EF EvidenceFirst (buy at once; seeded restarts; submit at cap)": {"ef": True},
    "EF-b EvidenceFirst, current submission rule at cap": {"ef": True, "ef_cap": "current"},
}


def run(scenario, reps=60, sims=40, seed=0, arms=None, markov=False, seed_mode="E0", only=None):
    P = rows()
    if arms:
        P = [p for p in P if p["arm"] in arms]
    byfam = defaultdict(lambda: defaultdict(list))
    for p in P:
        byfam[p["fam"]][(p["run"], p["step"])].append(p)
    fams = sorted(byfam)
    cap = {f: max(p["cap"] for i in byfam[f].values() for p in i) for f in fams}
    rng = random.Random(seed)
    # res[policy][fam][rep] = (solve rate, mean charge, mean calls, bought, wrong)
    pols = {k: v for k, v in POLICIES.items() if only is None or k in only}
    res = {name: {f: [] for f in fams} for name in pols}
    glob = [p for p in P if p["round"] == 1 and p["old_prog"] and p["n_held"] >= 3]
    for f in fams:
        insts = list(byfam[f].values())
        for rep in range(reps):
            pick = insts if rep == 0 else [insts[rng.randrange(len(insts))] for _ in insts]
            pools = Pools([p for i in pick for p in i], scenario, markov)
            pools.seed_mode, pools.seeded_global = seed_mode, glob
            for name, pol in pols.items():
                r2 = random.Random(hash((seed, f, rep)) & 0xffffffff)   # common random numbers across policies
                out = [simulate(pools, cap[f], r2, pol) for _ in range(sims)]
                res[name][f].append(tuple(sum(o[j] for o in out) / sims for j in range(5)))
    return fams, res, byfam


def observed(byfam):
    s, c = [], []
    for f, insts in sorted(byfam.items()):
        ss = [i[0]["solved"] for i in insts.values()]
        s.append(sum(ss) / len(ss))
    return sum(s) / len(s)


def summarise(fams, res, B=2000, seed=1):
    rng = random.Random(seed)
    base = "P0 current (2 first, 3rd after 2 dry waves)"
    out = {}
    for name in res:
        pt = [sum(res[name][f][0][j] for f in fams) / len(fams) for j in range(5)]
        ds, dc = [], []
        for _ in range(B):
            sf = [fams[rng.randrange(len(fams))] for _ in fams]
            reps = [rng.randrange(len(res[name][f])) for f in sf]
            ds.append(sum(res[name][f][r][0] - res[base][f][r][0] for f, r in zip(sf, reps)) / len(sf))
            dc.append(sum(res[name][f][r][1] - res[base][f][r][1] for f, r in zip(sf, reps)) / len(sf))
        ds.sort(); dc.sort()
        lo, hi = int(0.025 * B), int(0.975 * B) - 1
        dsolve = pt[0] - sum(res[base][f][0][0] for f in fams) / len(fams)
        dcharge = pt[1] - sum(res[base][f][0][1] for f in fams) / len(fams)
        up = sum(res[name][f][0][0] > res[base][f][0][0] + 1e-9 for f in fams)
        dn = sum(res[name][f][0][0] < res[base][f][0][0] - 1e-9 for f in fams)
        out[name] = {"solve": round(pt[0], 4), "charge": round(pt[1], 3), "calls": round(pt[2], 2),
                     "bought": round(pt[3], 2), "wrong": round(pt[4], 2),
                     "d_solve": round(dsolve, 4), "d_solve_ci": [round(ds[lo], 4), round(ds[hi], 4)],
                     "d_charge": round(dcharge, 3), "d_charge_ci": [round(dc[lo], 3), round(dc[hi], 3)],
                     "fam_up": up, "fam_down": dn}
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--sims", type=int, default=40)
    ap.add_argument("--arms", default="")
    ap.add_argument("--markov", action="store_true")
    a = ap.parse_args()
    arms = tuple(a.arms.split(",")) if a.arms else None
    allout = {}
    for sc in ("S0", "S1"):
        fams, res, byfam = run(sc, a.reps, a.sims, arms=arms, markov=a.markov)
        s = summarise(fams, res)
        allout[sc] = s
        print(f"\n== scenario {sc}  (observed solve rate of these instances: {observed(byfam):.3f}; families {len(fams)})")
        for name, v in s.items():
            print(f"  {name:46s} solve {v['solve']:.3f} charge {v['charge']:5.2f} calls {v['calls']:5.1f} bought "
                  f"{v['bought']:.2f} wrong {v['wrong']:.2f} | dSolve {100*v['d_solve']:+5.1f} "
                  f"[{100*v['d_solve_ci'][0]:+5.1f},{100*v['d_solve_ci'][1]:+5.1f}] dCharge {v['d_charge']:+5.2f} "
                  f"[{v['d_charge_ci'][0]:+5.2f},{v['d_charge_ci'][1]:+5.2f}] fams +{v['fam_up']}/-{v['fam_down']}")
    tag = ("_".join(arms) if arms else "haiku5") + ("_markov" if a.markov else "")
    (WORK / "analysis" / f"sim_{tag}.json").write_text(json.dumps(allout, indent=1))
