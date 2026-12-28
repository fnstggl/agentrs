"""Two weaknesses of the registered result r4 that an independent check named (ledger G34). Development.
 orders         the depth and the length of the networks in each of the 256 practice steps are the same for all seeds, because their key has no seed. So the 64 units are independent given ONE order of
                lessons. Here both forms practise under six other orders, 8 seeds each; the unit of the interval is the order.
 machine time   writing functions takes about four times the machine time per update. Here the older form gets four times the updates (1024 steps, seeds 0-31).
Everything is judged at home on ``develop``, new draws. RULES, fixed before the runs, margin 0.005, positive = the written function is better:
 the lead holds for other orders      mean over the six new orders at least 0.005 and its 95% interval over orders above 0; for the 12 numbers and for the fixed rule of 15 numbers
 four times the updates               the same for 12 numbers with 1024 steps minus written with 256, seeds 0-31, researchers and blocks of problems crossed
After R000028/F75, before any score was read:
 bound            the orders are new draws of the sequence, not permutations: how often a depth or length comes varies too. The sequence of each run is computed again and must give the number of
                  updates in its record; both forms of an order must agree; seven different sequences and weights nobody else has. Otherwise nothing is said about orders
 machine time     measured, not counted in steps (``cost``): both practices in turn in one process, 32 researchers each, same steps, same card, same neighbours. "At equal machine time" is said only if
                  1024 steps of the older form cost at least 0.9 of 256 of the writer (for YES) and at most 1.1 (for NO); otherwise only "four times the updates"
python orders.py ORDER learn.py ARGS ..      practice under another order (0: the usual one)          python orders.py cost          python orders.py read"""
import json
import os
import runpy
import sys
import time

import numpy as np

ORDERS, EACH, MARGIN = (1, 2, 3, 4, 5, 6), 8, 0.005


def other(usual, n):
    """The stream of names with another order of depths and lengths in practice; judging and everything else as usual."""
    def rng(*k):
        return usual(*k, "order", n) if n and k[0] == "fleet shape" and len(k) > 2 and k[2] == "shape" else usual(*k)
    return rng


def sequence(o, steps=256, family="wide"):
    """Depth and length of the networks in every practice step under the order ``o``, as the engine draws them."""
    from swm2.fleet import engine as F
    from swm2.investigation import sources as S
    g, c, out = other(getattr(S, "usual", S.rng), o), F.FAMILY[family], []
    for a in range(steps):
        r = g("fleet shape", family, "shape", "practice", 1, a)
        out.append((int(r.choice(c["layers"])), int(r.choice(c["T"]))))
    return out


def bound(runs, B=16):
    """``runs`` {order: {form: record}} -> what is wrong; empty: every record belongs to its own order, both forms of an order practised the same, and no weights appear twice."""
    bad, marks, seqs = [], {}, {o: sequence(o) for o in runs}
    if len({tuple(s) for s in seqs.values()}) < len(seqs):
        bad.append("two orders are the same sequence")
    for o, forms in runs.items():
        want = sum(T + 16 for _, T in seqs[o]) * B
        for k, j in forms.items():
            if j["target_steps"] != want * len(j["rows"]):
                bad.append(f"{k} {o}: {j['target_steps']} updates, its order has {want * len(j['rows'])}")
            for m in j.get("weights", {}).get("rows", []):
                if marks.setdefault(m, (o, k)) != (o, k):
                    bad.append(f"{k} {o}: the weights of {marks[m]}")
        if o and len({j.get("practice") for j in forms.values()}) != 1:
            bad.append(f"{o}: the two forms practised on different files")
    return bad


def dear(ratio, holds):
    """What may be said about machine time. ``ratio``: cost of the older form with 1024 steps over that of the writer with 256; None: not measured."""
    if ratio is not None and (holds == "YES" and ratio >= 0.9 or holds == "NO" and ratio <= 1.1 or holds == "OPEN" and 0.9 <= ratio <= 1.1):
        return holds
    return "not said: only four times the updates" + ("" if ratio is None else f", {ratio:.2f} of the machine time")


def over(x):
    from why import interval
    g = interval(x)
    return {"each order": np.round(x, 4).tolist(), "gain": g, "holds": "YES" if g[0] >= MARGIN and g[1] > 0 else "NO" if g[2] < MARGIN else "OPEN"}


def read(L, bad=(), ratio=None):
    """``L`` {name: [rows, blocks]}; ``bad`` from ``bound``; ``ratio`` from ``cost``"""
    from why import cross
    lead = lambda o, k: float((L[k if k == "rule" else f"{k} {o}"].mean() if k == "rule" else L[f"{k} {o}"].mean()) - L[f"written {o}"].mean())
    out = {"loss": {k: round(float(np.mean(v)), 4) for k, v in L.items()}, "orders": {k: over([lead(o, k) for o in ORDERS]) for k in ("12 numbers", "rule")}, "the usual order, 8 seeds": {k: round(lead(0, k), 4) for k in ("12 numbers", "rule")}}
    if "12 numbers, 1024 steps" in L:
        g = cross(L["12 numbers, 1024 steps"] - L["written, 32 seeds"])
        out["four times the updates"] = {"gain": g, "holds": "YES" if g[0] >= MARGIN and g[1] > 0 else "NO" if g[2] < MARGIN else "OPEN", "what longer practice adds to the 12 numbers": cross(L["12 numbers, 32 seeds"] - L["12 numbers, 1024 steps"])}
        out["equal machine time"] = dear(ratio, out["four times the updates"]["holds"])
    if bad:
        out["orders"] = {"withheld": list(bad)}
    return out


def cost(steps=24, turns=4, n=32):
    """Seconds per practice step of both forms, in turn, after one turn that is not counted (compiling)."""
    import torch
    from swm2.fleet import engine as F, pool as PO, recurse as RC, records as RD
    from swm2.investigation import rule as R
    pool, t, F.MADE[0] = PO.Pool("practice"), {"written": [], "12 numbers": []}, 0
    for turn in range(turns + 1):
        for k in (t if turn % 2 else list(t)[::-1]):
            F.FAST["again"] = k == "written"                                                 # as each of them practised
            c = F.Controller(48, write=k == "written")
            q = RC.Pupils(c, c.fresh(*[("learn", s) for s in range(n)]), [("learn", s) for s in range(n)], RC.World(family="wide", guard=(0.3, 0.1)), pool, 256, sees=F.sight([True] * n, c.nf, "cuda"))
            with RC.Clock() as w:
                RC.course(F.fixed(torch.stack([R.inverse(lr=1e-2, wd=1e-4, warmup=0.05, cool=1.0)] * n).cuda()), q, 256, stop=steps)
            if turn:
                t[k].append(w.s / steps)
            print(turn, k, round(w.s / steps, 3), "s per step", flush=True)
    each = [4 * a / b for a, b in zip(t["12 numbers"], t["written"])]
    RD.save("orders_cost", dict(seconds_per_step=t, ratio=4 * sum(t["12 numbers"]) / sum(t["written"]), each_turn=each, researchers=n, steps=steps, sequence=sequence(0)[:steps], complete=True))
    print("1024 steps of the 12 numbers cost", round(4 * sum(t["12 numbers"]) / sum(t["written"]), 3), "of 256 of the writer; turns", np.round(each, 3).tolist())


def main():
    import torch
    from decay import Terms, terms
    from why import AT_ONCE, B, blocks, conditions, judged

    from swm2.fleet import engine as F, pool as PO, records as RD
    home, dev, t0 = conditions()[0]["home"], PO.Pool("develop"), time.time()
    who = {f"written {o}": (f"48_o{o}w", EACH) for o in ORDERS} | {f"12 numbers {o}": (f"48_o{o}z", EACH) for o in ORDERS}
    who |= {"written 0": ("48_write", EACH), "12 numbers 0": ("48_push", EACH), "written, 32 seeds": ("48_write", 32), "12 numbers, 32 seeds": ("48_push", 32), "12 numbers, 1024 steps": ("48_z4", 32)}
    loss, about, runs = {}, {}, {}
    for k, (tag, n) in who.items():
        if not os.path.exists(f"{RD.RUNS}/learn_wide_{tag}.json"):
            print(k, "not there")
            continue
        j, d = json.load(open(f"{RD.RUNS}/learn_wide_{tag}.json")), RD.load(f"learn_wide_{tag}")
        row = {r[2]: i for i, r in enumerate(j["rows"]) if r[0] and abs(r[1] - 1e-2) < 1e-9}
        if d["a"] != j["planned"] or j["planned"] != (1024 if tag.endswith("z4") else 256) or not set(range(n)) <= set(row):
            raise SystemExit(f"{tag}: not the researchers of this comparison")
        c = F.Controller(48, write=int(j.get("write") or 12) > 12)
        if (c.out > 12) != k.startswith("written"):
            raise SystemExit(f"{tag}: another form than its name says")
        x = d["P"][[row[s] for s in range(n)]].cuda()
        loss[k] = np.concatenate([judged(c.bind(y), home, dev, ["common"] * len(y), B, "orders") for y in x.split(AT_ONCE // 2)]).round(5)
        if k.split()[-1].isdigit():
            runs.setdefault(int(k.split()[-1]), {})[k.rsplit(" ", 1)[0]] = j
        about[k] = dict(tag=tag, updates=j["target_steps"], wall_s=j["wall_s"])
        print(k, round(float(loss[k].mean()), 4), round(time.time() - t0), "s", flush=True)
    with terms():
        z = torch.tensor(json.load(open(f"{RD.RUNS}/fixed15.json"))["rule"], dtype=torch.float32).cuda()[None]
        loss["rule"] = judged(Terms(z), home, dev, ["common"], B, "orders").round(5)
    p = f"{RD.RUNS}/orders_cost.json"
    price = json.load(open(p)) if os.path.exists(p) else {}
    out = read({k: blocks(v) for k, v in loss.items()}, bound(runs), price.get("ratio"))
    print(json.dumps(out, indent=1))
    RD.save("orders", dict(cells=about, cost=price, sequences={o: sequence(o) for o in runs}, loss={k: v.tolist() for k, v in loss.items()}, reading=out, updates=F.MADE[0], complete=len(loss) == len(who) + 1))


if __name__ == "__main__":
    if sys.argv[1] == "read":
        main()
    elif sys.argv[1] == "cost":
        cost()
    else:
        from swm2.investigation import sources as S
        S.usual = getattr(S, "usual", S.rng)                                                # several runs in one process: each starts from the usual names
        S.rng = other(S.usual, int(sys.argv[1]))
        sys.argv = sys.argv[2:]
        runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[0]), run_name="__main__")
