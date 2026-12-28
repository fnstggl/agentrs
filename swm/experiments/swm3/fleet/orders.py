"""Two weaknesses of the registered result r4 that an independent check named (ledger G34). Development.
 orders         the depth and the length of the networks in each of the 256 practice steps are the same for all seeds, because their key has no seed. So the 64 units are independent given ONE order of
                lessons. Here both forms practise under six other orders, 8 seeds each; the unit of the interval is the order.
 machine time   writing functions takes about four times the machine time per update. Here the older form gets four times the updates (1024 steps, seeds 0-31).
Everything is judged at home on ``develop``, new draws. RULES, fixed before the runs, margin 0.005, positive = the written function is better:
 the lead holds for other orders      mean over the six new orders at least 0.005 and its 95% interval over orders above 0; for the 12 numbers and for the fixed rule of 15 numbers
 the lead holds at equal machine time   the same for 12 numbers with 1024 steps minus written with 256, seeds 0-31, researchers and blocks of problems crossed
python orders.py ORDER learn.py ARGS ..      practice under another order (0: the usual one)          python orders.py read"""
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


def over(x):
    from why import interval
    g = interval(x)
    return {"each order": np.round(x, 4).tolist(), "gain": g, "holds": "YES" if g[0] >= MARGIN and g[1] > 0 else "NO" if g[2] < MARGIN else "OPEN"}


def read(L):
    """``L`` {name: [rows, blocks]}"""
    from why import cross
    lead = lambda o, k: float((L[k if k == "rule" else f"{k} {o}"].mean() if k == "rule" else L[f"{k} {o}"].mean()) - L[f"written {o}"].mean())
    out = {"loss": {k: round(float(np.mean(v)), 4) for k, v in L.items()}, "orders": {k: over([lead(o, k) for o in ORDERS]) for k in ("12 numbers", "rule")}, "the usual order, 8 seeds": {k: round(lead(0, k), 4) for k in ("12 numbers", "rule")}}
    if "12 numbers, 1024 steps" in L:
        g = cross(L["12 numbers, 1024 steps"] - L["written, 32 seeds"])
        out["equal machine time"] = {"gain": g, "holds": "YES" if g[0] >= MARGIN and g[1] > 0 else "NO" if g[2] < MARGIN else "OPEN", "what longer practice adds to the 12 numbers": cross(L["12 numbers, 32 seeds"] - L["12 numbers, 1024 steps"])}
    return out


def main():
    import torch
    from decay import Terms, terms
    from why import AT_ONCE, B, blocks, conditions, judged

    from swm2.fleet import engine as F, pool as PO, records as RD
    home, dev, t0 = conditions()[0]["home"], PO.Pool("develop"), time.time()
    who = {f"written {o}": (f"48_o{o}w", EACH) for o in ORDERS} | {f"12 numbers {o}": (f"48_o{o}z", EACH) for o in ORDERS}
    who |= {"written 0": ("48_write", EACH), "12 numbers 0": ("48_push", EACH), "written, 32 seeds": ("48_write", 32), "12 numbers, 32 seeds": ("48_push", 32), "12 numbers, 1024 steps": ("48_z4", 32)}
    loss, about = {}, {}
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
        about[k] = dict(tag=tag, updates=j["target_steps"], wall_s=j["wall_s"])
        print(k, round(float(loss[k].mean()), 4), round(time.time() - t0), "s", flush=True)
    with terms():
        z = torch.tensor(json.load(open(f"{RD.RUNS}/fixed15.json"))["rule"], dtype=torch.float32).cuda()[None]
        loss["rule"] = judged(Terms(z), home, dev, ["common"], B, "orders").round(5)
    out = read({k: blocks(v) for k, v in loss.items()})
    print(json.dumps(out, indent=1))
    RD.save("orders", dict(cells=about, loss={k: v.tolist() for k, v in loss.items()}, reading=out, updates=F.MADE[0], complete=len(loss) == len(who) + 1))


if __name__ == "__main__":
    if sys.argv[1] == "read":
        main()
    else:
        from swm2.investigation import sources as S
        S.usual = getattr(S, "usual", S.rng)                                                # several runs in one process: each starts from the usual names
        S.rng = other(S.usual, int(sys.argv[1]))
        sys.argv = sys.argv[2:]
        runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[0]), run_name="__main__")
