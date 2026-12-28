"""Two weaknesses of the registered result r4 that an independent check named (ledger G34). Development.
 orders         the depth and the length of the networks in each of the 256 practice steps are the same for all seeds, because their key has no seed. So the 64 units are independent given ONE order of
                lessons. Here both forms practise under six other orders, 8 seeds each; the unit of the interval is the order.
 machine time   writing functions takes about four times the machine time per update. Here the older form gets four times the updates (1024 steps, seeds 0-31).
Everything is judged at home on ``develop``, new draws. RULES, fixed before the runs, margin 0.005, positive = the written function is better:
 the lead holds for other orders      mean over the six new orders at least 0.005 and its 95% interval over orders above 0; for the 12 numbers and for the fixed rule of 15 numbers
 four times the updates               the same for 12 numbers with 1024 steps minus written with 256, seeds 0-31, researchers and blocks of problems crossed
After R000028/F75 and R000029/F75, before any score was read:
 bound            the orders are new draws of the sequence, not permutations: how often a depth or length comes varies too. Every run writes down, step by step, the depth, the length and the digest of the
                  problems that it really practised (``.._order``), with the marks of its weights. The reader asks for the sequence that belongs to the order, the same steps and problems in both forms, the
                  weights that are really loaded to be those of the record and of the trace, and seven different sequences. Otherwise nothing is said about orders. Runs without a trace (the usual order,
                  made earlier) are shown for information and marked so
 machine time     measured on the compiled path that practice uses (``cost``): half of both practices, 128 steps of the writer and 512 of the older form, 32 researchers each, in four turns in one process,
                  compiling included. "At equal machine time" is said only if the older form's cost is 0.9 to 1.1 of the writer's, with the first turn (which
                  holds most of the compiling) and without it; outside of that a YES against a dearer or a NO against a cheaper one
                  is said as what it is, one-sided; everything else is only "four times the updates"
python orders.py ORDER learn.py ARGS ..      practice under another order (0: the usual one)          python orders.py cost          python orders.py read"""
import contextlib
import hashlib
import json
import os
import runpy
import subprocess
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


@contextlib.contextmanager
def traced(F):
    """Inside, every practice step leaves [pass, step, depth, length, digest of the problems of all rows], as the engine really drew them."""
    usual, trace = F.Targets.__init__, []

    def init(self, pool, streams, shape, *a, **k):
        usual(self, pool, streams, shape, *a, **k)
        if tuple(shape[:2]) == ("shape", "practice"):
            trace.append([*(int(x) for x in shape[2:]), self.layers, self.T, hashlib.sha256(self.ix.cpu().numpy().tobytes()).hexdigest()[:12]])
    F.Targets.__init__ = init
    try:
        yield trace
    finally:
        F.Targets.__init__ = usual


def bound(runs):
    """``runs`` {order: {form: (record, trace record, marks of the weights that were loaded)}} -> what is wrong; empty: every score belongs to its own order, step by step."""
    bad, seen = [], {}
    for o, forms in runs.items():
        want = [[1, a, l, T] for a, (l, T) in enumerate(sequence(o))]
        for k, (j, t, marks) in forms.items():
            if not t or t["order"] != o or [x[:4] for x in t["trace"]] != want:
                bad.append(f"{k} {o}: not the steps of its order, one by one")
            if marks != j["weights"]["rows"] or not t or t["weights"] != j["weights"]:
                bad.append(f"{k} {o}: other weights than the record or the trace says")
            for m in marks:
                if seen.setdefault(m, (o, k)) != (o, k):
                    bad.append(f"{k} {o}: the weights of {seen[m]}")
        if len(forms) != 2 or len({json.dumps(t and [x[4] for x in t["trace"]]) for _, t, _ in forms.values()}) != 1 or len({j["practice"] for j, _, _ in forms.values()}) != 1:
            bad.append(f"{o}: the two forms did not practise the same problems")
    if len({json.dumps(sequence(o)) for o in runs}) < len(runs):
        bad.append("two orders are the same sequence")
    return bad


def dear(ratio, holds):
    """What may be said about machine time. ``ratio``: cost of the older form with 1024 steps over that of the writer with 256, with and without the first turn (compiling); None: not measured."""
    if ratio is None:
        return "not said: only four times the updates, cost not measured"
    lo, hi = min(ratio), max(ratio)
    if 0.9 <= lo and hi <= 1.1:
        return holds
    if holds == "YES" and lo >= 0.9 or holds == "NO" and hi <= 1.1:
        return f"one-sided: {holds}, with {lo:.2f} to {hi:.2f} times the writer's machine time for the older form"
    return f"not said: only four times the updates, {lo:.2f} to {hi:.2f} of the machine time"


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


def cost(turns=4, n=32, part=2):
    """Seconds that 1/``part`` of both practices takes, in turn, on the path and with the switches of learn.py."""
    import torch
    from swm2.fleet import engine as F, pool as PO, recurse as RC, records as RD
    from swm2.investigation import rule as R
    pool, rows, state, note = PO.Pool("practice"), [("learn", s) for s in range(n)], {}, {"written": [], "12 numbers": []}
    neighbours = lambda: len(subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()) - 1
    with traced(F) as trace:
        for turn in range(turns):
            for k, T in (("written", 256), ("12 numbers", 1024))[::1 if turn % 2 else -1]:
                F.FAST["on"], F.FAST["again"] = True, k == "written"
                if k not in state:
                    c = F.Controller(48, write=k == "written")
                    state[k] = [RC.Pupils(c, c.fresh(*rows), rows, RC.World(family="wide", guard=(0.3, 0.1)), pool, T, sees=F.sight([True] * n, c.nf, "cuda")), None]
                q, s = state[k]
                before = neighbours()
                with RC.Clock() as w:
                    state[k][1] = RC.course(F.fixed(torch.stack([R.inverse(lr=1e-2, wd=1e-4, warmup=0.05, cool=1.0)] * n).cuda()), q, T, state=s, stop=(turn + 1) * T // part // turns)
                note[k].append(dict(seconds=round(w.s, 2), steps=T // part // turns, neighbours=[before, neighbours()], switches={x: F.FAST[x] for x in ("on", "again")}))
                print(turn, k, note[k][-1], flush=True)
    total = {k: sum(x["seconds"] for x in v) for k, v in note.items()}
    if any(state[k][1]["a"] != T // part for k, T in (("written", 256), ("12 numbers", 1024))):
        raise SystemExit("not the parts that were to be measured")
    late = {k: sum(x["seconds"] for x in v[1:]) for k, v in note.items()}
    ratio, each = [total["12 numbers"] / total["written"], late["12 numbers"] / late["written"]], [round(a["seconds"] / b["seconds"], 3) for a, b in zip(note["12 numbers"], note["written"])]
    RD.save("orders_cost", dict(turns=note, seconds=total, ratio=ratio, each_turn=each, researchers=n, part=f"1/{part} of both practices", trace=trace, updates={k: state[k][0].targets for k in state}, complete=True))
    print("1024 steps of the 12 numbers cost", np.round(ratio, 3).tolist(), "of 256 of the writer (with, without the first turn); turn by turn", each)


def main():
    import torch
    from decay import Terms, terms
    from learn import mark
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
            p = f"{RD.RUNS}/learn_wide_{tag}_order.json"
            if int(k.split()[-1]):
                runs.setdefault(int(k.split()[-1]), {})[k.rsplit(" ", 1)[0]] = (j, json.load(open(p)) if os.path.exists(p) else None, [mark(x) for x in d["P"]])
        if "weights" in j and [mark(x) for x in d["P"]] != j["weights"]["rows"]:
            raise SystemExit(f"{tag}: other weights than its record says")
        about[k] = dict(tag=tag, weights="those of the record" if "weights" in j else "made before records named their weights: conditional", updates=j["target_steps"], wall_s=j["wall_s"])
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
        from swm2.fleet import engine as F, records as RD
        order, sys.argv = int(sys.argv[1]), sys.argv[2:]
        with traced(F) as trace:
            runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[0]), run_name="__main__")
        tag = f"learn_{sys.argv[2]}_{sys.argv[1]}_{sys.argv[4]}"
        RD.save(f"{tag}_order", {"order": order, "arguments": sys.argv, "trace": trace, "weights": json.load(open(f"{RD.RUNS}/{tag}.json"))["weights"]})
