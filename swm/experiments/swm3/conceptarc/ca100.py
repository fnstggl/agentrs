"""Amendment 7: fitted shared factors (joint compression) vs appended per-task abstractions, on ConceptARC-100.

    ca100.py solve --set exp|held_B|held_C --name N      memoryless agent; prompt shows 2 of the 10 test inputs, the
                                                          chosen program is then scored on all 10 queries
    ca100.py build --mode pertask|joint --from N --out L  library from the verified programs of run N
    ca100.py zerocall --lib L|none --set held_B|held_C --out J --from N   $0: stage/rule search + templates
Data and raw records stay on the container (/home/user/carc/ca100); counts go to results/swm3/conceptarc/.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "transfer"))
import common  # noqa: E402,F401

from run_ca import make_chat  # noqa: E402
from swm2.carc.sandbox import run_programs  # noqa: E402
from swm2.cl import ContinualAgent  # noqa: E402
from swm2.cl.learn import Prior, abstract, compress, used_names  # noqa: E402,F401
from swm2.cl.library import Library  # noqa: E402
from swm2.cl.objrule import base_library  # noqa: E402
from swm2.cl.templates import build as tbuild, match as tmatch  # noqa: E402

D = Path("/home/user/carc/ca100")
TASKS = json.loads((D / "tasks.json").read_text())
SEL = json.loads((D / "selection.json").read_text())
RES = Path(__file__).resolve().parents[3] / "results" / "swm3" / "conceptarc"


def run_on(src: str, grids: list) -> list:
    return [g if e is None else None for g, e in run_programs([src], grids, wall_s=90)[0]]


def cmd_solve(a) -> None:
    chat = make_chat("ca100_" + a.name)
    out = (D / f"{a.name}.jsonl").open("a")
    lock = threading.Lock()

    st = json.loads(Path(a.state).read_text()) if a.state else None
    if st:
        st = {"library": st["library"], "recognizer": st.get("recognizer")}
    cfg = json.loads(a.cfg or "{}")
    ids = SEL[a.set][a.offset:a.offset + a.n] if a.n else SEL[a.set]

    def one(tid):
        t = TASKS[tid]
        tests = [x for x, _ in t["test"]]
        ag = ContinualAgent(chat, state=json.loads(json.dumps(st)) if st else None, learn=False, cfg=cfg)
        rec = ag.acquire(tid, t["train"], tests[:2])
        prog = rec.get("program")
        src = (ag.lib.source(used_names(ag.lib, prog)) + "\n\n" + prog) if (prog and len(ag.lib)) else prog
        outs = run_on(src, tests) if rec.get("verified") else [None] * len(tests)
        right = [o == y for o, (_, y) in zip(outs, t["test"])]
        r = {"tid": tid, "verified": rec.get("verified"), "calls": rec["calls"], "usd": rec["usd"], "tout": rec["tout"],
             "right": right, "program": rec.get("program"), "test_outs": outs, "path": rec.get("path"),
             "shown": rec.get("shown"), "used": rec.get("used")}
        with lock:
            out.write(json.dumps(r) + "\n")
            out.flush()
        print(json.dumps({k: r[k] for k in ("tid", "verified", "calls")} | {"right": sum(right)}), flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(one, ids))


def load_solved(name: str) -> list[dict]:
    rows = [json.loads(x) for x in (D / f"{name}.jsonl").read_text().splitlines()]
    return [r for r in rows if r["verified"] and r["program"] and None not in r["test_outs"]]


def cmd_build(a) -> None:
    chat = make_chat("ca100_build_" + a.mode)
    lib = base_library()
    solved = load_solved(a.src)
    items = [{"key": r["tid"], "pairs": TASKS[r["tid"]]["train"], "tests": [x for x, _ in TASKS[r["tid"]]["test"]],
              "program": r["program"], "test_outs": r["test_outs"]} for r in solved]
    rep = {"mode": a.mode, "programs": len(items), "usd": 0.0, "verified": 0, "steps": []}
    if a.mode == "pertask":
        prior = Prior()
        for i, it in enumerate(items):
            ab = abstract(chat, lib, prior, key=it["key"], step=i, pairs=it["pairs"], tests=it["tests"],
                          program=it["program"], test_outs=it["test_outs"], toks=[], repairs=1)
            rep["usd"] += ab["usd"]
            rep["verified"] += int(ab["ok"])
            if ab["ok"]:
                for n in lib.closure([x["name"] for x in ab["admitted"]] + list(ab["uses"])):
                    if it["key"] not in lib.entries[n]["stats"]["used_tasks"]:
                        lib.entries[n]["stats"]["used_tasks"].append(it["key"])
            rep["steps"].append({"ok": ab["ok"], "new": sum(x["new"] for x in ab.get("admitted", []))})
    else:
        for b in range(0, len(items), a.batch):
            cr = compress(chat, lib, items[b:b + a.batch], step=b)
            rep["usd"] += cr["usd"]
            rep["verified"] += len(cr.get("verified", []))
            rep["steps"].append({"ok": cr["ok"], "verified": len(cr.get("verified", [])), "admitted": len(cr.get("admitted", [])),
                                 "proposed": cr.get("proposed", 0), "parse": cr.get("parse", True)})
            print(json.dumps(rep["steps"][-1]), flush=True)
    learned = [e for e in lib.entries.values() if e["origins"] != ["base"]]
    rep["entries"] = len(learned)
    rep["kinds"] = {k: sum(e["kind"] == k for e in learned) for k in ("stage", "helper", "objects", "predicate", "action")}
    rep["reused_by_2plus"] = sum(len(set(e["stats"]["used_tasks"])) >= 2 for e in learned)
    rep["usd"] = round(rep["usd"], 4)
    Path(a.out).write_text(json.dumps({"library": lib.export()}))
    print(json.dumps({k: v for k, v in rep.items() if k != "steps"}))
    (RES / f"ca100_build_{a.mode}.json").write_text(json.dumps(rep, indent=1))


def cmd_fit(a) -> None:
    """FIT: joint consolidation of all experienced solutions + retirement + dreams + recogniser."""
    from swm2.cl.fit import consolidate, dream, train_recognizer
    chat = make_chat("ca100_fit")
    lib = base_library()
    solved = load_solved(a.src)
    items = [{"key": r["tid"], "pairs": TASKS[r["tid"]]["train"], "tests": [x for x, _ in TASKS[r["tid"]]["test"]],
              "program": r["program"], "test_outs": r["test_outs"]} for r in solved]
    if a.mode == "global":
        from swm2.cl.fit import fit_global
        res = fit_global(chat, lib, items)
    elif a.mode == "grouped":
        from swm2.cl.fit import fit_grouped
        res = fit_grouped(chat, lib, items, group=a.batch)
    else:
        res = consolidate(chat, lib, items, batch=a.batch)
    canon = res["canonical"]
    inputs = [x for it in items for x, _ in it["pairs"]]
    dreams = dream(lib, canon, inputs, n_per=6, max_total=400)
    rec = train_recognizer(lib, canon, {it["key"]: it["pairs"] for it in items}, dreams)
    learned = [e for e in lib.entries.values() if e["origins"] != ["base"]]
    rep = dict(res["report"], programs=len(items), entries=len(learned), dreams=len(dreams), mode=a.mode,
               kinds={k: sum(e["kind"] == k for e in learned) for k in ("stage", "helper", "objects", "predicate", "action")},
               reused_by_2plus=sum(e["stats"].get("canonical_uses", 0) >= 2 for e in learned))
    Path(a.out).write_text(json.dumps({"library": lib.export(), "recognizer": rec.export(), "canonical": canon}))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("batches", "group_reports")}))
    for gr in rep.get("group_reports", []):
        print("  group", gr)
    (RES / f"ca100_fit_{a.mode}.json").write_text(json.dumps(rep, indent=1))


class NoModel:
    def __call__(self, *a, **k):
        raise RuntimeError("no model in a zero-call run")


def cmd_zerocall(a) -> None:
    st = json.loads(Path(a.lib).read_text()) if a.lib != "none" else None
    state = {"library": st["library"], "recognizer": st.get("recognizer") if a.recognizer else None} if st else None
    solved = load_solved(a.src)
    tpl = tbuild([{"key": r["tid"], "program": r["program"],
                   "colours": sorted({c for p in TASKS[r["tid"]]["train"] for g in p for row in g for c in row})} for r in solved])

    def one(tid):
        t = TASKS[tid]
        tests = [x for x, _ in t["test"]]
        out = {"tid": tid, "lib": None, "tpl": None}
        if state:
            ag = ContinualAgent(NoModel(), state=json.loads(json.dumps(state)), learn=False,
                                cfg={"base": True, "use_api": False, "use_episodes": False, "max_calls": 0})
            try:
                rec = ag.acquire(tid, t["train"], tests)
            except RuntimeError:
                rec = {"path": "none"}
            zc = rec.get("zc") or (rec if rec.get("path") in ("search", "rule") else None)
            if zc:
                preds = (zc.get("cands") or [[]])[0]
                out["lib"] = {"kind": zc.get("kind", rec.get("path")), "right": [p == y for p, (_, y) in zip(preds, t["test"])]}
        res = tmatch(tpl, t["train"], tests) if a.templates else []
        if res:
            best = max(res, key=lambda o: (o["loo"], -o["t"]))
            out["tpl"] = {"loo": best["loo"], "right": [p == y for p, (_, y) in zip(best["test"], t["test"])],
                          "n_fitting": len(res)}
        return out
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(one, SEL[a.set]))
    summ = {}
    for k in ("lib", "tpl"):
        got = [r[k] for r in rows if r[k]]
        summ[k] = {"tasks": len(rows), "covered": len(got),
                   "precision_task": round(sum(all(g["right"]) for g in got) / len(got), 3) if got else None,
                   "precision_query": round(sum(sum(g["right"]) for g in got) / sum(len(g["right"]) for g in got), 3) if got else None}
    print(json.dumps(summ))
    Path(a.out).write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))


def cmd_ztyped(a) -> None:
    """$0: typed structural templates from the FITTED canonical programs, re-instantiated on held-out tasks
    (function slots ranked by the recogniser)."""
    from swm2.cl.fit import Recognizer
    from swm2.cl.learn import used_names
    from swm2.cl.templates import lift_typed, match_typed
    st = json.loads(Path(a.lib).read_text())
    lib = Library.load(st["library"])
    rec = Recognizer(st["recognizer"]) if st.get("recognizer") and a.recognizer else None
    solved = {r["tid"]: r for r in map(json.loads, (D / f"{a.src}.jsonl").read_text().splitlines())}
    canon = {k: p for k, p in st.get("canonical", {}).items() if p != (solved.get(k) or {}).get("program")}
    tpls = []
    for k, p in canon.items():
        lt = lift_typed(p, lib)
        if lt and lt[1] and len(p.splitlines()) <= a.max_lines:
            tpls.append({"key": k, "src": lt[0], "slots": lt[1], "uses": used_names(lib, p)})
    active = {kind: [n for n, e in lib.entries.items() if e["kind"] == kind and not e.get("retired")]
              for kind in ("objects", "predicate", "action", "stage")}
    uses_all = sorted({n for t in tpls for n in t["uses"]} | {n for v in active.values() for n in v})
    for t in tpls:
        t["uses"] = uses_all

    def one(tid):
        t = TASKS[tid]
        sc = rec.scores(t["train"]) if rec else {}
        rank = {kind: sorted(v, key=lambda n: -sc.get(n, 0.0)) for kind, v in active.items()}
        res = match_typed(lib, tpls, t["train"], [x for x, _ in t["test"]], rank)
        if not res:
            return {"tid": tid, "found": False}
        best = sorted(res, key=lambda o: (not o["loo"], o["changes"]))[0]
        return {"tid": tid, "found": True, "loo": best["loo"], "changes": best["changes"], "src": best["src_key"],
                "right": [p == y for p, (_, y) in zip(best["test"], t["test"])], "n_fits": len(res)}
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(one, SEL[a.set]))
    got = [r for r in rows if r["found"]]
    loo = [r for r in got if r["loo"]]
    summ = {"templates": len(tpls), "tasks": len(rows), "covered": len(got),
            "precision_task": round(sum(all(r["right"]) for r in got) / len(got), 3) if got else None,
            "covered_loo": len(loo), "precision_task_loo": round(sum(all(r["right"]) for r in loo) / len(loo), 3) if loo else None,
            "precision_query": round(sum(sum(r["right"]) for r in got) / (10 * len(got)), 3) if got else None}
    print(json.dumps(summ))
    Path(a.out).write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))


DECOMP = ("VERIFIED DECOMPOSITION (checked on every example above): segment the grid with {seg}(grid) (a list of "
          "objects; an object is a list of (row, col, colour)). The objects that CHANGE between input and output are "
          "exactly those for which {pred}(obj, objs, grid{pp}) is {truth}; every other object stays as it is. Both "
          "functions are already defined in your program's namespace:\n```python\n{code}\n```\nUse them. Work out "
          "only WHAT HAPPENS to the selected objects, and write transform(grid).")


def cmd_decomp(a) -> None:
    """Amendment 9: decomposed acquisition -- the verified selection factor is given; the model infers the action."""
    from swm2.cl.solve import Budget, llm_stage
    matches = json.loads((D / "selection_matches.json").read_text())
    libs = [Library.load(json.loads((D / "lib_fit_grouped2.json").read_text())["library"]),
            Library.load(json.loads((D / "lib_pertask.json").read_text())["library"])]
    chat = make_chat("ca100_" + a.name)
    out = (D / f"{a.name}.jsonl").open("a")
    lock = threading.Lock()
    ids = [t for t in SEL["held_B"] if matches.get(t)]

    def one(tid):
        m = matches[tid]
        lib = libs[m["lib"]]
        t = TASKS[tid]
        tests = [x for x, _ in t["test"]]
        names = lib.closure([m["seg"], m["pred"]])
        pp = "".join(f", {k}={json.dumps(v)}" for k, v in m["pp"].items())
        ctx = DECOMP.format(seg=m["seg"], pred=m["pred"], pp=pp, truth="False" if m["neg"] else "True", code=lib.source(names))
        b = Budget(10)
        st = llm_stage(chat, lib, names, t["train"], tests[:2], b, k=2, rounds=5, context=ctx)
        ver = sorted([x for x in st["tried"] if x.get("res", {}).get("ok")], key=lambda x: len(x["program"]))
        prog = ver[0]["program"] if ver else None
        outs = run_on(lib.source(names) + "\n\n" + prog, tests) if prog else [None] * len(tests)
        r = {"tid": tid, "verified": bool(prog), "calls": b.calls, "usd": round(b.usd, 6), "tout": b.tout,
             "right": [o == y for o, (_, y) in zip(outs, t["test"])], "program": prog}
        with lock:
            out.write(json.dumps(r) + "\n")
            out.flush()
        print(json.dumps({k: r[k] for k in ("tid", "verified", "calls")} | {"right": sum(r["right"])}), flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(one, ids))


def main() -> None:
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("solve"); q.add_argument("--set", required=True); q.add_argument("--name", required=True)
    q.add_argument("--state", default=""); q.add_argument("--cfg", default=""); q.add_argument("--n", type=int, default=0)
    q.add_argument("--offset", type=int, default=0)
    q = s.add_parser("build"); q.add_argument("--mode", required=True); q.add_argument("--src", default="exp_fresh")
    q.add_argument("--out", required=True); q.add_argument("--batch", type=int, default=8)
    q = s.add_parser("zerocall"); q.add_argument("--lib", required=True); q.add_argument("--set", required=True)
    q.add_argument("--out", required=True); q.add_argument("--src", default="exp_fresh"); q.add_argument("--templates", action="store_true")
    q.add_argument("--recognizer", action="store_true")
    q = s.add_parser("fit"); q.add_argument("--src", default="exp_fresh"); q.add_argument("--out", required=True)
    q.add_argument("--batch", type=int, default=8); q.add_argument("--mode", default="global")
    q = s.add_parser("decomp"); q.add_argument("--name", required=True)
    q = s.add_parser("ztyped"); q.add_argument("--lib", required=True); q.add_argument("--set", required=True)
    q.add_argument("--out", required=True); q.add_argument("--src", default="exp_fresh"); q.add_argument("--recognizer", action="store_true")
    q.add_argument("--max_lines", type=int, default=40)
    a = p.parse_args()
    {"decomp": cmd_decomp, "ztyped": cmd_ztyped, "solve": cmd_solve, "build": cmd_build, "zerocall": cmd_zerocall, "fit": cmd_fit}[a.cmd](a)


if __name__ == "__main__":
    main()
