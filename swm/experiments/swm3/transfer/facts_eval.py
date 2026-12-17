"""Compounding test (COMPOUNDING.md; PREREG amendment 7). Analyzer libraries -> facts -> offline and online tests.

    facts_eval.py build-exp  --out /home/user/carc/facts/lib_exp.json      (from the f200r stream's verified programs)
    facts_eval.py build-gen  --out /home/user/carc/facts/lib_gen.json      (zero-shot, no experience: the control)
    facts_eval.py offline --select D24 --out results/swm3/transfer/facts_offline_D24.json
    facts_eval.py online  --select D24|V24 --n 5 --cap 3 --out results/swm3/transfer/facts_online_<sel>.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from analyze import boot_ci  # noqa: E402
from proposals import instance_data  # noqa: E402
from swm2.gml import facts as FX  # noqa: E402

WORK = Path(os.environ["CARC_WORK"])
FD = Path("/home/user/carc/facts")
STATE = WORK / "f200r_ours" / "final-state.json"


def llm(name: str, cap: float):
    from swm2.carc.budget import GuardedChat
    from swm2.llm_anthropic import AnthropicChat
    inner = AnthropicChat("claude-haiku-5-5", run_id=f"p3x_facts_{name}", run_cap_usd=cap, timeout_s=900.0)
    inner._fallbacks = False
    FD.mkdir(parents=True, exist_ok=True)
    return GuardedChat(inner, common.BUDGET, FD / f"{name}.calls.jsonl", group="p3x_facts", group_cap=float(os.environ.get("FACTS_CAP", "8")))


def cmd_build_exp(a) -> None:
    from swm2.carc.learner import _clip
    st = json.loads(STATE.read_text())["stores"]
    L = llm("build_exp", 0.5)
    progs = [(t, e[0]) for t, e in st["ens"].items() if e]

    def one(tp):
        t, m = tp
        prog = (m.get("lib") or "") + "\n\n" + m["program"] if m.get("lib") else m["program"]
        txt = L.chat([{"role": "system", "content": FX.SYSTEM_EXTRACT},
                      {"role": "user", "content": f"RULE: {m.get('desc', '')}\n\nVERIFIED PROGRAM:\n```python\n{_clip(prog, 160)}\n```"}],
                     purpose="facts_extract", max_tokens=8000).text or ""
        return FX._parse(txt)
    with ThreadPoolExecutor(max_workers=5) as ex:
        cands = [c for cs in ex.map(one, progs) for c in cs]
    lib = FX.admit(cands, list(FX.BASE))
    Path(a.out).write_text(json.dumps({"analyzers": lib, "candidates": len(cands), "programs": len(progs)}, indent=1))
    print(len(progs), "programs,", len(cands), "candidates,", len(lib), "analyzers admitted (incl. base)")


def cmd_build_exp_same(a) -> None:
    from swm2.carc.learner import _clip
    L = llm("build_exp_same", 0.5)
    exps = d24_experience()

    def one(e):
        txt = L.chat([{"role": "system", "content": FX.SYSTEM_EXTRACT},
                      {"role": "user", "content": f"RULE: {e['desc']}\n\nVERIFIED PROGRAM:\n```python\n{_clip(e['program'], 160)}\n```"}],
                     purpose="facts_extract", max_tokens=8000).text or ""
        return FX._parse(txt)
    with ThreadPoolExecutor(max_workers=5) as ex:
        cands = [c for cs in ex.map(one, exps) for c in cs]
    lib = FX.admit(cands, list(FX.BASE))
    Path(a.out).write_text(json.dumps({"analyzers": lib, "candidates": len(cands), "programs": len(exps)}, indent=1))
    print(len(exps), "programs,", len(cands), "candidates,", len(lib), "analyzers admitted (incl. base)")


def cmd_build_gen(a) -> None:
    L = llm("build_gen", 0.5)
    cands = []
    for k in range(a.calls):
        txt = L.chat([{"role": "system", "content": FX.SYSTEM_GENERIC},
                      {"role": "user", "content": "Write the analyzers." + (" Different ones from a previous list: be varied." if k else "")}],
                     purpose="facts_generic", max_tokens=16000).text or ""
        cands += FX._parse(txt)
    lib = FX.admit(cands, list(FX.BASE))
    Path(a.out).write_text(json.dumps({"analyzers": lib, "candidates": len(cands)}, indent=1))
    print(len(cands), "candidates,", len(lib), "analyzers admitted (incl. base)")


def d24_experience() -> list[dict]:
    """The D24 families with a verified correct program in the logs: their program (Opus preferred), rule line, and
    examples + confirmed test pair (what a continual learner holds after solving them)."""
    from oracle_hint import correct_rules  # noqa: F401  (same selection rule as amendment 5)
    from swm2.carc.learner import extract_program, extract_rule
    from frozen_eval import selection
    rows = [json.loads(x) for x in (WORK / "analysis" / "calltable.jsonl").read_text().splitlines()]
    best = {}
    for r in rows:
        if r["correct"]:
            rank = (0 if r["model"] == "opus" else 1, r["order"])
            if r["fam"] not in best or rank < best[r["fam"]][0]:
                best[r["fam"]] = (rank, r["run"], r["step"], r["order"], r["model"])
    order = selection("D24")
    data = instance_data("D24")
    out = []
    for fam, (_, run, step, k, model) in sorted(best.items()):
        calls = [json.loads(x) for x in (WORK / run / "calls.jsonl").read_text().splitlines()]
        tagged = [c for c in calls if (c.get("ctx") or {}).get("step") == step]
        reply = tagged[k]["reply"] if k < len(tagged) else ""
        prog = extract_program(reply or "")
        if not prog:
            continue
        pairs, tin, tout = data[order[fam]]
        out.append({"fam": fam, "program": prog, "desc": extract_rule(reply or ""),
                    "pairs": [list(p) for p in pairs[:5]] + [[tin, tout]]})
    return out


def libraries(match: bool = True, exp_path: str = "") -> dict[str, list]:
    exp = json.loads(Path(exp_path or (FD / "lib_exp.json")).read_text())["analyzers"]
    gen = json.loads((FD / "lib_gen.json").read_text())["analyzers"]
    base = list(FX.BASE)
    if match:                      # size-matched: the larger library is subsampled (seeded) to the smaller's size
        n = min(len(exp), len(gen))
        rng = random.Random("facts-size-match")
        def sub(lib):
            extra = [x for x in lib if x["name"] not in {b["name"] for b in base}]
            return base + (rng.sample(extra, n - len(base)) if len(extra) > n - len(base) else extra)
        exp, gen = sub(exp), sub(gen)
    return {"base": base, "exp": exp, "gen": gen}


def experience_tasks(source: str) -> list[list]:
    if source == "d24":
        return [e["pairs"][:4] for e in d24_experience()]
    st = json.loads(STATE.read_text())["stores"]
    return [[list(p) for p in st["demos"][t][:4]] for t in st["demos"] if len(st["demos"][t]) >= 2]


def background(lib: list[dict], source: str = "stream") -> list[tuple[list, list]]:
    """Analyzer values on the experience tasks' examples (shared by every arm; only the library differs)."""
    tasks = experience_tasks(source)
    grids = [g for ps in tasks for p in ps for g in p]
    vals = FX.run_features([x["code"] for x in lib], grids)
    names = [x["name"] for x in lib]
    out, k = [], 0
    for ps in tasks:
        n = len(ps)
        cols_in = [[v[k + 2 * i] for i in range(n)] for v in vals]
        cols_out = [[v[k + 2 * i + 1] for i in range(n)] for v in vals]
        _, _, spec = FX.expand(names, [ci + co for ci, co in zip(cols_in, cols_out)])
        vin = [[FX.derive(spec, [c[i] for c in cols_in])[j] for i in range(n)] for j in range(len(spec))]
        vout = [[FX.derive(spec, [c[i] for c in cols_out])[j] for i in range(n)] for j in range(len(spec))]
        out.append((vin, vout, spec))
        k += 2 * n
    return out


def task_facts(lib, bg, pairs, tin):
    """-> (feature names, facts, test-input feature values, spec). The derivation spec is decided from the examples
    (inputs and outputs together) and applied identically to every other grid. Background relations are recomputed
    with THIS task's spec so that feature indices are comparable."""
    names = [x["name"] for x in lib]
    grids = [p[0] for p in pairs] + [p[1] for p in pairs] + [tin]
    vals = FX.run_features([x["code"] for x in lib], grids)
    n = len(pairs)
    names2, _, spec = FX.expand(names, [v[:2 * n] for v in vals])
    per = [FX.derive(spec, [v[g] for v in vals]) for g in range(2 * n + 1)]
    vin = [[per[i][j] for i in range(n)] for j in range(len(spec))]
    vout = [[per[n + i][j] for i in range(n)] for j in range(len(spec))]
    bgx = [(rebase(b, spec), rebase(c, spec)) for b, c, s0 in bg_raw(bg)]
    facts = FX.mine(names2, vin, vout, bgx)
    return names2, facts, per[2 * n], spec


def bg_raw(bg):
    return bg


def rebase(raw_cols, spec):
    """Background values are stored per RAW analyzer in the first len(raw) rows; derive this task's features."""
    n_raw = sum(1 for k, _, _ in spec if k == "raw")
    raw = raw_cols[:n_raw]
    m = len(raw[0]) if raw else 0
    return [[FX.derive(spec, [r[i] for r in raw])[j] for i in range(m)] for j in range(len(spec))]


def out_vals(lib, grid, spec):
    vals = FX.run_features([x["code"] for x in lib], [grid])
    return FX.derive(spec, [v[0] for v in vals])


def learn_reliability(lib, bg, max_tasks: int = 25, source: str = "stream") -> "FX.Reliability":
    """On the STREAM's own tasks (experience): mine facts from 2 (and 3) examples, check each fact's prediction on the
    remaining stored examples, and count valid / invalid per fact type. Content-free: types are relation kind +
    analyzer names, never values or task identities."""
    R = FX.Reliability()
    names = [x["name"] for x in lib]
    if source == "d24":
        task_list = [e["pairs"] for e in d24_experience()]
    else:
        st = json.loads(STATE.read_text())["stores"]
        task_list = [[list(p) for p in st["demos"][t]] for t in list(st["demos"])[:max_tasks]]
    for ps in task_list:
        if len(ps) < 3:
            continue
        for k in (2, 3):
            fit, rest = ps[:k], ps[k:k + 4]
            if not rest:
                continue
            names2, facts, _, spec = task_facts(lib, bg, fit, rest[0][0])
            for x, y in rest:
                tv = out_vals(lib, x, spec)
                yv = out_vals(lib, y, spec)
                for f in facts:
                    pr = FX.predict(f, tv)
                    if pr is not None and yv[f["rel"][1]] is not None:
                        R.update(FX.fact_key(f, names2), json.dumps(pr) == json.dumps(yv[f["rel"][1]]))
    return R


def cmd_offline(a) -> None:
    from frozen_eval import selection
    data = instance_data(a.select)
    order = selection(a.select)
    libs = libraries(exp_path=a.exp_lib)
    rows = []
    calls = {}
    for r in rows:
        if r["consistent_avail"] and r.get("test_valid"):
            calls.setdefault(r["fam"], []).append(r)
    res = {"select": a.select, "sizes": {k: len(v) for k, v in libs.items()}}
    for lab, lib in libs.items():
        bg = background(lib, a.source)
        rel = learn_reliability(lib, bg, source=a.source)
        per = []
        for fam, task in enumerate(order):
            pairs, tin, tout = data[task]
            for n_ex in (2, len(pairs[:5])):
                names2, facts, tv, spec = task_facts(lib, bg, pairs[:n_ex], tin)
                tval = out_vals(lib, tout, spec)
                for f in facts:
                    f["p_rel"] = rel.p(FX.fact_key(f, names2))
                for name, sel_f in (("all", facts), ("reliable", [f for f in facts if f["p_rel"] >= a.thr])):
                    preds = [(FX.predict(f, tv), tval[f["rel"][1]], f["p_rel"]) for f in sel_f]
                    pv = [p for p in preds if p[0] is not None]
                    per.append({"fam": fam, "n_ex": n_ex, "filter": name, "facts": len(sel_f), "predictive": len(pv),
                                "valid": sum(json.dumps(p) == json.dumps(t) for p, t, _ in pv),
                                "calib": [[round(q, 2), json.dumps(p) == json.dumps(t)] for p, t, q in pv]})
        res[lab] = {"reliability_types": len(rel.by_type), "per_family": per}
        for n_ex in ("2", "3+"):
            for flt in ("all", "reliable"):
                sel = [p for p in per if ((p["n_ex"] == 2) == (n_ex == "2")) and p["filter"] == flt]
                pred = sum(p["predictive"] for p in sel)
                val = sum(p["valid"] for p in sel)
                res[lab][f"{n_ex}/{flt}"] = {"facts_per_family": round(sum(p["facts"] for p in sel) / max(1, len(sel)), 2),
                                             "predictions": pred, "valid": val,
                                             "validity": round(val / pred, 3) if pred else None}
        print(lab, "types", len(rel.by_type), json.dumps({k: v for k, v in res[lab].items() if "/" in k}), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def cmd_online(a) -> None:
    from frozen_eval import selection
    from swm2.carc.ensemble import SYSTEM, EnsembleCarcLearner
    from swm2.carc.learner import extract_program
    from swm2.carc.sandbox import run_programs
    data = instance_data(a.select)
    order = selection(a.select)
    libs = libraries(exp_path=a.exp_lib)
    L = llm(f"online_{a.select}_{a.source}", a.cap)
    jobs = []
    for lab in a.arms.split(","):
        lib = libs.get(lab)
        bg = background(lib, a.source) if lib else []
        for fam, task in enumerate(order):
            pairs, tin, tout = data[task]
            pairs = pairs[:2]                          # the first wave: the learner holds 2 examples
            E = EnsembleCarcLearner(None, learn=False, learn_knowledge=False)
            w = E._open(NS(step=0, task_id=f"heldout-{fam}", input=tin, demo_requests_used=0, demo_cap=8))
            w.pos = [list(p) for p in pairs]
            base_msg, _ = E._first_message(w, 0, None)
            ftxt = ""
            if lib:
                names2, facts, tv, _ = task_facts(lib, bg, pairs, tin)
                ftxt = FX.render(facts, {x["name"]: x["doc"] for x in lib}, [None] * len(tv), names2)  # 7b: no predictions
            content = (ftxt + "\n\n" + base_msg) if ftxt else base_msg
            for s in range(a.n):
                jobs.append({"lab": lab, "fam": fam, "s": s, "pairs": pairs, "all": data[task][0][:5], "tin": tin,
                             "tout": tout, "facts": bool(ftxt),
                             "msgs": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]})

    def one(j):
        try:
            r = L.chat(j["msgs"], purpose="facts_online", max_tokens=16000)
        except Exception as e:  # noqa: BLE001
            return {"lab": j["lab"], "fam": j["fam"], "error": str(e)[:100]}
        prog = extract_program(r.text or "")
        outs = run_programs([prog or "def transform(grid):\n    raise ValueError('x')"], [p[0] for p in j["all"]] + [j["tin"]])[0]
        cons2 = all(e is None and g == p[1] for (g, e), p in zip(outs[:2], j["pairs"]))
        cons = all(e is None and g == p[1] for (g, e), p in zip(outs[:-1], j["all"]))
        g, e = outs[-1]
        return {"lab": j["lab"], "fam": j["fam"], "facts": j["facts"], "cons2": cons2, "cons": cons,
                "correct": cons and e is None and g == j["tout"], "usd": r.usage.cost_usd}
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(one, jobs))
    ok = [r for r in res if "error" not in r]
    out = {"select": a.select, "n": a.n, "errors": [r["error"] for r in res if "error" in r][:3],
           "usd": round(sum(r["usd"] for r in ok), 4), "arms": {}, "pairs": {}}
    fams = sorted({r["fam"] for r in ok})
    per = {lab: {f: [r for r in ok if r["lab"] == lab and r["fam"] == f] for f in fams} for lab in a.arms.split(",")}
    for lab, pf in per.items():
        v = [sum(r["correct"] for r in rs) / len(rs) for rs in pf.values() if rs]
        out["arms"][lab] = {"p_correct": round(sum(v) / len(v), 4),
                            "p_consistent": round(sum(sum(r["cons"] for r in rs) / len(rs) for rs in pf.values() if rs) / len(v), 4),
                            "families_any_correct": sum(1 for rs in pf.values() if any(r["correct"] for r in rs))}
    for x, y in (("exp", "none"), ("exp", "gen"), ("exp", "base"), ("gen", "none"), ("base", "none")):
        if x not in per or y not in per:
            continue
        d = [sum(r["correct"] for r in per[x][f]) / len(per[x][f]) - sum(r["correct"] for r in per[y][f]) / len(per[y][f])
             for f in fams if per[x][f] and per[y][f]]
        out["pairs"][f"{x}-{y}"] = {"diff": round(sum(d) / len(d), 4), "ci95": boot_ci(d),
                                    "up": sum(v > 0 for v in d), "down": sum(v < 0 for v in d)}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("build-exp", "build-exp-same", "build-gen"):
        q = sub.add_parser(n)
        q.add_argument("--out", required=True)
        q.add_argument("--calls", type=int, default=2)
    q = sub.add_parser("offline")
    q.add_argument("--select", default="D24")
    q.add_argument("--source", default="stream")
    q.add_argument("--exp-lib", default="")
    q.add_argument("--thr", type=float, default=0.6)
    q.add_argument("--out", required=True)
    q = sub.add_parser("online")
    q.add_argument("--select", default="D24")
    q.add_argument("--source", default="stream")
    q.add_argument("--exp-lib", default="")
    q.add_argument("--arms", default="none,base,exp,gen")
    q.add_argument("--n", type=int, default=5)
    q.add_argument("--cap", type=float, default=3.0)
    q.add_argument("--out", required=True)
    a = p.parse_args()
    {"build-exp": cmd_build_exp, "build-exp-same": cmd_build_exp_same, "build-gen": cmd_build_gen, "offline": cmd_offline, "online": cmd_online}[a.cmd](a)


if __name__ == "__main__":
    main()
