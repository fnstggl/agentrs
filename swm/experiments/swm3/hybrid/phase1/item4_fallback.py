"""Item 4 (WASTED FALLBACK): recover the full-generation programs of the part-engine runs from the model call logs,
re-verify them on the demonstrations (sandbox), and measure what they contain that the engine never stores.

  - every fallback call is matched to its task by the exact prompt (task_text of the task's demos + test inputs);
  - the program of each reply (solve.program_of) is re-run on the demos; the verified programs are the ones the
    engine returned and then discarded (decompose.py:256-265; ca100.cmd_pe_online merges only part-library entries);
  - reusable structure in them, measured three ways:
      (a) whole-program transfer: each verified fallback program run on the demos of every other task of the
          262-task selection; counts other tasks it solves (and, prequentially, LATER stream tasks);
      (b) recurring helper functions: every def other than transform, masked (literals -> K, identifiers alpha-
          renamed); classes that occur in the programs of >= 2 different tasks;
      (c) object structure: programs that compute connected components (stack/queue flood fill over neighbour
          offsets) and branch per component -- the selection/action structure the part library is meant to hold.
  - also: prompt contents (number of test inputs shown), truncated replies (finish = max_tokens).
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
from concurrent.futures import ThreadPoolExecutor

from p1common import CA, jsonl, run_programs, save, sel, tasks

from swm2.cl.solve import program_of, task_text

RUNS = {  # record file -> call-log directory of the FULL-effort chat, tests shown in the fallback prompt
    "pe_online": ("pe_online.jsonl", "ca100_pe_online_full"),
    "pe2_exp_held_B": ("pe2_exp_held_B.jsonl", "ca100_pe_pe2_exp_held_B_full"),
    "pe2_exp_held_C": ("pe2_exp_held_C.jsonl", "ca100_pe_pe2_exp_held_C_full"),
    "pe2_empty_held_B": ("pe2_empty_held_B.jsonl", "ca100_pe_pe2_empty_held_B_full"),
    "pe2_empty_held_C": ("pe2_empty_held_C.jsonl", "ca100_pe_pe2_empty_held_C_full"),
}


def calls_by_task(logdir: str, tids: list[str]) -> tuple[dict, dict]:
    T = tasks()
    key = {}
    for t in tids:
        tr = T[t]["train"]
        tests = [x for x, _ in T[t]["test"]]
        key[task_text(tr, tests)] = (t, 10)
        key[task_text(tr, tests[:2])] = (t, 2)
    by = collections.defaultdict(list)
    meta = collections.Counter()
    p = CA / logdir / "calls.jsonl"
    if not p.exists():
        return {}, {"missing_log": str(p)}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        u = r["messages"][1]["content"] if len(r["messages"]) > 1 else ""
        hit = key.get(u)
        if hit is None:
            meta["unmatched"] += 1
            continue
        meta[f"tests_shown_{hit[1]}"] += 1
        meta[f"finish_{r['finish']}"] += 1
        by[hit[0]].append(r)
    return by, dict(meta)


def verify(prog: str, pairs: list) -> bool:
    res = run_programs([prog], [x for x, _ in pairs], wall_s=60, call_s=8.0)[0]
    return all(e is None and g == y for (g, e), (_, y) in zip(res, pairs))


class _Mask(ast.NodeTransformer):
    def __init__(self):
        self.map = {}

    def _n(self, n):
        if n in dir(__builtins__):
            return n
        return self.map.setdefault(n, f"v{len(self.map)}")

    def visit_Constant(self, node):
        if isinstance(node.value, (int, float, str)) and not isinstance(node.value, bool):
            return ast.copy_location(ast.Name(id="K", ctx=ast.Load()), node)
        return node

    def visit_Name(self, node):
        node.id = self._n(node.id)
        return node

    def visit_arg(self, node):
        node.arg = self._n(node.arg)
        node.annotation = None
        return node

    def visit_FunctionDef(self, node):
        node.name = self._n(node.name)
        self.generic_visit(node)
        return node


def helpers(prog: str) -> list[tuple[str, str]]:
    try:
        t = ast.parse(prog)
    except SyntaxError:
        return []
    out = []
    for n in ast.walk(t):
        if isinstance(n, ast.FunctionDef) and n.name != "transform":
            m = _Mask().visit(ast.parse(ast.unparse(n)))
            out.append((n.name, ast.unparse(m)))
    return out


def object_structure(prog: str) -> dict:
    """heuristics on the AST: flood-fill component extraction and per-component branching"""
    try:
        t = ast.parse(prog)
    except SyntaxError:
        return {"components": False, "per_component_branch": False}
    src = prog
    offs = sum(src.count(s) for s in ("(1, 0)", "(-1, 0)", "(0, 1)", "(0, -1)", "dr, dc", "di, dj", "dx, dy"))
    pops = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("pop", "popleft")
               for n in ast.walk(t))
    whiles = any(isinstance(n, ast.While) for n in ast.walk(t))
    comp = bool(offs and pops and whiles)
    branch = False
    for n in ast.walk(t):
        if isinstance(n, ast.For):
            if any(isinstance(m, ast.If) for m in ast.walk(n)) and any(isinstance(m, ast.Subscript) and isinstance(m.ctx, ast.Store) for m in ast.walk(n)):
                branch = True
    return {"components": comp, "per_component_branch": comp and branch}


TRANSFER = r'''
def _run(g):
    return transform(g)
'''


def transfer(progs: dict, targets: list[str]) -> dict:
    """whole-program transfer: for each program, the set of target tasks whose 3 demos it reproduces exactly."""
    T = tasks()
    grids, owner = [], []
    for t in targets:
        for x, _ in T[t]["train"]:
            grids.append(x)
            owner.append(t)

    def one(item):
        tid, prog = item
        ok = collections.defaultdict(int)
        for i in range(0, len(grids), 200):
            res = run_programs([prog], grids[i:i + 200], wall_s=300, call_s=3.0, mem_mb=256)[0]
            for (g, e), t, j in zip(res, owner[i:i + 200], range(i, i + 200)):
                if e is None and g == T[t]["train"][j - owner.index(t)][1]:
                    ok[t] += 1
        return tid, sorted(t for t, c in ok.items() if c == 3 and t != tid)
    with ThreadPoolExecutor(max_workers=3) as ex:
        return dict(ex.map(one, list(progs.items())))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_transfer", action="store_true")
    a = ap.parse_args()
    T, S = tasks(), sel()
    out = {}
    allprogs = {}
    for run, (recf, logdir) in RUNS.items():
        recs = {r["tid"]: r for r in jsonl(recf)}
        by, meta = calls_by_task(logdir, list(recs))
        fb = [t for t, r in recs.items() if r["path"] == "full"]
        info = {"tasks": len(recs), "fallback_tasks": len(fb), "fallback_verified_in_record": sum(recs[t]["verified"] for t in fb),
                "fallback_all_right": sum(all(recs[t]["right"]) for t in fb), "call_meta": meta,
                "fallback_tasks_with_calls": sum(1 for t in fb if by.get(t))}
        progs = {}
        nver = 0
        for t in fb:
            cands = [program_of(r["reply"]) for r in by.get(t, [])]
            cands = [c for c in cands if c]
            ver = [c for c in cands if verify(c, T[t]["train"])]
            nver += bool(ver)
            if ver:
                progs[t] = sorted(ver, key=len)[0]  # the engine keeps the shortest verified program
        info["recovered_verified_programs"] = len(progs)
        info["record_verified_but_not_recovered"] = [t for t in fb if recs[t]["verified"] and t not in progs]
        info["recovered_but_record_unverified"] = [t for t in progs if not recs[t]["verified"]]
        info["usd_fallback_tasks"] = round(sum(recs[t]["usd"] for t in fb), 4)
        os_ = [object_structure(p) for p in progs.values()]
        info["programs_with_components"] = sum(o["components"] for o in os_)
        info["programs_with_per_component_branch"] = sum(o["per_component_branch"] for o in os_)
        info["mean_lines"] = round(sum(len(p.splitlines()) for p in progs.values()) / max(1, len(progs)), 1)
        out[run] = info
        for t, p in progs.items():
            allprogs[(run, t)] = p
        print(run, json.dumps(info), flush=True)
    # recurring helpers across tasks (all runs pooled; a task counts once)
    cls = collections.defaultdict(set)
    nh = 0
    for (run, t), p in allprogs.items():
        for name, m in helpers(p):
            cls[m].add(t)
            nh += 1
    rec = sorted(((len(v), k) for k, v in cls.items() if len(v) >= 2), reverse=True)
    out["helpers"] = {"programs": len(allprogs), "helper_defs": nh, "helper_classes": len(cls),
                      "classes_in_ge2_tasks": len(rec), "tasks_covered_by_recurring": len({t for _, k in rec for t in cls[k]}),
                      "top_recurring_sizes": [n for n, _ in rec[:15]]}
    # stream-only: does a fallback program ever solve another task (and a LATER stream task)?
    if not a.no_transfer:
        targets = list(dict.fromkeys(S["exp"] + S["held_B"] + S["held_C"] + S["stream"]))
        progs = {t: p for (run, t), p in allprogs.items() if run == "pe_online"}
        tr = transfer(progs, targets)
        pos = {t: i for i, t in enumerate(S["stream"])}
        later = {t: [u for u in v if u in pos and pos[u] > pos[t]] for t, v in tr.items()}
        out["transfer_pe_online"] = {"programs": len(tr), "solve_another_task": sum(bool(v) for v in tr.values()),
                                     "pairs": sum(len(v) for v in tr.values()),
                                     "solve_a_later_stream_task": sum(bool(v) for v in later.values()),
                                     "later_stream_tasks_covered": len({u for v in later.values() for u in v}),
                                     "examples": {t: v for t, v in list(tr.items()) if v}}
        # would those later tasks have been fallbacks? (coverage the discarded programs could have added)
        recs = {r["tid"]: r for r in jsonl("pe_online.jsonl")}
        cov = {u for v in later.values() for u in v}
        out["transfer_pe_online"]["later_covered_that_were_fallback"] = sum(recs[u]["path"] == "full" for u in cov)
        print(json.dumps(out["transfer_pe_online"], indent=1)[:3000])
    save("item4_fallback.json", out)
    print(json.dumps(out["helpers"], indent=1))


if __name__ == "__main__":
    main()
