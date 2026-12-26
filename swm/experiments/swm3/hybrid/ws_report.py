"""Tables for the ws research track (counts only: no grids, no programs of eval tasks).

    python ws_report.py --run smoke            # prints markdown tables from the run's results
Reads swm/results/swm3/hybrid/ws_eval_<run>.json, /home/user/carc/ws/<run>/stream_history.json and stream.jsonl,
and ws_coverage.json. Concept names are used ONLY here (analysis), never by the learner.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

WS = Path("/home/user/carc/ws")
RES = Path(__file__).resolve().parents[3] / "results" / "swm3" / "hybrid"


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def num(x, d=0):
    return "-" if x is None else f"{x:.{d}f}"


def eval_table(run: str) -> str:
    p = RES / f"ws_eval_{run}.json"
    if not p.exists():
        return "(no eval results)"
    d = json.loads(p.read_text())
    rows = ["| ckpt E | split | budget | condition | coverage | acc (all 10) | per-query acc | oracle (any consistent correct) "
            "| precision of selection | median evals to 1st consistent | mean CPU s/task |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]

    def key(k):
        e, s, b, t = k.split("|")
        return (t, s, int(b[1:]), int(e[1:]))
    for k in sorted(d, key=key):
        e, s, b, t = k.split("|")
        v = d[k]
        rows.append(f"| {e[1:]} | {s} | {b[1:]} | {t} | {pct(v['coverage'])} ({v['n_solved']}/{v['n']}) | "
                    f"{pct(v['acc_all10'])} ({v['n_correct']}) | {pct(v['query_acc'])} | {pct(v['oracle'])} | "
                    f"{pct(v['precision_selected'])} | {num(v['median_first_evals_solved'])} | {num(v['mean_cpu'], 2)} |")
    return "\n".join(rows)


def stream_table(run: str) -> str:
    p = WS / run / "stream_history.json"
    if not p.exists():
        return "(no stream history)"
    h = json.loads(p.read_text())
    rows = ["| E | solved in block | corpus size | library size | new abstractions | dreams | recog train CPU s | "
            "sleep CPU s | ranker n (pos) | wall s |", "|---|---|---|---|---|---|---|---|---|---|"]
    for x in h:
        rk = x.get("ranker") or {}
        rows.append(f"| {x['E']} | {x['solved_block']} | {x['corpus']} | {x['lib_size']} | {len(x['new'])} | "
                    f"{x['dreams']} | {num((x.get('recog') or {}).get('cpu'), 1)} | {num(x['sleep_cpu'], 1)} | "
                    f"{rk.get('n', 0)} ({rk.get('pos', '-')}) | {num(x['wall'], 0)} |")
    return "\n".join(rows)


def stream_stats(run: str) -> dict:
    p = WS / run / "stream.jsonl"
    if not p.exists():
        return {}
    rs = [json.loads(l) for l in p.open()]
    T = json.loads((Path("/home/user/carc/ca100") / "tasks.json").read_text())
    by = defaultdict(Counter)
    for r in rs:
        c = T[r.get("tid", r["uid"])]["concept"]
        by[c]["n"] += 1
        by[c]["solved"] += r["solved"]
        by[c]["corpus"] += bool(r["corpus"])
    cpu = [r["cpu"] for r in rs]
    return {"n": len(rs), "solved": sum(r["solved"] for r in rs), "corpus": sum(bool(r["corpus"]) for r in rs),
            "test_correct_selected": sum(r["test_correct_selected"] for r in rs),
            "mean_cpu": sum(cpu) / len(cpu), "max_cpu": max(cpu), "by_concept": {k: dict(v) for k, v in by.items()}}


def abstraction_reuse(run: str, ck: int) -> list:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    from swm2.ws.learner import WakeSleepLearner
    L = WakeSleepLearner.load(WS / run / f"ckpt_E{ck}.pkl.gz")
    rew = L.rewritten_corpus()
    lib = L.library.by_name()

    def uses_trans(e, name):
        """Does expression e use abstraction `name` directly or through another abstraction's body?"""
        from swm2.ws.program import names as _names
        for n in _names(e):
            if n == name:
                return True
            if n in lib and n != name and uses_trans(lib[n].body, name):
                return True
        return False
    out = []
    for a in L.library.items:
        tasks = {t for t, e in rew if uses_trans(e, a.name)}
        out.append({"name": a.name, "args": a.args, "ret": a.ret, "round": a.round, "direct_uses": a.uses,
                    "tasks_using_now_incl_nested": len(tasks), "support_tasks_at_creation": len(a.tasks),
                    "body_size": len(str(a.body).split("'")) // 2})
    return out


def paired(run: str, split: str, B: int, a: tuple, b: tuple) -> dict:
    """Paired comparison of two (ckpt, condition) evals on the same tasks: solved-by-both evals ratio etc."""
    import math

    def load(ck, tag):
        p = WS / run / f"eval_E{ck}_{split}_B{B}_{tag}.jsonl"
        return {r.get("tid", r.get("uid")): r for r in map(json.loads, p.open())}
    A, Bb = load(*a), load(*b)
    both = [t for t in A if A[t]["solved"] and Bb.get(t, {}).get("solved")]
    ratios = [math.log2(Bb[t]["first_evals"] / A[t]["first_evals"]) for t in both
              if A[t]["first_evals"] and Bb[t]["first_evals"]]
    return {"split": split, "B": B, "A": a, "B_": b, "solved_A": sum(r["solved"] for r in A.values()),
            "solved_B": sum(r["solved"] for r in Bb.values()), "solved_both": len(both),
            "only_A": sum(1 for t in A if A[t]["solved"] and not Bb[t]["solved"]),
            "only_B": sum(1 for t in A if Bb[t]["solved"] and not A[t]["solved"]),
            "correct_only_A": sum(1 for t in A if A[t]["correct_all"] and not Bb[t]["correct_all"]),
            "correct_only_B": sum(1 for t in A if Bb[t]["correct_all"] and not A[t]["correct_all"]),
            "median_log2_evals_ratio_B_over_A": (sorted(ratios)[len(ratios) // 2] if ratios else None),
            "mean_log2_evals_ratio_B_over_A": (sum(ratios) / len(ratios) if ratios else None)}


def eval_reuse(run: str, ck: int, split: str, B: int, tag: str = "full") -> dict:
    """How many solved eval tasks' selected programs call a learned abstraction (counts only)."""
    import re
    p = WS / run / f"eval_E{ck}_{split}_B{B}_{tag}.jsonl"
    rs = [json.loads(l) for l in p.open()]
    sol = [r for r in rs if r["solved"]]
    uses = [r for r in sol if re.search(r"\bf\d+\b", r["selected"] or "")]
    return {"split": split, "E": ck, "B": B, "solved": len(sol), "selected_uses_abstraction": len(uses),
            "correct_and_uses_abstraction": sum(r["correct_all"] for r in uses)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="smoke")
    ap.add_argument("--ckpt", type=int, default=64)
    a = ap.parse_args()
    print("## Evaluation\n")
    print(eval_table(a.run))
    print("\n## Stream\n")
    print(stream_table(a.run))
    print("\n", json.dumps(stream_stats(a.run), indent=1))
    try:
        print(json.dumps(abstraction_reuse(a.run, a.ckpt), indent=1))
    except FileNotFoundError:
        pass
    p = RES / "ws_coverage.json"
    if p.exists():
        print("\n## Coverage\n", p.read_text())


if __name__ == "__main__":
    main()
