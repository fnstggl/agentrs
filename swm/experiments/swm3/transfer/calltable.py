"""One row per model proposal of every frozen held-out run (experimenter-only measurement; free: sandbox only).

Each logged reply's program is re-run on the instance's example pairs and test input; the true test output is read
from the benchmark registry by the EXPERIMENTER (never shown to a learner). Numbers only (no grids, no code) go to
$CARC_WORK/analysis/calltable.jsonl, which stays on the container disk because rows are keyed by task.

Row: arm, run, rep, fam (ordinal in the selection), step, model, purpose, conv (conversation id within the instance),
round (1 = first message of a conversation), order (call index within the instance), prompt flags (knowledge,
related, mechanisms, reading), n_pos, program facts (has, lines, chars, numeric literals, branches, loops, refs to
len(grid)), per-pair exact flags and pair_scores, errors, consistent, test: valid, shape_ok, score, correct.

    calltable.py [--select D24] [--workers 4]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401

WORK = Path(os.environ["CARC_WORK"])
ARMS = {"tA": "A", "tB": "B", "tBnr": "B_noR3", "tRexp": "R_exp", "tRgen": "R_gen", "tAx": "A_esc", "tBx": "B_esc"}


def prog_facts(prog: str | None) -> dict:
    if not prog:
        return {"has_prog": False}
    f = {"has_prog": True, "lines": len(prog.splitlines()), "chars": len(prog)}
    try:
        tree = ast.parse(prog)
        nums = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, int)
                and not isinstance(n.value, bool)]
        f["int_literals"] = len(nums)
        f["big_literals"] = sum(1 for n in nums if abs(n.value) > 2)
        f["branches"] = sum(isinstance(n, ast.If) for n in ast.walk(tree))
        f["loops"] = sum(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree))
        f["funcs"] = sum(isinstance(n, ast.FunctionDef) for n in ast.walk(tree))
        f["parse_ok"] = True
    except SyntaxError:
        f["parse_ok"] = False
    f["uses_len"] = len(re.findall(r"len\(", prog))
    return f


def one_run(args) -> list[dict]:
    run, data, lib = args
    from swm2.carc.learner import extract_program
    from swm2.carc.sandbox import run_programs
    from swm2.gml.mechanisms import pair_score
    d = WORK / run
    if not (d / "calls.jsonl").exists():
        return []
    recs = {json.loads(x)["step"]: json.loads(x) for x in (d / "records.jsonl").read_text().splitlines() if x.strip()}
    trace = {json.loads(x)["step"]: json.loads(x) for x in (d / "trace.jsonl").read_text().splitlines() if x.strip()}
    calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines() if x.strip()]
    tagged = all("step" in (c.get("ctx") or {}) for c in calls)
    blocks: dict[int, list] = {}
    if tagged:
        for c in calls:
            blocks.setdefault(c["ctx"]["step"], []).append(c)
    else:
        i = 0
        for st in sorted(recs):
            r = recs[st]["resources"]
            n = int(r.get("llm_calls", 0) + r.get("strong_calls", 0))
            blocks[st], i = calls[i:i + n], i + n
    prefix = re.match(r"(t[A-Za-z]+)_r(\d)", run)
    arm, rep = ARMS.get(prefix.group(1), prefix.group(1)), int(prefix.group(2))
    rows = []
    for st, rec in recs.items():
        fam, (pairs, tin, tout) = data[rec["task_id"]]
        npos = trace[st]["n_pos"]
        sub = pairs[:npos]
        blk = blocks.get(st, [])
        progs, metas = [], []
        convs: dict[str, int] = {}
        for k, c in enumerate(blk):
            users = [m["content"] for m in c["messages"] if m["role"] == "user"]
            first = users[0] if users else ""
            cid = convs.setdefault(hashlib.sha1(first.encode()).hexdigest()[:10], len(convs))
            prog = extract_program(c.get("reply") or "")
            seen = sorted({int(k) for u in users for k in re.findall(r"Example (\d+) input", u)})
            metas.append({"arm": arm, "run": run, "rep": rep, "fam": fam, "step": st, "solved": bool(rec["solved"]),
                          "model": "opus" if "opus" in (c.get("model") or "") else "haiku",
                          "purpose": c.get("purpose"), "conv": cid, "round": len(users), "order": k,
                          "finish": c.get("finish"), "completion_tokens": (c.get("usage") or {}).get("completion"),
                          "kn": "KINDS OF RULE" in first or "HELPERS --" in first,
                          "rel": "VERIFIED PROGRAMS of earlier" in first, "mech": first.startswith("MECHANISMS"),
                          "reading": first.startswith("READING"), "n_pos": npos, "n_pairs_known": len(pairs),
                          "n_avail": (max(seen) if seen else npos), "n_shown": len(seen),
                          **prog_facts(prog)})
            src = (lib.get(arm, "") + "\n\n" + prog) if prog else "def transform(grid):\n    raise ValueError('none')"
            progs.append(src)
        if not progs:
            continue
        res = run_programs(progs, [p[0] for p in sub] + [tin])
        for m, outs in zip(metas, res):
            exact = [e is None and g == p[1] for (g, e), p in zip(outs[:npos], sub)]
            scores = [pair_score(p[0], p[1], g if e is None else None) for (g, e), p in zip(outs[:npos], sub)]
            errs = [e for g, e in outs[:npos] if e is not None]
            g, e = outs[-1]
            na = min(m["n_avail"], npos)
            m.update(consistent_avail=all(exact[:na]) and na > 0,
                     correct_avail=bool(all(exact[:na]) and na > 0 and e is None and g == tout), pair_exact=exact, pair_scores=[round(x, 3) for x in scores], n_exact=sum(exact),
                     mean_score=round(sum(scores) / len(scores), 3) if scores else 0.0,
                     err_kind=(errs[0].split(":")[0][:40] if errs else None), consistent=all(exact) and bool(exact),
                     test_valid=e is None, test_shape_ok=(e is None and len(g) == len(tout) and len(g[0]) == len(tout[0])),
                     test_score=round(pair_score(tin, tout, g if e is None else None), 3),
                     correct=bool(all(exact) and e is None and g == tout), right_output=bool(e is None and g == tout),
                     test_out_key=(hashlib.sha1(json.dumps(g).encode()).hexdigest()[:10] if e is None else None))
            rows.append(m)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--select", default="D24")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    from frozen_eval import selection
    from proposals import instance_data
    from swm2.carc.stores import CarcStores
    order = {t: i for i, t in enumerate(selection(a.select))}
    raw = instance_data(a.select)
    data = {t: (order[t], v) for t, v in raw.items()}
    lib_b = CarcStores(json.loads((WORK / "f200r_ours" / "final-state.json").read_text())["stores"]).lib_source()
    lib = {"B": lib_b, "B_noR3": lib_b, "B_esc": lib_b}
    runs = sorted(d.name for d in WORK.iterdir() if d.is_dir() and re.match(r"t[A-Za-z]+_r\d_p\d$", d.name))
    out_dir = WORK / "analysis"
    out_dir.mkdir(exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(one_run, [(run, data, lib) for run in runs]):
            rows += r
    with (out_dir / "calltable.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "rows from", len(runs), "runs ->", out_dir / "calltable.jsonl")


if __name__ == "__main__":
    main()
