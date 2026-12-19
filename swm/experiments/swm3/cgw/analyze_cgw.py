"""CGW analysis (PREREG): per instance (solved, charge, calls, usd) and per call (re-run in the sandbox on the
examples the instance bought and on its test input: consistent, correct); arms paired by family; the crossover
contrast MATCHED - UNMATCHED (E1 on S1 families and E2 on S2 families vs the other way round).

    analyze_cgw.py --arm A=runA1,runA2 --arm E1=... --arm E2=... [--arm G1=... --arm G2=...] --out results/...json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "transfer"))
import common  # noqa: E402,F401

from swm2.carc.learner import extract_program  # noqa: E402
from swm2.carc.sandbox import run_programs  # noqa: E402
from worlds import instance  # noqa: E402
sys.path.insert(0, str(HERE / "review"))
from design_v2 import design_checked as design  # noqa: E402

OUT = Path("/home/user/carc/cgw")


def boot(d, n=4000, seed=0):
    if not d:
        return [None, None]
    r = random.Random(seed)
    ms = sorted(sum(r.choice(d) for _ in d) / len(d) for _ in range(n))
    return [round(ms[int(0.025 * n)], 4), round(ms[int(0.975 * n) - 1], 4)]


def load(runs: list[str], fams: dict, lib: str = "", mlib: dict | None = None) -> list[dict]:
    rows = []
    for run in runs:
        d = OUT / run
        recs = [json.loads(x) for x in (d / "records.jsonl").read_text().splitlines() if x.strip()]
        calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines() if x.strip()] \
            if (d / "calls.jsonl").exists() else []
        trace = [json.loads(x) for x in (d / "trace.jsonl").read_text().splitlines() if x.strip()]
        tr = {t["step"]: t for t in trace}
        by = defaultdict(list)
        for c in calls:
            by[(c.get("ctx") or {}).get("step")].append(c)
        for r in recs:
            f = fams[r["fid"]]
            seed = 1000 + r.get("rep", 0)
            tin, tout = instance(f, 10_000 + seed)
            demos = [instance(f, 20_000 + seed * 100 + k) for k in range(8)]
            npos = tr.get(r["step"], {}).get("n_pos", r["demos"])
            sub = demos[:max(1, npos)]
            progs = []
            for c in by.get(r["step"], []):
                p = extract_program(c.get("reply") or "")
                first = next((m["content"] for m in c["messages"] if m["role"] == "user"), "")
                shown = re.findall(r"^- (mech\d+) \(", first, re.M) if first.startswith("MECHANISMS") else []
                extra = "\n\n".join((mlib or {}).get(a, "") for a in shown)
                progs.append("\n\n".join(x for x in (lib, extra, p) if x) if p else
                             "def transform(grid):\n    raise ValueError('none')")
            ok = cons = 0
            helper_calls = 0
            if progs:
                res = run_programs(progs, [q[0] for q in sub] + [tin])
                for outs in res:
                    cn = all(e is None and g == q[1] for (g, e), q in zip(outs[:-1], sub))
                    cons += cn
                    ok += cn and outs[-1][1] is None and outs[-1][0] == tout
            path = tr.get(r["step"], {}).get("path", [])
            rows.append({**r, "n_calls_logged": len(progs), "cons": cons, "ok": ok,
                         "transfer": "transfer" in path, "mechanism": "mechanism" in path})
    return rows


def per_family(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["fid"]].append(r)
    out = {}
    for f, rs in by.items():
        n = sum(r["n_calls_logged"] for r in rs)
        out[f] = {"solved": sum(r["solved"] for r in rs) / len(rs), "charge": sum(r["charge"] for r in rs) / len(rs),
                  "calls": sum(r["calls"] for r in rs) / len(rs), "usd": sum(r["usd"] for r in rs) / len(rs),
                  "p_correct": (sum(r["ok"] for r in rs) / n) if n else 0.0,
                  "p_consistent": (sum(r["cons"] for r in rs) / n) if n else 0.0,
                  "transfer": sum(r["transfer"] for r in rs) / len(rs),
                  "mechanism": sum(r["mechanism"] for r in rs) / len(rs), "reps": len(rs)}
    return out


METRICS = ("solved", "charge", "calls", "p_correct", "p_consistent", "usd", "transfer", "mechanism")


def contrast(x: dict, y: dict, fids: list[str]) -> dict:
    out = {"families": len([f for f in fids if f in x and f in y])}
    for m in METRICS:
        d = [x[f][m] - y[f][m] for f in fids if f in x and f in y]
        out[m] = {"diff": round(sum(d) / len(d), 4) if d else None, "ci95": boot(d),
                  "up": sum(v > 0 for v in d), "down": sum(v < 0 for v in d)}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--state", action="append", default=[], help="LABEL@WORLD=state.json (helpers defined for its programs)")
    p.add_argument("--gml", action="append", default=[], help="LABEL@WORLD=mechs.json")
    p.add_argument("--out", default="")
    a = p.parse_args()
    from swm2.carc.stores import CarcStores
    from swm2.gml.mechanisms import MechanismStore, library_entry
    worlds = {}

    def fam_table(w: int) -> dict:
        if w not in worlds:
            worlds[w] = {f.fid: f for fs in design(w).values() for f in fs}
        return worlds[w]
    libs = {k: CarcStores(json.loads(Path(v).read_text())["stores"]).lib_source() for k, v in (s.split("=") for s in a.state)}
    mlibs = {k: {m["alias"]: library_entry(m["alias"], m["code"]) for m in MechanismStore(json.loads(Path(v).read_text())).mechs()}
             for k, v in (s.split("=") for s in a.gml)}
    # --arm LABEL@WORLD=run1,run2 ; families are keyed "WORLD:fid" so that both design worlds pool
    arms: dict[str, dict] = {}
    fams = {}
    for spec in a.arm:
        lw, runs = spec.split("=", 1)
        lab, w = lw.split("@")
        w = int(w)
        table = fam_table(w)
        pf = per_family(load(runs.split(","), table, libs.get(lw, ""), mlibs.get(lw)))
        arms.setdefault(lab, {}).update({f"{w}:{k}": v for k, v in pf.items()})
        fams.update({f"{w}:{k}": v for k, v in table.items()})
    test = [f for f, v in fams.items() if v.kind in ("comp", "param")]
    res = {"arms": {}, "contrasts": {}}
    for lab, pf in arms.items():
        res["arms"][lab] = {m: round(sum(pf[f][m] for f in pf) / len(pf), 4) for m in METRICS} | {"families": len(pf)}
        for kind in ("comp", "param"):
            sel = [f for f in pf if fams[f].kind == kind]
            res["arms"][lab][kind] = {m: round(sum(pf[f][m] for f in sel) / max(1, len(sel)), 4) for m in METRICS}
    S1 = [f for f in test if fams[f].set == "S1"]
    S2 = [f for f in test if fams[f].set == "S2"]
    for g1, g2 in (("E1", "E2"), ("G1", "G2")):
        if g1 in arms and g2 in arms:
            matched = {**{f: arms[g1][f] for f in S1 if f in arms[g1]}, **{f: arms[g2][f] for f in S2 if f in arms[g2]}}
            unmatched = {**{f: arms[g2][f] for f in S1 if f in arms[g2]}, **{f: arms[g1][f] for f in S2 if f in arms[g1]}}
            for kind in ("all", "comp", "param", "S1", "S2"):
                sel = [f for f in test if kind == "all" or fams[f].kind == kind or fams[f].set == kind]
                res["contrasts"][f"{g1[0]}matched-{g1[0]}unmatched/{kind}"] = contrast(matched, unmatched, sel)
                if "A" in arms:
                    res["contrasts"][f"{g1[0]}matched-A/{kind}"] = contrast(matched, arms["A"], sel)
                    res["contrasts"][f"{g1[0]}unmatched-A/{kind}"] = contrast(unmatched, arms["A"], sel)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
