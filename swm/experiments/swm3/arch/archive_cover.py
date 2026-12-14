"""experiments/swm3/arch/archive_cover.py --db-pre DB --db-post DB --ref F --ref F [--json OUT] <new arm prefix> <base arm prefix>

Post-hoc read-out of an archive arm (round 9), counts only: for every request of the new arm, did the worked
examples it was SHOWN (the system's per-request record; the queries from the run's stored archive, as they stood in
that stage) together read every (entity, field) pair of the benchmark's reference query for the request (read here
for scoring only)? Accuracy of the new arm with and without such cover, and of the base arm on the same requests
(same order and wave: the control for how hard those requests are). Run inside the VM (the stored archives live in
the run directories there).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline_archive as O  # noqa: E402
from swm2.clb.repair import SCHEMA_SQL, parse_schema  # noqa: E402

ROOT = Path(__file__).resolve().parents[3] / "results" / "swm3" / "arch"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-pre", required=True)
    ap.add_argument("--db-post", required=True)
    ap.add_argument("--ref", action="append", default=[])
    ap.add_argument("--runs", default=os.path.expanduser("~/swm/runs/clb"))
    ap.add_argument("--split", type=int, default=20)
    ap.add_argument("--json", default="")
    ap.add_argument("new")
    ap.add_argument("base")
    a = ap.parse_args()
    schemas = {k: parse_schema(O.run_sql(sqlite3.connect(f"file:{p}?mode=ro", uri=True), SCHEMA_SQL)[0])
               for k, p in (("pre", a.db_pre), ("post", a.db_post))}
    refs = {q["question"]: q["sql"] for f in a.ref for q in json.load(open(f))}
    out = {"covered": dict(n=0, new_right=0, base_right=0), "not_covered": dict(n=0, new_right=0, base_right=0),
           "no_examples": dict(n=0, new_right=0, base_right=0), "mean_pair_share": 0.0,
           "by_half": {"1": dict(n=0, covered=0), "2": dict(n=0, covered=0)},
           "examples_shown_by_origin": dict(own_query=0, solver=0, carried=0)}
    tok_n, tok_b = a.new.split("db")[-1].strip("_"), a.base.split("db")[-1].strip("_")
    share = 0.0
    for d in sorted(ROOT.glob(a.new + "*")):
        fs = glob.glob(str(d / "clbench" / "*" / "traces" / "*" / "run_0000.json"))
        arts = glob.glob(str(d / "clbench" / "*" / "traces" / "*" / "artifacts" / "run_0000" / "artifacts.json"))
        bs = glob.glob(str(ROOT / d.name.replace(tok_n, tok_b, 1) / "clbench" / "*" / "traces" / "*" / "run_0000.json"))
        st = sorted(glob.glob(os.path.join(a.runs, f"arch_{d.name}_try*", "stores_*", "state.json")))
        if not (fs and arts and bs and st):
            continue
        r, art, b = json.load(open(fs[0])), json.load(open(arts[0])), json.load(open(bs[0]))
        tests = {t["id"]: t for t in json.load(open(st[-1]))["archive"]["tests"]}
        rows = {str(x["instance_id"]): x for x in art["instances"]}
        base_ok = {str(o["instance_id"]): bool(o["success"]) for o in b["instance_outcomes"]}
        prompts = {}
        for it in r["interactions"]:
            prompts.setdefault(str(it["query"]["instance_id"]), it["query"]["prompt"])
        for n, o in enumerate(r["instance_outcomes"]):
            iid = str(o["instance_id"])
            ref = next((s for q, s in refs.items() if q in prompts.get(iid, "")), None)
            if ref is None or iid not in rows:
                continue
            stage = "post" if n >= a.split else "pre"
            need, _ = O.features(ref, schemas[stage])
            got: set[str] = set()
            ids = (rows[iid].get("arc") or {}).get("examples") or []
            for i in ids:
                t = tests.get(i)
                if not t:
                    continue
                sql = (t.get("old_sql") if stage == "pre" and t.get("old_sql") else t.get("sql")) or t.get("old_sql") or ""
                got |= O.features(sql, schemas[stage])[0]
                out["examples_shown_by_origin"]["carried" if (t.get("carried") and stage == "post") else "own_query" if t["source"] == "accepted" else "solver"] += 1
            k = "no_examples" if not ids else "covered" if need <= got else "not_covered"
            out[k]["n"] += 1
            out[k]["new_right"] += bool(o["success"])
            out[k]["base_right"] += base_ok.get(iid, False)
            share += len(need & got) / max(1, len(need))
            h = out["by_half"]["1" if n < a.split else "2"]
            h["n"] += 1
            h["covered"] += k == "covered"
    n = sum(out[k]["n"] for k in ("covered", "not_covered", "no_examples"))
    out["mean_pair_share"] = round(share / max(1, n), 3)
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
