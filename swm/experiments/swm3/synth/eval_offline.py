"""Steps 3 and 5: apply synthesised programs to the RECORDED test episodes (inside the VM; sandboxed execution).

Per program and test request, two inputs: the lookups as recorded in the program's own stream ("own facts"), and the
union of the lookups any recorded stream made on that request ("merged facts": what a system that lets the program
ask for its lookups would have). Two ways of judging:
  proxy   -- only that stream's own graded test decision: on a known-correct episode (it scored 100) does the program
             return the same decision; on a known-wrong one (0) does it return the same wrong decision or another;
  oracle  -- the decisions that scored 100 on that request in ANY recorded stream (every test request has one):
             the program's output is right exactly when it is one of them.
Writes <out>/eval_rows.json (one row per program) and <out>/eval_detail.json (per program and test request;
no request text), and prints the tables that go into RESULTS.md.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from swm2.synth import execbox  # noqa: E402
from swm2.synth import suite as S  # noqa: E402

BASE = HERE.parents[4] / "_synth"


def pct(xs: list) -> float | None:
    return round(100 * sum(1 for x in xs if x) / len(xs), 1) if xs else None


def run(src: str, cases: list[dict]) -> list[str | None]:
    res = execbox.run_program(src, [c["request"] for c in cases])
    return [None if "err" in r else S.canon(r.get("out")) for r in res]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--programs", default=str(BASE / "programs"))
    p.add_argument("--suites", default=str(BASE / "suites"))
    p.add_argument("--out", default=str(BASE / "eval"))
    a = p.parse_args()
    rows, detail = [], {}
    suites: dict[str, dict] = {}
    for f in sorted(glob.glob(a.programs + "/*.json")):
        pr = json.loads(Path(f).read_text())
        if not pr.get("program"):
            continue
        obj = suites.setdefault(pr["suite"], json.loads((Path(a.suites) / f"{pr['suite']}.json").read_text()))
        oracle = {c["request"]["text"]: c for c in obj["test_oracle"]}
        own = obj["test_own"]
        out_own = run(pr["program"], own)
        out_mrg = run(pr["program"], [oracle[c["request"]["text"]] for c in own])
        det = []
        for c, do, dm in zip(own, out_own, out_mrg):
            text = c["request"]["text"]
            o = oracle[text]
            live = obj["live_test"].get(text) or {}
            det.append({"ref": (c["meta"]["refs"] or [None])[0] if pr["stream"] != "pooled" else o["id"],
                        "task": o["id"], "cat": o["meta"]["cat"], "multi": o["meta"]["multi"],
                        "live_score": live.get("score"), "live_decision": live.get("decision"),
                        "own": do, "merged": dm, "own_right": do in o["ok"], "merged_right": dm in o["ok"],
                        "own_known_bad": do in o["bad"], "oracle_ok": o["ok"],
                        "n_lookups_own": len(c["request"]["lookups"]), "n_lookups_merged": len(o["request"]["lookups"])})
        key = Path(f).stem
        detail[key] = det
        row = {"program": key, "scenario": pr["scenario"], "stream": pr["stream"], "model": pr["model"],
               "seed": pr["seed"], "consistent": pr["consistent"], "iters": len(pr["iters"]),
               "residual": len(pr.get("residual") or []), "loc": pr.get("loc"), "cost": pr.get("cost_usd"),
               "n_cases": pr.get("n_cases"), "stop": pr.get("stop")}
        for name, sel in (("all", lambda d: True), ("hidden", lambda d: d["cat"] == "hidden"),
                          ("fs", lambda d: d["cat"] != "hidden"), ("single", lambda d: not d["multi"]),
                          ("multi", lambda d: d["multi"]),
                          ("hidden_single", lambda d: d["cat"] == "hidden" and not d["multi"]),
                          ("hidden_multi", lambda d: d["cat"] == "hidden" and d["multi"])):
            ds = [d for d in det if sel(d)]
            row[f"n_{name}"] = len(ds)
            row[f"oracle_own_{name}"] = pct([d["own_right"] for d in ds])
            row[f"oracle_merged_{name}"] = pct([d["merged_right"] for d in ds])
            if pr["stream"] != "pooled":
                row[f"live_{name}"] = pct([d["live_score"] == 100 for d in ds])
                kc = [d for d in ds if d["live_score"] == 100]
                kw = [d for d in ds if d["live_score"] == 0]
                row[f"kc_n_{name}"], row[f"kc_same_{name}"] = len(kc), pct([d["own"] == d["live_decision"] for d in kc])
                row[f"kw_n_{name}"] = len(kw)
                row[f"kw_diff_{name}"] = pct([d["own"] != d["live_decision"] for d in kw])
                row[f"kw_diff_right_{name}"] = pct([d["own_right"] for d in kw])
        rows.append(row)
        print(key, "| consistent", row["consistent"], "iters", row["iters"], "| oracle own H/FS",
              row["oracle_own_hidden"], row["oracle_own_fs"], "| merged H/FS", row["oracle_merged_hidden"],
              row["oracle_merged_fs"], "| live H/FS", row.get("live_hidden"), row.get("live_fs"), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_rows.json").write_text(json.dumps(rows, indent=1))
    (out / "eval_detail.json").write_text(json.dumps(detail))

    # ---------------------------------------------------------------- ensembles (step 5)
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["scenario"], r["stream"], r["model"])].append(r["program"])
    ens = []
    for (sc, stream, model), keys in sorted(groups.items()):
        if len(keys) < 3:
            continue
        for mode in ("own", "merged"):
            n = len(detail[keys[0]])
            una_r, split_r, vote_r, una_cat = [], [], [], collections.Counter()
            for i in range(n):
                outs = [detail[k][i][mode] for k in keys]
                ok = detail[keys[0]][i]["oracle_ok"]
                top, cnt = collections.Counter(outs).most_common(1)[0]
                vote_r.append(top in ok)
                (una_r if cnt == len(keys) else split_r).append(top in ok)
                una_cat[(detail[keys[0]][i]["cat"], cnt == len(keys))] += 1
            ens.append({"scenario": sc, "stream": stream, "model": model, "mode": mode, "k": len(keys), "n": n,
                        "unanimous": len(una_r), "unanimous_right": pct(una_r), "split": len(split_r),
                        "split_vote_right": pct(split_r), "vote_right": pct(vote_r),
                        "member_right_mean": round(statistics.mean(
                            pct([d[f"{mode}_right"] for d in detail[k]]) for k in keys), 1),
                        "hidden_unanimous": una_cat[("hidden", True)], "hidden_split": una_cat[("hidden", False)]})
            print("ENSEMBLE", json.dumps(ens[-1]))
    (out / "ensembles.json").write_text(json.dumps(ens, indent=1))


if __name__ == "__main__":
    main()
