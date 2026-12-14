"""Aggregate tables from the evaluation files (host; no execution of programs). Writes
results/swm3/synth/aggregate.json and prints markdown tables."""
from __future__ import annotations

import collections
import glob
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
BASE = HERE.parents[4] / "_synth"
DST = HERE.parents[3] / "results/swm3/synth"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 1) if xs else None


def mn(xs):
    xs = [x for x in xs if x is not None]
    return round(min(xs), 1) if xs else None


def progs(d: str) -> list[dict]:
    return [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(BASE / d / "*.json")))]


def synth_table(ps: list[dict]) -> list[dict]:
    g = collections.defaultdict(list)
    for p in ps:
        g[(p["scenario"], "pooled" if p["stream"] == "pooled" else "single", p["model"].split("-")[1])].append(p)
    out = []
    for (sc, kind, model), xs in sorted(g.items()):
        its = [len(p["iters"]) for p in xs]
        out.append({"scenario": sc, "suite": kind, "proposer": model, "programs": len(xs),
                    "suites": len({p["suite"] for p in xs}),
                    "consistent": sum(1 for p in xs if p.get("consistent")),
                    "iters_mean": mean(its), "iters_max": max(its),
                    "first_try": sum(1 for p in xs if p.get("consistent") and len(p["iters"]) == 1),
                    "residual_cases_total": sum(len(p.get("residual") or []) for p in xs),
                    "loc_mean": mean([p.get("loc") for p in xs]), "loc_range": [mn([p.get("loc") for p in xs]),
                                                                              max(p.get("loc") or 0 for p in xs)],
                    "cost_mean_usd": round(st.mean(p["cost_usd"] for p in xs), 4),
                    "cost_total_usd": round(sum(p["cost_usd"] for p in xs), 3),
                    "out_tokens_mean": round(st.mean(p["completion_tokens"] for p in xs)),
                    "seconds_mean": round(st.mean(p["seconds"] for p in xs))})
    return out


def eval_table(rows: list[dict], same_as: set[str] | None = None) -> list[dict]:
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if same_as is not None and r["stream"] not in same_as:
            continue
        g[(r["scenario"], "pooled" if r["stream"] == "pooled" else "single", r["model"].split("-")[1])][r["stream"]].append(r)
    out = []
    for (sc, kind, model), streams in sorted(g.items()):
        def agg(key):
            per = [mean([r.get(key) for r in rs]) for rs in streams.values()]
            return {"mean": mean(per), "min_stream": mn(per),
                    "min_program": mn([r.get(key) for rs in streams.values() for r in rs])}
        row = {"scenario": sc, "suite": kind, "proposer": model, "streams": len(streams),
               "programs": sum(len(v) for v in streams.values())}
        for k in ("oracle_own_hidden", "oracle_own_fs", "oracle_merged_hidden", "oracle_merged_fs", "live_hidden",
                  "live_fs", "oracle_own_hidden_single", "oracle_own_hidden_multi", "live_hidden_single",
                  "live_hidden_multi", "oracle_own_single", "oracle_own_multi", "live_single", "live_multi",
                  "oracle_own_all", "live_all",
                  "kc_same_hidden", "kw_diff_hidden", "kw_diff_right_hidden", "kc_same_fs", "kw_diff_fs",
                  "kw_diff_right_fs", "kc_same_single", "kc_same_multi", "kw_diff_single", "kw_diff_multi"):
            row[k] = agg(k)
        any_r = next(iter(streams.values()))[0]
        row["n"] = {k[2:]: any_r[k] for k in any_r if k.startswith("n_") and k != "n_cases"}
        row["kc_n_hidden_mean"] = mean([r.get("kc_n_hidden") for rs in streams.values() for r in rs])
        row["kw_n_hidden_mean"] = mean([r.get("kw_n_hidden") for rs in streams.values() for r in rs])
        out.append(row)
    return out


def md(rows: list[dict], cols: list[tuple[str, str]]) -> str:
    def cell(r, k):
        v = r
        for part in k.split("."):
            v = v.get(part) if isinstance(v, dict) else None
        return "-" if v is None else str(v)
    return "\n".join(["| " + " | ".join(h for h, _ in cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(cell(r, k) for _, k in cols) + " |" for r in rows])


def main() -> None:
    agg: dict = {}
    ps = progs("programs")
    agg["synthesis"] = synth_table(ps)
    print("## synthesis\n" + md(agg["synthesis"], [("scenario", "scenario"), ("suite", "suite"), ("proposer", "proposer"),
          ("programs", "programs"), ("consistent", "consistent"), ("first try", "first_try"), ("iters mean", "iters_mean"),
          ("iters max", "iters_max"), ("residual", "residual_cases_total"), ("loc", "loc_mean"), ("loc range", "loc_range"),
          ("$ / program", "cost_mean_usd"), ("out tok", "out_tokens_mean"), ("s", "seconds_mean")]))
    rows = json.loads((BASE / "eval" / "eval_rows.json").read_text())
    opus_streams = {r["stream"] for r in rows if "opus" in r["model"]}
    cols = [("scenario", "scenario"), ("suite", "suite"), ("proposer", "proposer"), ("streams", "streams"),
            ("programs", "programs"), ("prog Hidden", "oracle_own_hidden.mean"), ("min stream", "oracle_own_hidden.min_stream"),
            ("min prog", "oracle_own_hidden.min_program"), ("live Hidden", "live_hidden.mean"), ("live min", "live_hidden.min_stream"),
            ("prog FS", "oracle_own_fs.mean"), ("FS min", "oracle_own_fs.min_stream"), ("live FS", "live_fs.mean"),
            ("prog H merged", "oracle_merged_hidden.mean"), ("H single", "oracle_own_hidden_single.mean"),
            ("live", "live_hidden_single.mean"), ("H multi", "oracle_own_hidden_multi.mean"), ("live ", "live_hidden_multi.mean")]
    agg["eval_all"] = eval_table(rows)
    print("\n## offline evaluation, all programs\n" + md(agg["eval_all"], cols))
    agg["eval_opus_streams"] = eval_table(rows, opus_streams)
    print("\n## offline evaluation, only the suites Opus was run on\n" + md(agg["eval_opus_streams"], cols))
    pcols = [("scenario", "scenario"), ("proposer", "proposer"), ("known-correct H n", "kc_n_hidden_mean"),
             ("same", "kc_same_hidden.mean"), ("known-wrong H n", "kw_n_hidden_mean"), ("different", "kw_diff_hidden.mean"),
             ("different and right (oracle)", "kw_diff_right_hidden.mean"), ("FS same", "kc_same_fs.mean"),
             ("FS wrong->different", "kw_diff_fs.mean"), ("single same", "kc_same_single.mean"),
             ("multi same", "kc_same_multi.mean"), ("single wrong->diff", "kw_diff_single.mean"),
             ("multi wrong->diff", "kw_diff_multi.mean")]
    print("\n## per-stream proxy (single-stream programs)\n" + md([r for r in agg["eval_all"] if r["suite"] == "single"], pcols))
    ens = json.loads((BASE / "eval" / "ensembles.json").read_text())
    g = collections.defaultdict(list)
    for e in ens:
        g[(e["scenario"], "pooled" if e["stream"] == "pooled" else "single", e["model"].split("-")[1], e["mode"])].append(e)
    agg["ensembles"] = []
    for (sc, kind, model, mode), es in sorted(g.items()):
        n = sum(e["n"] for e in es)
        una = sum(e["unanimous"] for e in es)
        spl = sum(e["split"] for e in es)
        ur = sum(e["unanimous"] * (e["unanimous_right"] or 0) for e in es) / una if una else None
        sr = sum(e["split"] * (e["split_vote_right"] or 0) for e in es) / spl if spl else None
        agg["ensembles"].append({"scenario": sc, "suite": kind, "proposer": model, "facts": mode, "ensembles": len(es),
                                 "k": sorted({e["k"] for e in es}), "test_requests": n, "unanimous": una,
                                 "unanimous_pct": round(100 * una / n, 1), "unanimous_right": None if ur is None else round(ur, 1),
                                 "split": spl, "split_vote_right": None if sr is None else round(sr, 1),
                                 "vote_right": mean([e["vote_right"] for e in es]),
                                 "member_right": mean([e["member_right_mean"] for e in es]),
                                 "hidden_split": sum(e["hidden_split"] for e in es),
                                 "hidden_unanimous": sum(e["hidden_unanimous"] for e in es)})
    print("\n## ensembles\n" + md(agg["ensembles"], [("scenario", "scenario"), ("suite", "suite"), ("proposer", "proposer"),
          ("facts", "facts"), ("ensembles", "ensembles"), ("k", "k"), ("test requests", "test_requests"),
          ("unanimous", "unanimous"), ("%", "unanimous_pct"), ("right when unanimous", "unanimous_right"),
          ("split", "split"), ("plurality right when split", "split_vote_right"), ("vote right", "vote_right"),
          ("member right", "member_right"), ("hidden split", "hidden_split")]))
    f = BASE / "eval_prefix" / "eval_rows.json"
    if f.exists():
        pr = json.loads(f.read_text())
        g2 = collections.defaultdict(list)
        for r in pr:
            g2[(r["scenario"], int(r["stream"].split("@")[1]))].append(r)
        agg["learning_curve"] = [{"scenario": sc, "first_n_serving": n, "streams": len(rs),
                                  "hidden_mean": mean([r["oracle_own_hidden"] for r in rs]),
                                  "hidden_min": mn([r["oracle_own_hidden"] for r in rs]),
                                  "fs_mean": mean([r["oracle_own_fs"] for r in rs]),
                                  "fs_min": mn([r["oracle_own_fs"] for r in rs]),
                                  "consistent": sum(1 for r in rs if r["consistent"])} for (sc, n), rs in sorted(g2.items())]
        print("\n## learning curve\n" + md(agg["learning_curve"], [("scenario", "scenario"), ("first N", "first_n_serving"),
              ("streams", "streams"), ("Hidden mean", "hidden_mean"), ("Hidden min", "hidden_min"), ("FS mean", "fs_mean"),
              ("FS min", "fs_min")]))
    f = BASE / "eval" / "step6.json"
    if f.exists():
        agg["step6"] = json.loads(f.read_text())
    ledger = HERE.parents[3] / "results" / "cost_ledger.jsonl"
    cost = collections.Counter()
    for line in ledger.open():
        if '"synth_' in line:
            r = json.loads(line)
            if str(r.get("run_id", "")).startswith("synth_"):
                cost[r["model"]] += r["cost_usd"]
    agg["cost_usd"] = {k: round(v, 3) for k, v in cost.items()}
    print("\ncost", agg["cost_usd"])
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "aggregate.json").write_text(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
