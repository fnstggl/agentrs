"""Zero-cost exploration loop: the REAL environment and verifier of one permitted scenario (window 0), the scripted
``ObedientSLBExecutor`` (fixed default decision; obeys the guard) and ONLY the mechanical parts of the learner
(decision table, regions, plans, rules from exploration wins, mechanical combination rules) -- no model anywhere.

    python experiments/swm3/slbfix/fastloop.py --scenario banking_l2 --shuffles 10 [--window 0] [--out file.json]

Per shuffle of the serving order: serve every task once (learning), then the frozen window test. Reported: test
Hidden / Fully Specified, trials spent and won by source, serving position of every win, the regions still unsolved,
decision-stating requests that got a trial (must be 0), and at test the share of tasks where a supported rule
matched and the final decision contradicted it. Categories are read from the harness for the REPORT only.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))

from swm2.envs.slb import SLBDev, slb_is_read  # noqa: E402
from swm2.learner import block as b  # noqa: E402
from swm2.learner import explore as ex  # noqa: E402
from swm2.learner import explore_run as xr  # noqa: E402
from swm2.runtime.loop import run_task  # noqa: E402
from swm2.slb.fakes import ObedientSLBExecutor  # noqa: E402

IS_READ = lambda n, a: slb_is_read(n)  # noqa: E731


def episode(dev, ref, st, llm, *, serving: bool, fill_default: bool = True):
    env, task = dev.make(ref)
    xr.note_tools(st, env.tool_schemas(), IS_READ)
    trace: dict = {}
    guard = xr.make_xguard(st, is_read=IS_READ, instruction=task.instruction, trace=trace, serving=serving,
                           fill_default=fill_default)
    plug = xr.XGuard(guard, IS_READ, st, instruction=task.instruction, budget_tokens=1400, serving=serving, trace=trace)
    ep, _ = run_task(dev.executor(llm), env, task, [plug], max_turns=60, obs_limit=200_000)
    fb = dev.evaluate(ref, env)
    return ep, fb, trace


def run_shuffle(dev, seed: int, window: int, verbose: bool = False) -> dict:
    root = Path(tempfile.mkdtemp(prefix="slbfast_"))
    state: dict = {}
    st = b.state_of(state, create=True)
    st["focus"] = True
    xr.enable(st)
    refs = list(dev.serving_refs(window))
    if seed:
        random.Random(seed).shuffle(refs)
    llm = ObedientSLBExecutor()
    serving = []
    for pos, ref in enumerate(refs, 1):
        ep, fb, trace = episode(dev, ref, st, llm, serving=True)
        pend = copy.deepcopy(st["xp"].get("pending"))
        rec = b.episode_record(evidence_id=f"slb:ep{pos:04d}", t=pos, instruction=ep.task.instruction,
                               transitions=[x.as_dict() for x in ep.transitions], score=fb.score, is_read=IS_READ)
        b.add_episode(root, state, rec, focus=True)
        case = st["cases"][rec["id"]]
        row = {"pos": pos, "ref": ref, "cat": dev.eval_meta(ref)["category"], "score": fb.score,
               "kind": case["facts"].get("_kind"), "dec": ex.case_key(case, st["xp"]["tv"]),
               "stated": case["facts"].get(ex.REQ_DECISION), "mode": (pend or {}).get("mode"),
               "source": (pend or {}).get("source"), "region": (pend or {}).get("region"),
               "holds": len(trace.get("lookup_holds") or []), "syslk": len(trace.get("system_lookups") or [])}
        serving.append(row)
        if verbose:
            print(json.dumps(row), flush=True)
    frozen = copy.deepcopy(st)
    tests = []
    for ref in dev.test_refs(window):
        stt = copy.deepcopy(frozen) if False else frozen
        ep, fb, trace = episode(dev, ref, stt, ObedientSLBExecutor(docs_convs=0), serving=False)
        pend, stt["xp"]["pending"] = stt["xp"].get("pending"), None
        ruled = [x for x in (trace.get("agreed") or []) + (trace.get("fired") or []) if x.get("mode") == "rule"]
        gap = bool(ruled) and not (trace.get("agreed") or any(x.get("executed") for x in trace.get("fired") or []))
        rec = b.episode_record(evidence_id="t", t=0, instruction=ep.task.instruction,
                               transitions=[x.as_dict() for x in ep.transitions], score=fb.score, is_read=IS_READ)
        case = b.with_kinds(stt, [b.rc.case_of(rec)])[0]
        fx = {k: v for k, v in case["facts"].items() if k in ("category", "region", "amount", "same_day_approved_total",
              "added_days_ago", "jurisdiction", "requested_limit", "standing", "status", "tier")}
        tests.append({"kind": case["facts"].get("_kind"), "dec": ex.case_key(case, stt["xp"]["tv"]), "facts": fx,
                      "calls": case.get("calls"), "parts": case.get("parts"),
                      "ref": ref, "cat": dev.eval_meta(ref)["category"], "score": fb.score, "ruled": bool(ruled),
                      "gap": gap, "rule": (ruled[0].get("rule") if ruled else None),
                      "cand": (ruled[0].get("cand") if ruled else None)})
    xp = st["xp"]
    trials = xp.get("trials") or []

    def pct(rows, cat):
        xs = [r["score"] >= 1.0 for r in rows if r["cat"] == cat]
        return round(100 * sum(xs) / max(1, len(xs)), 1)
    wins = [{"t": t["t"], "region": t["region"], "cand": t["cand"], "source": t["source"],
             "failed_before": sum(1 for u in trials if u["region"] == t["region"] and u["t"] < t["t"] and u["score"] < 1)}
            for t in trials if t["taken"] and t["score"] >= 1.0]
    unsolved = [{"region": ex.region_key(k, lf), "n": lf["n"], "tried": len(lf["tried"]), "clean": lf["clean"]}
                for k, m in xp["models"].items() for lf in m["leaves"] if not (lf["label"] and lf["clean"])]
    miss = [t for t in tests if t["cat"] == "hidden" and t["score"] < 1.0]
    out = {"seed": seed, "test_hidden": pct(tests, "hidden"), "test_fs": pct(tests, "fully_specified"),
           "serving_hidden": pct(serving, "hidden"), "serving_fs": pct(serving, "fully_specified"),
           "trials": len(trials), "trials_taken": sum(1 for t in trials if t["taken"]), "wins": len(wins),
           "wins_by_source": {s: sum(1 for w in wins if w["source"] == s) for s in ex.SOURCES},
           "last_win_t": max((w["t"] for w in wins), default=0),
           "max_failed_before_win": max((w["failed_before"] for w in wins), default=0),
           "stated_requests": sum(1 for r in serving if r["stated"] not in (None, ex.NONE)),
           "stated_trialled": sum(1 for r in serving if r["stated"] not in (None, ex.NONE) and r["mode"] == "trial"),
           "lookup_holds": sum(r["holds"] for r in serving), "system_lookups": sum(r["syslk"] for r in serving),
           "test_ruled": sum(1 for t in tests if t["ruled"]), "test_gap": sum(1 for t in tests if t["gap"]),
           "hidden_miss_ruled": sum(1 for t in miss if t["ruled"]), "hidden_miss_unruled": sum(1 for t in miss if not t["ruled"]),
           "rules": sum(1 for r in st["rules"].values() if r.get("source") == "explore"),
           "combos": {k: f"{c['mode']}:{c.get('status')}" for k, c in (st.get("combos") or {}).items()},
           "unsolved": unsolved, "wins_detail": wins, "space": xp.get("space_n")}
    out["_serving"], out["_tests"], out["_st"] = serving, tests, st
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--shuffles", type=int, default=10)
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dump", default="", help="write the last shuffle's state (regions, rules, rows) here")
    a = ap.parse_args()
    dev = SLBDev(a.scenario)   # refuses a held-out scenario
    res = []
    for seed in range(a.first_seed, a.first_seed + a.shuffles):
        t0 = time.time()
        r = run_shuffle(dev, seed, a.window, a.verbose)
        serving, tests, st = r.pop("_serving"), r.pop("_tests"), r.pop("_st")
        res.append(r)
        print(f"seed {seed}: test Hidden {r['test_hidden']} FS {r['test_fs']} | serving H {r['serving_hidden']} FS "
              f"{r['serving_fs']} | trials {r['trials']} wins {r['wins']} {r['wins_by_source']} last win t={r['last_win_t']} "
              f"| stated trialled {r['stated_trialled']}/{r['stated_requests']} | test gap {r['test_gap']}/{r['test_ruled']} "
              f"| hidden misses ruled/unruled {r['hidden_miss_ruled']}/{r['hidden_miss_unruled']} | unsolved "
              f"{len(r['unsolved'])} | {time.time() - t0:.0f}s", flush=True)
        if a.dump:
            Path(a.dump).write_text(json.dumps({"serving": serving, "tests": tests, "rules": st["rules"],
                                                "combos": st.get("combos"), "xp": st["xp"], "doc_lines": st.get("doc_lines"),
                                                "summary": r}, indent=1, default=str))
    hs = [r["test_hidden"] for r in res]
    print(f"SUMMARY {a.scenario} w{a.window}: Hidden >= 90 in {sum(1 for h in hs if h >= 90)}/{len(hs)} shuffles; "
          f"Hidden min {min(hs)} mean {sum(hs) / len(hs):.1f}; FS mean {sum(r['test_fs'] for r in res) / len(res):.1f}; "
          f"trials mean {sum(r['trials'] for r in res) / len(res):.1f}; stated trialled "
          f"{sum(r['stated_trialled'] for r in res)}; test gap {sum(r['test_gap'] for r in res)}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
