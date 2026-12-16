"""Supplement to report_synth2.py for the re-measurement `p3x_slb_synth3_*` (written AFTER the launch; analysis only,
not part of the measured code -- the run uses the frozen snapshot results/swm3/slb/p3x_slb_synth3_code):
    python experiments/swm3/synth/report_synth3.py <scenario> <run dir> <n windows> [--plain DIR] [--prev DIR]
Reads row files, learn logs and the cost ledger only. Adds to report_synth2: completeness per stream, the stale
ensemble as its own decision source, change points against the true boundaries (delay, false splits, reverts),
proposer calls refused by the window budget, resumes, proposer spend per window, and the comparison table.
Writes <run dir>/synth3_report.json."""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import re
from pathlib import Path

from report_synth2 import LEADERBOARD, hf, ledger_cost, load, pct


def src_of(r: dict) -> str:
    s = r.get("synth") or {}
    k = s.get("source") or "-"
    if s.get("stale"):
        return "stale-ensemble/" + k
    return k + ("/" + str(s.get("why")) if k == "model" else "")


def table(rows: list[dict]) -> dict:
    d = collections.defaultdict(list)
    for r in rows:
        d[src_of(r)].append(r["score"])
    return {k: [len(v), pct(v)] for k, v in sorted(d.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("run")
    ap.add_argument("nwin", type=int)
    ap.add_argument("--plain", default="")
    ap.add_argument("--prev", default="")
    a = ap.parse_args()
    d = Path(a.run)
    test, serving, flush = load(d)
    reps = sorted({r["rep"] for r in test} | set(serving))
    out: dict = {"scenario": a.scenario, "run": d.name, "streams": {}}
    plan = json.loads((d / "plan.json").read_text())
    n_serv = sum(len(v) for v in plan["serving"].values())
    n_test = sum(len(v) for v in plan["tests"].values())
    print(f"===== {d.name}: plan {n_serv} served, {n_test} test tasks per stream, {a.nwin} windows")
    pooled = {}
    for rep in reps:
        rows = serving.get(rep) or []
        tr = [r for r in test if r["rep"] == rep]
        wins = sorted({r["window"] for r in tr})
        complete = len(rows) == n_serv and len(tr) == n_test
        o: dict = {"served": len(rows), "test_rows": len(tr), "windows_tested": wins, "complete": complete}
        o["test_by_window_H_FS_nH_nFS"] = {w: hf([r for r in tr if r["window"] == w]) for w in wins}
        o["pooled_H_FS"] = hf(tr)[:2] if complete else None
        o["pooled_partial_H_FS"] = None if complete else hf(tr)[:2]
        if complete:
            pooled[rep] = o["pooled_H_FS"]
        o["test_sources"] = table(tr)
        o["test_sources_by_window"] = {w: table([r for r in tr if r["window"] == w]) for w in wins}
        o["test_stale"] = [{"window": r["window"], "ref": r["ref"], "score": r["score"], **(r["synth"]["stale"])}
                           for r in tr if (r.get("synth") or {}).get("stale")][:400]
        # ---- serving
        bounds = [i for i, r in enumerate(rows) if i and r["window"] != rows[i - 1]["window"]]
        changes, events, refused, stops = [], [], collections.Counter(), collections.Counter()
        prop_win: dict = collections.defaultdict(float)
        prev_cost = 0.0
        # rounds: one per serving row that had one, plus the end-of-window flush round (accepted_at = the window's
        # last case; "at_flush"); refused calls of a flush round are counted under "<window>:flush"
        seq = [(i + 1, r["window"], (r.get("synth") or {}).get("round") or {}, False) for i, r in enumerate(rows)]
        seq += [(int(x["n"]), x.get("window"), x, True) for x in flush.get(rep) or [] if x.get("n")]
        for at, w_, rd, fl_ in sorted(seq, key=lambda t: (t[0], t[3])):
            ch = rd.get("change") or {}
            if fl_:
                for m in rd.get("members") or []:
                    if "WindowBudget" in str(m.get("stop")):
                        refused[f"{w_}:flush"] += 1
            if ch.get("accepted"):
                r = {"window": w_}
                split = at - int(ch.get("new_segment_n") or 0)
                near = min(bounds, key=lambda b: abs(b - split)) if bounds else None
                # a true boundary lying well inside the accepted new segment: the segment mixes two policies
                spans = [b for b in bounds if split + 20 < b < at]
                changes.append({"accepted_at": at, "window": r["window"], "split_after_case": split,
                                "nearest_boundary": near, "split_minus_boundary": None if near is None else split - near,
                                "delay_cases": None if near is None else at - near,
                                "votes": ch.get("votes"), "provisional": ch.get("provisional"),
                                "segment_spans_boundary": spans, "at_flush": fl_,
                                "false_split": near is None or abs(split - near) > 20})
        for i, r in enumerate(rows):
            s = r.get("synth") or {}
            rd = s.get("round") or {}
            c = float(s.get("cost_usd") or prev_cost)
            if s.get("provisional"):
                events.append({"at": i + 1, "window": r["window"], "event": s["provisional"]})
            if rd.get("budget_stop"):
                stops[r["window"]] += 1
                o.setdefault("budget_reached_at", []).append({"window": r["window"], "case": i + 1})
            for m in rd.get("members") or []:
                if "WindowBudget" in str(m.get("stop")):
                    refused[r["window"]] += 1
            prev_cost = c
        cum = 0.0
        for w in sorted({r["window"] for r in rows}):
            last = max((float((r.get("synth") or {}).get("cost_usd") or 0) for r in rows if r["window"] == w), default=cum)
            prop_win[w] = round(last - cum, 3)
            cum = max(cum, last)
        nxt = {b: (bounds[k + 1] if k + 1 < len(bounds) else len(rows)) for k, b in enumerate(bounds)}
        found = {}
        for b in bounds:   # first change whose split lies within 20 cases of the boundary
            v = next((c for c in changes if not c["false_split"] and c["nearest_boundary"] == b), None)
            found[b] = None if v is None else {"accepted_at": v["accepted_at"], "delay": v["accepted_at"] - b,
                                               "in_its_window": v["accepted_at"] <= nxt[b]}
        o.update({"true_boundaries_after_case": bounds, "changes": changes, "provisional_events": events,
                  "boundaries_found": found,
                  "false_splits": [c for c in changes if c["false_split"]],
                  "reverts": [e for e in events if "revert" in str(e["event"])],
                  "repairs_refused_by_window_budget": dict(refused), "rounds_where_budget_first_hit": dict(stops),
                  "proposer_usd_by_window_serving_rows": dict(prop_win),
                  "flush": [{"window": x.get("window"), "n": x.get("n"), "alive": x.get("alive"),
                             "window_usd": x.get("window_usd")} for x in flush.get(rep) or []],
                  "flushes_per_window": dict(collections.Counter(x.get("window") for x in flush.get(rep) or [])),
                  "serving_sources": table(rows),
                  "serving_stale": {w: [len(v), pct(v)] for w in sorted({r["window"] for r in rows})
                                    for v in [[r["score"] for r in rows if r["window"] == w and (r.get("synth") or {}).get("stale")]] if v},
                  "serving_by_window_H_FS": {w: hf([r for r in rows if r["window"] == w])[:2] for w in sorted({r["window"] for r in rows})},
                  "first36_by_window": {w: pct([r["score"] for r in rows if r["window"] == w][:36]) for w in sorted({r["window"] for r in rows})}})
        # ---- resumes (learn log: one "learn ... resumed=" line per invocation; the next "pos" line is where it went on)
        res = []
        lg = d / f"learn_R3P_r{rep}.log"
        if lg.exists():
            lines = lg.read_text().splitlines()
            for j, ln in enumerate(lines):
                if "resumed=True" in ln:
                    nxt = next((x for x in lines[j + 1:] if " pos " in x), "")
                    prv = next((x for x in reversed(lines[:j]) if " pos " in x), "")
                    m, p = re.search(r"w(\d+) pos (\d+)/", nxt), re.search(r"w(\d+) pos (\d+)/", prv)
                    res.append({"time": ln[:25], "last_before": p.group(0) if p else None, "first_after": m.group(0) if m else None,
                                "error_before": next((x[26:200] for x in reversed(lines[max(0, j - 6):j]) if "rror" in x or "refus" in x), None)})
        o["resumes"] = res
        out["streams"][rep] = o
        print(f"--- stream {rep}: served {o['served']}/{n_serv}, test rows {o['test_rows']}/{n_test}, complete {complete}")
        print(f"    pooled Hidden/FS {o['pooled_H_FS'] or ('PARTIAL ' + str(o['pooled_partial_H_FS']))}")
        print(f"    per window [H, FS, nH, nFS]: {json.dumps(o['test_by_window_H_FS_nH_nFS'])}")
        print(f"    test decisions [n, % right]: {json.dumps(o['test_sources'])}")
        print(f"    boundaries {bounds}; found (delay in cases) {json.dumps(o['boundaries_found'])}")
        print(f"    changes {json.dumps(changes)}")
        print(f"    provisional events {json.dumps(events)}; false splits {len(o['false_splits'])}; reverts {len(o['reverts'])}")
        print(f"    window budget: first hit {json.dumps(o.get('budget_reached_at', []))}; repair calls refused by window {json.dumps(o['repairs_refused_by_window_budget'])}")
        print(f"    proposer USD by window {json.dumps(o['proposer_usd_by_window_serving_rows'])}; flush {json.dumps(o['flush'])}")
        print(f"    serving sources {json.dumps(o['serving_sources'])}; stale in serving {json.dumps(o['serving_stale'])}")
        print(f"    serving H/FS by window {json.dumps(o['serving_by_window_H_FS'])}; first36 {json.dumps(o['first36_by_window'])}")
        print(f"    resumes {json.dumps(res)}")
    hs = [v[0] for v in pooled.values()]
    fs = [v[1] for v in pooled.values()]
    out["pooled"] = {"complete_streams": sorted(pooled), "hidden": hs, "fs": fs,
                     "hidden_min": min(hs) if hs else None, "hidden_mean": round(sum(hs) / len(hs), 1) if hs else None,
                     "fs_min": min(fs) if fs else None, "fs_mean": round(sum(fs) / len(fs), 1) if fs else None}
    out["test_sources_all"] = table(test)
    print(f"POOLED (complete streams only): {json.dumps(out['pooled'])}")
    print(f"test decisions, all streams [n, % right]: {json.dumps(out['test_sources_all'])}")
    led = ledger_cost(d.name)
    n_tasks = sum(len(v) for v in serving.values()) + len(test)
    prop = sum(v for k, v in led.items() if k.endswith("proposer"))
    out["ledger"] = {**led, "total": round(sum(led.values()), 3), "tasks": n_tasks,
                     "proposer_per_task": round(prop / max(1, n_tasks), 5),
                     "executor_and_skills_per_task": round((sum(led.values()) - prop) / max(1, n_tasks), 5)}
    print(f"ledger: {json.dumps(out['ledger'])}")
    if a.plain:
        pt, _, _ = load(Path(a.plain))
        out["plain"] = {str(w): hf([r for r in pt if w == "all" or r["window"] == w])
                        for w in sorted({r["window"] for r in pt}) + ["all"]}
        print(f"plain Haiku (R0, reused) [H, FS, nH, nFS]: {json.dumps(out['plain'])}")
    if a.prev:
        pv, ps, _ = load(Path(a.prev))
        out["prev"] = {rep: {"served": len(ps.get(rep) or []), "test_rows": len([r for r in pv if r["rep"] == rep]),
                             "pooled_or_partial_H_FS": hf([r for r in pv if r["rep"] == rep])[:2],
                             "by_window": {w: hf([r for r in pv if r["rep"] == rep and r["window"] == w])[:2]
                                           for w in sorted({r["window"] for r in pv if r["rep"] == rep})}}
                       for rep in sorted({r["rep"] for r in pv})}
        print(f"earlier run {Path(a.prev).name}: {json.dumps(out['prev'])}")
    if LEADERBOARD.exists():
        dom, lvl = a.scenario.split("_")
        col, fcol = f"{dom}_H_{lvl.upper()}", f"{dom}_F_{lvl.upper()}"
        rows = [{"model": r["model"], "method": r["method"], "hidden": float(r[col]), "fs": float(r[fcol])}
                for r in csv.DictReader(LEADERBOARD.open()) if r.get(col) not in (None, "")]
        non = [r for r in rows if r["method"] != "Oracle"]
        out["published_not_comparable"] = {"best_non_oracle": sorted(non, key=lambda r: -r["hidden"])[:3],
                                           "deepseek_flash": [r for r in rows if "DeepSeek" in r["model"] and "Flash" in r["model"]]}
        print(f"published, NOT comparable: {json.dumps(out['published_not_comparable'])}")
    (d / "synth3_report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
