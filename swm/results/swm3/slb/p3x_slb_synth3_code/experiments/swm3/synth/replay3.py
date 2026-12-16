"""Offline replays on the RECORDED streams of `p3x_slb_synth2_*` (no executor, no environment; proposer calls only).

  repair  (cost, B)   recorded repair situations, each run twice from the same start program and seed: the whole
                      suite in the prompt (the code of the all-window run) against failing cases + a stratified
                      sample (arm `lean`: at most --show-max
                      cases; arm `chars<K>`: K thousand characters of listing). Situations per stream and window boundary w-1 -> w:
                        CP  the change-point repair: an anchor of the window w-1 snapshot repaired on the segment's
                            cases from its first failure on (`live.change_point`, CHANGE_NOTE);
                        NS  the whole-segment repair of the same anchor (the no-split attempt of a regular round).
                      In both arms the verdict is the sandbox run on the WHOLE suite.
  stream  (change vote, C; cost after)   the synth state of a window's recorded snapshot, then the recorded graded
                      cases of the following windows fed one by one through `live.after_case` (the present learning
                      code, real proposer, sandbox), with the end-of-window flush at the recorded boundaries.
  mech    (no model)  per boundary: the anchors of snapshot w-1 against the cases of window w; from which case on the
                      evidence thresholds of a vote are met. No proposer: a lower bound of the delay.

All run ids start with `p3x_slb_synth3_`; no call is made once their ledger total reaches --total-cap.
Writes results/swm3/synth/replay3_<mode>_<tag>.json (numbers only: no request text).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
sys.path.insert(0, str(HERE.parent))
from swm.llm import DEFAULT_LEDGER  # noqa: E402
from swm2.synth import execbox  # noqa: E402
from swm2.synth import live as sl  # noqa: E402
from swm2.synth import loop as L  # noqa: E402

RUNS = HERE.parents[4] / "_runs"
OUT = HERE.parents[3] / "results/swm3/synth"
PREFIX = "p3x_slb_synth3_"
PERMITTED = ("banking_l1", "banking_l2", "retail_l1")
_lock = threading.Lock()


def spent(prefix: str = PREFIX) -> float:
    tot = 0.0
    if DEFAULT_LEDGER.exists():
        for line in DEFAULT_LEDGER.open():
            if prefix in line:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if str(r.get("run_id", "")).startswith(prefix):
                    tot += float(r.get("cost_usd", 0.0))
    return tot


class Metered:
    """The proposer client with the task-wide cap checked before every call and its own usage summed."""

    def __init__(self, run_id: str, cap: float, total_cap: float) -> None:
        from run_synth import StreamingChat
        self.chat_ = StreamingChat("claude-haiku-5-5", run_id=run_id, run_cap_usd=cap)
        self.total_cap = total_cap
        self.calls, self.cost, self.prompt, self.out, self.long = 0, 0.0, 0, 0, 0

    def chat(self, *a, **kw):
        if spent() >= self.total_cap:
            raise RuntimeError(f"task cap {self.total_cap} USD reached")
        r = self.chat_.chat(*a, **kw)
        with _lock:
            self.calls += 1
            self.cost += float(r.usage.cost_usd)
            self.prompt += int(r.usage.prompt_tokens)
            self.out += int(r.usage.completion_tokens)
            self.long += int(r.usage.prompt_tokens > 100_000)
        return r

    def usage(self) -> dict:
        return {"calls": self.calls, "cost_usd": round(self.cost, 4), "prompt_tokens": self.prompt,
                "output_tokens": self.out, "calls_over_100k": self.long}


def load(scenario: str, rep: int) -> dict:
    if scenario not in PERMITTED:
        raise SystemExit("scenario not permitted")
    root = RUNS / f"p3x_slb_synth2_{scenario}"
    full = json.loads((root / f"systems/R3P_r{rep}/ckpt/state.json").read_text())
    lens = [full["stream"][k] for k in sorted(full["stream"], key=lambda k: int(k.rsplit("w", 1)[1]))]
    snaps = {}
    for w in range(len(lens)):
        p = root / f"snaps/R3P_r{rep}/w{w}/ckpt/state.json"
        if p.exists():
            snaps[w] = json.loads(p.read_text())["synth"]
    bounds = [sum(lens[:i + 1]) for i in range(len(lens))]
    return {"final": full["synth"], "lens": lens, "bounds": bounds, "snaps": snaps}


def case_of(e: dict, t: int) -> dict:
    return {**{k: e[k] for k in ("text_full", "reads", "calls_full", "parts", "score")},
            **({"rejected": e["rejected"]} if e.get("rejected") else {}), "docs": [], "t": t}


# ------------------------------------------------------------------------------------------------ repair
def situations(scenario: str, rep: int, per: int, ns: bool) -> list[dict]:
    d = load(scenario, rep)
    out = []
    for w in sorted(d["snaps"]):
        if w + 1 >= len(d["lens"]) or d["lens"][w + 1] < 30:
            continue
        prev = d["snaps"][w]
        n1 = d["bounds"][w + 1]
        s = copy.deepcopy(prev)
        s["eps"] = d["final"]["eps"][:n1]
        cases = sl.segment_cases(s)
        run = sl.checked(execbox.run_program, s.get("tools") or {})
        anchors = []
        for m in prev["members"]:
            if m.get("anchor_src") and m["anchor_src"] not in anchors:
                anchors.append(m["anchor_src"])
        for i, src in enumerate(anchors[:per]):
            f = sl.fails_of(src, cases, run)
            if not any(f):
                continue
            first = f.index(True)
            base = {"scenario": scenario, "rep": rep, "window": w + 1, "anchor": i, "start": src, "state": s}
            out.append({**base, "kind": "CP", "cases": cases[first:], "note": L.CHANGE_NOTE,
                        "start_fails": sum(f[first:])})
            if ns and i == 0:
                out.append({**base, "kind": "NS", "cases": cases, "note": "", "start_fails": sum(f)})
    return out


def repair(a: argparse.Namespace) -> dict:
    dst = OUT / f"replay3_repair_{a.tag}.json"
    res = json.loads(dst.read_text()) if dst.exists() else {"rows": []}
    done = {(r["key"], r["arm"]) for r in res["rows"]}
    sits = []
    for rep in a.reps:
        sits += situations(a.scenario, rep, a.per, a.ns)
    print(f"{len(sits)} situations", flush=True)

    def one(job: tuple[dict, str]) -> dict | None:
        s, arm = job
        key = f"{s['scenario']}_r{s['rep']}_w{s['window']}_{s['kind']}_a{s['anchor']}"
        arm_name = f"lean{a.show_max}" if arm == "lean" else arm
        if (key, arm_name) in done:
            return None
        chat = Metered(f"{PREFIX}rep_{arm}{a.show_max if arm == 'lean' else ''}_{s['scenario']}_r{s['rep']}", a.cap, a.total_cap)
        st = s["state"]
        t0 = time.time()
        r = L.synthesize(chat, sl.docs_obj(st, s["cases"]), runner=sl.checked(execbox.run_program, st.get("tools") or {}),
                         seed=s["anchor"], start=s["start"], roster_max=4, max_iters=a.iters, max_tokens=40000,
                         note=s["note"], show_max=a.show_max if arm == "lean" else None,
                         show_chars=int(arm[5:]) * 1000 if arm.startswith("chars") else None)
        row = {"key": key, "arm": arm_name, "kind": s["kind"], "suite_n": len(s["cases"]), "start_fails": s["start_fails"],
               "consistent": bool(r["consistent"]), "stop": r["stop"][:60], "model_iters": chat.calls,
               "fails_by_iter": [x.get("fail") for x in r["iters"]], "residual": len(r.get("residual") or []),
               **chat.usage(), "seconds": round(time.time() - t0, 1)}
        with _lock:
            res["rows"].append(row)
            dst.write_text(json.dumps(res, indent=1))
        print(json.dumps(row), flush=True)
        return row
    jobs = [(s, arm) for s in sits for arm in a.arms]
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, jobs))
    summ = {}
    for arm in sorted({r["arm"] for r in res["rows"]}):
        for kind in ("CP", "NS"):
            rows = [r for r in res["rows"] if r["arm"] == arm and r["kind"] == kind]
            if rows:
                summ[f"{arm}_{kind}"] = {
                    "n": len(rows), "consistent": sum(r["consistent"] for r in rows),
                    "mean_model_iters": round(sum(r["model_iters"] for r in rows) / len(rows), 2),
                    "usd": round(sum(r["cost_usd"] for r in rows), 4),
                    "usd_per_situation": round(sum(r["cost_usd"] for r in rows) / len(rows), 4),
                    "prompt_tokens_per_call": round(sum(r["prompt_tokens"] for r in rows) / max(1, sum(r["calls"] for r in rows))),
                    "output_tokens_per_call": round(sum(r["output_tokens"] for r in rows) / max(1, sum(r["calls"] for r in rows))),
                    "calls_over_100k": sum(r["calls_over_100k"] for r in rows)}
    res["summary"] = summ
    dst.write_text(json.dumps(res, indent=1))
    print(json.dumps(summ, indent=1), flush=True)
    return res


# ------------------------------------------------------------------------------------------------ stream
def stream(a: argparse.Namespace) -> dict:
    d = load(a.scenario, a.reps[0])
    rep, w0 = a.reps[0], a.window
    st = copy.deepcopy(d["snaps"][w0])
    n0 = d["bounds"][w0]
    assert len(st["eps"]) == n0, (len(st["eps"]), n0)
    for k in ("rounds", "changes"):
        st[k] = list(st.get(k) or [])
    st["opts"].update(show_max=a.show_max or None, show_chars=a.show_chars or None,
                      budget_window=a.budget_window or None,
                      budget_case=a.budget_case or None)
    st["opts"].pop("tau_tol", None), st["opts"].pop("prov_window", None)
    st.setdefault("flushed", {})[f"w{w0}"] = n0     # (the snapshot was taken after this window's flush)
    st["win_cost0"], st["win_hit"] = st["cost_usd"], None
    recorded_cost0, r0, ch0 = st["cost_usd"], len(st["rounds"]), len(st["changes"])
    chat = Metered(f"{PREFIX}stream_{a.scenario}_r{rep}_w{w0}{a.tag}", a.cap, a.total_cap)
    run = execbox.run_program
    dst = OUT / f"replay3_stream_{a.scenario}_r{rep}_w{w0}{a.tag}.json"
    end = min(len(d["final"]["eps"]), a.until or 10 ** 9)
    trace, events, per_window = [], [], {}
    log = lambda s: print("  ", s[:260], flush=True)  # noqa: E731
    w = w0 + 1
    cost_w = st["cost_usd"]
    for n in range(n0, end):
        r = sl.after_case(st, case_of(d["final"]["eps"][n], n), chat=chat, runner=run, log=log)
        ch = (r["round"] or {}).get("change") or {}
        row = {"n": r["suite_n"], "window": w, "alive": r["alive"], "seg_start": st["seg_start"],
               "provisional": bool(st.get("provisional")), "event": r.get("provisional"), "round": bool(r["round"]),
               "votes": ch.get("votes"), "taus": ch.get("taus"), "why": ch.get("why"), "accepted": ch.get("accepted"),
               "pooled": ch.get("pooled"), "old_fails": ch.get("old_fails"), "cost": round(r["cost_usd"] - recorded_cost0, 4)}
        trace.append(row)
        if ch.get("accepted") or r.get("provisional") or ch.get("votes"):
            ev = {k: row[k] for k in ("n", "window", "alive", "votes", "taus", "why", "accepted", "pooled", "event",
                                      "old_fails", "seg_start")}
            ev.update(split_adds=ch.get("split_adds"), no_split_adds=ch.get("no_split_adds"),
                      prov=ch.get("provisional"), pv=st.get("provisional"))
            events.append(ev)
            print(json.dumps(ev), flush=True)
        if n + 1 in d["bounds"] or n + 1 == end:
            done = n + 1 in d["bounds"]
            fl = sl.flush(st, chat, sl.checked(run, st.get("tools") or {}), log=log, key=f"w{w}") if done else None
            per_window[w] = {"cases": sum(1 for x in trace if x["window"] == w), "complete": done,
                             "proposer_usd": round(st["cost_usd"] - cost_w, 4),
                             "alive_ge3_cases": sum(1 for x in trace if x["window"] == w and x["alive"] >= 3),
                             "flush_alive": (fl or {}).get("alive"), "budget_hits": [
                                 h for h in st.get("budget_hits") or [] if h["n"] > n + 1 - per_window.get(w, {}).get("cases", 10 ** 6)]}
            per_window[w]["budget_hits"] = [h for h in st.get("budget_hits") or []
                                            if d["bounds"][w - 1] < h["n"] <= n + 1]
            print(f"window {w}: {json.dumps(per_window[w])}", flush=True)
            cost_w = st["cost_usd"]
            w += 1
        if (n + 1) % 10 == 0:
            dst.write_text(json.dumps({"partial": True, "trace": trace, "events": events}, indent=1))
    changes = st["changes"][ch0:]
    out = {"stream": f"{a.scenario}_r{rep}", "from_snapshot": w0, "start_n": n0, "end_n": end,
           "true_boundaries": [b for b in d["bounds"] if n0 <= b < end], "opts": {k: st["opts"].get(k) for k in (
               "show_max", "show_chars", "budget_window", "budget_case", "seg_new_min", "old_fail_min", "firm_fails", "firm_n")},
           "changes": changes, "segments": [{k: s[k] for k in ("start", "end")} for s in st["segments"]],
           "per_window": per_window, "usage": chat.usage(), "rounds": len(st["rounds"]) - r0,
           "recorded_changes": [c for c in d["final"].get("changes") or [] if c["n"] > n0],
           "final_alive": len(sl.alive(st)), "events": events, "trace": trace}
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("trace", "events")}), flush=True)
    return out


# ------------------------------------------------------------------------------------------------ mech
def mech(a: argparse.Namespace) -> dict:
    out = {}
    o = sl.DEFAULTS
    for rep in a.reps:
        d = load(a.scenario, rep)
        for w in sorted(d["snaps"]):
            if w + 1 >= len(d["lens"]):
                continue
            prev = d["snaps"][w]
            s = copy.deepcopy(prev)
            n0, n1 = d["bounds"][w], d["bounds"][w + 1]
            s["eps"] = d["final"]["eps"][:n1]
            cases = sl.segment_cases(s)
            ts = [c["meta"]["t"] for c in cases]
            run = sl.checked(execbox.run_program, s.get("tools") or {})
            rec = []
            for m in prev["members"]:
                if not m.get("anchor_src"):
                    continue
                f = sl.fails_of(m["anchor_src"], cases, run)
                pos = [ts[k] + 1 for k, x in enumerate(f) if x]          # (1-based stream positions)
                ready = None
                for k in range(len(cases)):
                    fk = f[:k + 1]
                    if sum(fk) >= o["old_fail_min"] and (k + 1 - fk.index(True)) >= o["seg_new_min"]:
                        ready = ts[k] + 1
                        break
                rec.append({"fails_before_boundary": sum(1 for p in pos if p <= n0), "fails_after": sum(1 for p in pos if p > n0),
                            "first_fail": pos[0] if pos else None, "evidence_from_case": ready})
            ready = sorted(r["evidence_from_case"] for r in rec if r["evidence_from_case"])
            out[f"{a.scenario}_r{rep}_w{w}->w{w + 1}"] = {
                "boundary_after": n0, "cases_in_window": n1 - n0, "anchors": rec,
                "third_anchor_ready_at": ready[2] if len(ready) >= 3 else None,
                "delay_lower_bound": ready[2] - n0 if len(ready) >= 3 else None}
            print(json.dumps({f"r{rep} w{w}->w{w + 1}": {k: v for k, v in out[f'{a.scenario}_r{rep}_w{w}->w{w + 1}'].items() if k != "anchors"},
                              "fails": [(r["fails_before_boundary"], r["fails_after"], r["first_fail"]) for r in rec]}), flush=True)
    (OUT / f"replay3_mech_{a.scenario}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["repair", "stream", "mech"])
    p.add_argument("--scenario", required=True, choices=PERMITTED)
    p.add_argument("--reps", type=int, nargs="+", default=[1])
    p.add_argument("--window", type=int, default=0, help="stream: start from this window's snapshot")
    p.add_argument("--until", type=int, default=0, help="stream: stop after this stream position")
    p.add_argument("--show-max", type=int, default=0)
    p.add_argument("--show-chars", type=int, default=0)
    p.add_argument("--budget-window", type=float, default=0.0)
    p.add_argument("--budget-case", type=float, default=0.003)
    p.add_argument("--per", type=int, default=2, help="repair: anchors per boundary")
    p.add_argument("--ns", action="store_true", help="repair: also the whole-segment (no-split) repair")
    p.add_argument("--arms", nargs="+", default=["lean", "whole"])
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--cap", type=float, default=1.5)
    p.add_argument("--total-cap", type=float, default=5.5)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    if a.mode == "repair":
        a.tag = a.tag or a.scenario
        repair(a)
    elif a.mode == "stream":
        stream(a)
    else:
        mech(a)
