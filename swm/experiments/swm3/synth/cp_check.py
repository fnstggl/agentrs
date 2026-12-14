"""Change-point evidence checked on recorded streams (no environment run).

  w0     (VM, no model)  the nine live window-0 streams of `p3x_slb_synth_*_w0ns`: (a) every recorded synthesis round
         in which a change point was considered (fewer than 3 programs alive, segment >= 30) and what was accepted
         then; (b) for the streams where a split WAS accepted, the state at that round is rebuilt (the first n
         cases, the five programs that were the old programs) and the present `live.change_point` is called with a
         proposer that fails the check if it is called at all.
  two    (VM, proposer)  the recorded two-window banking_l2 stream of the offline study's step 6 (windows 0 and 1 of
         `p3x_slb_gen_banking_l2_m1`, ONE arm = one stream as a live system has it; true boundary after case 100):
         the ensemble starts from the step-6 programs consistent with window 0 and the window-1 cases are fed one by
         one through `live.after_case` (the live learning code, real proposer, sandbox).
         `--pooled`: both arms' episodes per request, as step 6 pooled them (mechanical evidence only, no model).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
sys.path.insert(0, str(HERE.parent))
from swm2.synth import execbox  # noqa: E402
from swm2.synth import live as sl  # noqa: E402

RUNS = HERE.parents[4] / "_runs"
BASE = HERE.parents[4] / "_synth"


class NoCall:
    calls = 0

    def chat(self, *a, **kw):
        NoCall.calls += 1
        raise RuntimeError("the proposer must not be called")


def w0() -> dict:
    out = {}
    for sc in ("banking_l2", "retail_l1", "banking_l1"):
        for r in (1, 2, 3):
            st = json.loads((RUNS / f"p3x_slb_synth_{sc}_w0ns/systems/R3P_r{r}/ckpt/state.json").read_text())["synth"]
            cons = [x for x in st["rounds"] if x["alive"] < 3 and x["segment_n"] >= 30 or x.get("change")]
            rec = {"cases": len(st["eps"]), "rounds": len(st["rounds"]),
                   "considered": [{"n": x["n"], "accepted_then": bool((x.get("change") or {}).get("accepted")),
                                   "new_segment_then": (x.get("change") or {}).get("new_segment_n")} for x in cons]}
            for x, seg in zip([x for x in cons if (x.get("change") or {}).get("accepted")], st["segments"]):
                s2 = sl.state_of({}, **{k: v for k, v in st["opts"].items() if k in ("k", "seg_min")})
                s2["eps"], s2["docs"], s2["tools"] = st["eps"][:x["n"]], st["docs"], st.get("tools") or {}
                s2["members"] = [{"seed": i, "src": p, "ok": False, "good_src": p, "stuck": 0}
                                 for i, p in enumerate(seg["programs"]) if p]
                run = sl.checked(execbox.run_program, s2["tools"])
                sl._recheck(s2, run, newest_is_new=False)  # noqa: SLF001
                cases = sl.segment_cases(s2)
                old_fails = [sum(sl.fails_of(m["src"], cases, run)) for m in s2["members"]]
                ch = sl.change_point(s2, NoCall(), run, cases)
                rec["now"] = {"old_programs_fail": old_fails, "alive_no_split": len(sl.alive(s2)),
                              "accepted": ch["accepted"], "thin": ch.get("thin"), "why": ch.get("why"),
                              "proposer_calls": NoCall.calls}
            out[f"{sc}_r{r}"] = rec
            print(sc, r, json.dumps(rec), flush=True)
    return out


def two(a: argparse.Namespace) -> dict:
    import step6_change as S6
    if not a.pooled:
        S6.ARMS = (a.arm,)
    e0, e1 = S6.episodes(0), S6.episodes(1)
    st = sl.state_of({}, folds=0)
    for e in e0 + e1:
        for tool, args, text in e["docs"]:
            if len(text) >= 200:
                st["docs"].setdefault(json.dumps([tool, args], sort_keys=True), {"args": args, "text": text})
    progs = [json.loads(Path(f).read_text())["program"] for f in sorted(glob.glob(
        str(BASE / "programs6" / "banking_l2__gen_w0__haiku__s*.json")))]
    run = execbox.run_program
    for i, e in enumerate(e0):
        st["eps"].append({**{k: e[k] for k in ("text_full", "reads", "calls_full", "parts", "score")}, "t": i})
    st["members"] = [{"seed": i, "src": p, "ok": True, "good_src": p, "good_n": len(e0), "stuck": 0,
                      "anchor_src": p} for i, p in enumerate(progs)]   # (anchors: as after a window's snapshot)
    sl._recheck(st, run, newest_is_new=False)  # noqa: SLF001
    n0 = len(st["eps"])
    out: dict = {"window0_episodes": n0, "window0_cases": len(sl.segment_cases(st)),
                 "start_alive": len(sl.alive(st)), "trace": []}
    if a.pooled:   # mechanical: failures of the window-0 programs on the window-1 cases, by position
        cases = sl.segment_cases(st) + []
        for e in e1:
            st["eps"].append({**{k: e[k] for k in ("text_full", "reads", "calls_full", "parts", "score")},
                              "t": len(st["eps"])})
        cases = sl.segment_cases(st)
        w0n = out["window0_cases"]
        for i, p in enumerate(progs):
            f = sl.fails_of(p, cases, run)
            pos = [k for k, x in enumerate(f) if x]
            o = sl.DEFAULTS
            ready = next((n for n in range(w0n, len(cases) + 1) if sum(f[:n]) >= o["old_fail_min"] and pos and
                          n - pos[0] >= o["seg_new_min"]), None)
            out[f"P0_{i}"] = {"fails_window0": sum(f[:w0n]), "fails_window1": sum(f[w0n:]), "positions": pos,
                              "evidence_sufficient_from_case": ready}
            print(json.dumps(out[f"P0_{i}"]), flush=True)
        return out
    from run_synth import StreamingChat
    chat = StreamingChat("claude-haiku-5-5", run_id="p3x_slb_synth_cp_two" + a.tag, run_cap_usd=a.cap)
    st["opts"]["budget_case"] = a.budget or None
    r0 = sl.resynth(st, chat, run)                 # the ensemble is completed to five programs on window 0 ...
    for m in st["members"]:                        # ... and, as after a window's snapshot, they are the anchors
        if m.get("ok"):
            m["anchor_src"] = m["src"]
    out["start_alive"], out["fill_cost"] = len(sl.alive(st)), st["cost_usd"]
    st["cost_usd"] = max(st["cost_usd"], a.spent0)  # (a live stream has spent about this much on window 0)
    for e in e1:
        e = {**{k: e[k] for k in ("text_full", "reads", "calls_full", "parts", "score", "docs")},
             "t": len(st["eps"])}
        r = sl.after_case(st, e, chat=chat, runner=run, log=lambda s: print("  ", s, flush=True))
        row = {"n": r["suite_n"], "alive": r["alive"], "refuted": r["refuted"], "seg_start": st["seg_start"],
               "provisional": bool(st.get("provisional")), "event": r.get("provisional"),
               "change": (r["round"] or {}).get("change"), "full": (r["round"] or {}).get("full"),
               "cost": r["cost_usd"]}
        out["trace"].append(row)
        ch = row["change"] or {}
        if r["round"] or r.get("provisional"):
            print(json.dumps({"n": row["n"], "alive": row["alive"], "full": row["full"], "lean": (r["round"] or {}).get("lean"),
                              "votes": ch.get("votes"), "taus": ch.get("taus"), "old_fails": ch.get("old_fails"),
                              "split_adds": ch.get("split_adds"), "ns_adds": ch.get("no_split_adds"), "why": ch.get("why"),
                              "accepted": ch.get("accepted"), "prov": ch.get("provisional"), "new_seg": ch.get("new_segment_n"),
                              "event": row["event"], "cost": round(row["cost"], 3)}), flush=True)
    cs = sl.segment_cases(st, 0, None)
    out["members_fail_on_window0_cases"] = [sum(sl.fails_of(m["src"], cs, run)[:out["window0_cases"]])
                                            for m in st["members"] if m.get("src")]
    out.update(changes=st.get("changes"), segments=[{k: s[k] for k in ("start", "end")} for s in st["segments"]],
               final_alive=len(sl.alive(st)), cost_usd=st["cost_usd"], calls=st["calls"], true_boundary=n0,
               alive_by_10=[sum(x["alive"] >= 3 for x in out["trace"][i:i + 10]) for i in range(0, len(e1), 10)])
    print(json.dumps({k: v for k, v in out.items() if k != "trace"}), flush=True)
    return out


def replay(a: argparse.Namespace) -> dict:
    """A recorded window-0 stream fed again through the present learning code (real proposer): is a split accepted?"""
    from run_synth import StreamingChat
    src = json.loads((RUNS / f"p3x_slb_synth_{a.scenario}_w0ns/systems/R3P_r{a.rep}/ckpt/state.json").read_text())["synth"]
    st = sl.state_of({}, first=1, serve_min=10, folds=a.folds)
    st["tools"] = src.get("tools") or {}
    docs = dict(src["docs"])
    chat = StreamingChat("claude-haiku-5-5", run_id=f"p3x_slb_synth_cp_replay_{a.scenario}_r{a.rep}", run_cap_usd=a.cap)
    run = execbox.run_program
    trace = []
    for e in src["eps"]:
        if not st["docs"]:
            st["docs"].update(docs)   # (the recorded state keeps the documents apart from the episodes)
        r = sl.after_case(st, {**{k: e[k] for k in ("text_full", "reads", "calls_full", "parts", "score")},
                               **({"rejected": e["rejected"]} if e.get("rejected") else {}), "docs": [],
                               "t": len(st["eps"])}, chat=chat, runner=run)
        ch = (r["round"] or {}).get("change")
        if ch and (ch.get("votes") or ch.get("accepted")) or r.get("provisional"):
            print(json.dumps({"n": r["suite_n"], "change": ch, "event": r.get("provisional")}), flush=True)
        trace.append({"n": r["suite_n"], "alive": r["alive"], "round": bool(r["round"]), "change": ch,
                      "event": r.get("provisional")})
    fl = sl.flush(st, chat, run)
    out = {"stream": f"{a.scenario}_r{a.rep}", "cases": len(st["eps"]), "changes": st.get("changes") or [],
           "segments": len(st["segments"]), "rounds": len(st["rounds"]),
           "considered_with_votes": sum(1 for x in trace if x["change"] and x["change"].get("votes")),
           "alive_lt3": sum(1 for x in trace if x["alive"] < 3 and x["n"] > 1), "final_alive": len(sl.alive(st)),
           "select": (fl or {}).get("select"), "cost_usd": st["cost_usd"], "calls": st["calls"],
           "recorded_cost_usd": src["cost_usd"]}
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["w0", "two", "replay"])
    p.add_argument("--scenario", default="retail_l1")
    p.add_argument("--rep", type=int, default=2)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--pooled", action="store_true")
    p.add_argument("--arm", default="R2BS")
    p.add_argument("--cap", type=float, default=1.5)
    p.add_argument("--tag", default="")
    p.add_argument("--budget", type=float, default=0.003)
    p.add_argument("--spent0", type=float, default=0.35)
    a = p.parse_args()
    if a.mode == "replay":
        a.tag = f"_{a.scenario}_r{a.rep}{a.tag}"
    res = w0() if a.mode == "w0" else two(a) if a.mode == "two" else replay(a)
    dst = HERE.parents[3] / "results/swm3/synth" / f"cp_check_{a.mode}{'_pooled' if a.pooled else ''}{a.tag}.json"
    dst.write_text(json.dumps(res, indent=1))
