"""Amendment I1 analysis: INV1-INV4 verdicts for the invention runs against their no-invention controls.

TRUSTED side. Reads only JSON: the sandbox's stream logs through ws_invent.read_stream (schema-validated), the trusted
proposal records, scored evaluation rows, the controls' stream and evaluation files (written by ws_run.py), and the
memoryless LLM rows. Generator metadata (TaskStore.meta) is used for analysis only. Counts, signatures and docs only
are written: results/swm3/hybrid/ws_invent_results.{json,md}.

    python ws_invent_analyze.py [--runs main:inv_main:L1_main,shuf:inv_shuf:L1_shuf]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ws_invent as W  # noqa: E402
from swm2.ws.data import TaskStore, opaque  # noqa: E402

WS = Path("/home/user/carc/ws")
CA = Path("/home/user/carc/ca100")
RES = W.RES
CKPTS = (128, 512, 1071)
BUDGETS = (5000, 20000)
SPLITS = ("EVAL_B", "EVAL_C")
HALF = 535                       # first half: positions 1-535; second half: 536-1071 (amendment I1, INV4)
INV_RE = re.compile(r"(?<![A-Za-z0-9_])n\d+(?![A-Za-z0-9_])")


def rows(p: Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def invented_in(prog) -> bool:
    return bool(prog) and INV_RE.search(prog) is not None


def probation_events(P) -> list:
    out = []
    for line in (P["box"] / "stream.jsonl").open():
        d = json.loads(line)
        if d.get("type") != "probation_check":
            continue
        W.T._req(isinstance(d.get("pid"), str) and W.T.PID_RE.match(d["pid"]) is not None, "probation pid")
        out.append({"pid": d["pid"], "E": W._num(d.get("E"), False), "checked": W._num(d.get("checked"), False),
                    "hits": W._num(d.get("hits"), False), "verified": W._num(d.get("verified"), False),
                    "verdict": d.get("verdict") if d.get("verdict") in ("kept", "adopted", "dropped") else None,
                    "cpu": W._num(d.get("cpu"))})
    return out


def stream_part(S: TaskStore, run: str, ctrl: str) -> dict:
    P = W.paths(run)
    st = W.read_stream(P)
    n = max(st["tasks"])
    ids = W.run_order(P, S, n)
    ctl = rows(WS / ctrl / "stream.jsonl")[:n]
    assert [r["tid"] for r in ctl] == ids, "the control's order differs"
    uid2tid = {opaque(t): t for t in ids}
    pos = {opaque(t): k + 1 for k, t in enumerate(ids)}
    truth = {u: W.truth_digests(S, t) for u, t in uid2tid.items()}          # scoring only
    meta = {u: S.meta(t) for u, t in uid2tid.items()}                       # analysis only
    fam = {u: "/".join(str(m.get(k, "")) for k in ("concept", "layout", "selector", "action")) for u, m in meta.items()}
    mine = [st["tasks"][k] for k in range(1, n + 1)]
    same = 0
    for m, r in zip(ctl, mine):
        if (m["solved"], m["first_evals"], m["corpus"]) != (r["solved"], r["first_evals"], r["corpus"]):
            break
        same += 1
    # attributable: the corpus (verified) program calls an invented primitive
    attr = {}
    for r in mine:
        if r["in_corpus"] and invented_in(r["corpus"]):
            attr[r["uid"]] = {"how": "wake", "pos": r["pos"], "names": sorted(set(INV_RE.findall(r["corpus"]))),
                              "test_correct": W.sel_correct(r["sel_digests"], truth[r["uid"]])}
    for r in st["inv_solved"]:
        if r["in_corpus"] and invented_in(r["corpus"]) and r["uid"] not in attr:
            attr[r["uid"]] = {"how": r["via"], "pos": pos[r["uid"]], "names": sorted(set(INV_RE.findall(r["corpus"]))),
                              "test_correct": W.sel_correct(r["sel_digests"], truth[r["uid"]])}
    per_prim = Counter(n for a in attr.values() for n in a["names"])
    verified_wake = {r["uid"] for r in mine if r["in_corpus"]}
    verified_final = verified_wake | {r["uid"] for r in st["inv_solved"] if r["in_corpus"]}
    ctl_verified = {opaque(m["tid"]) for m in ctl if m["in_corpus"]}
    tc_wake = {r["uid"] for r in mine if W.sel_correct(r["sel_digests"], truth[r["uid"]])}
    ctl_tc = {opaque(m["tid"]) for m in ctl if m["test_correct_selected"]}

    def halves(sel):
        return {"first": sum(1 for u in sel if pos[u] <= HALF), "second": sum(1 for u in sel if pos[u] > HALF)}
    by_how = {h: [u for u, a in attr.items() if a["how"] == h] for h in ("wake", "gate", "probation")}
    second = [u for u in attr if pos[u] > HALF]
    wake_share_2nd = (sum(1 for u in second if attr[u]["how"] == "wake") / len(second)) if second else None
    gained = verified_final - ctl_verified
    lost = ctl_verified - verified_final
    recs = W.load_json(P["trusted"] / "proposals.json", {})
    adopted = sorted((r for r in recs.values() if r.get("verdict") == "adopted"),
                     key=lambda r: int(r["name"][1:]))
    usd = sum((r.get("usd") or 0.0) for r in recs.values())
    pev = probation_events(P)
    state = W.load_json(P["trusted"] / "state.json", {})
    prob_recs = [r for r in recs.values() if r.get("verdict") == "probation" or r.get("via") == "probation"]
    walls = {"segments": sum(x["wall"] for x in state.get("segments", [])),
             "teacher": sum(x["wall"] for x in state.get("teacher_walls", [])),
             "invocations": len(state.get("invocations", [])) or None}
    return {
        "n": n, "identical_to_control_for_first_positions": same,
        "first_adoption_E": min((r.get("adopted_E", r["E"]) for r in adopted), default=None),
        "verified": {"control": len(ctl_verified), "invention_at_wake": len(verified_wake),
                     "invention_incl_gate": len(verified_final)},
        "solved_at_wake": {"control": sum(m["solved"] for m in ctl), "invention": sum(r["solved"] for r in mine)},
        "test_correct_selected_at_wake": {"control": len(ctl_tc), "invention": len(tc_wake)},
        "attributable": {"n": len(attr), "by_how": {h: len(v) for h, v in by_how.items()},
                         "by_how_and_half": {h: halves(v) for h, v in by_how.items()},
                         "test_correct": sum(a["test_correct"] for a in attr.values()),
                         "second_half_n": len(second), "second_half_wake_share": wake_share_2nd,
                         "by_concept": dict(Counter(meta[u]["concept"] for u in attr).most_common()),
                         "by_family": dict(Counter(fam[u] for u in attr).most_common()),
                         "families": len({fam[u] for u in attr}),
                         "top_family_share": (Counter(fam[u] for u in attr).most_common(1)[0][1] / len(attr))
                         if attr else None},
        "attributable_also_verified_by_control": len(set(attr) & ctl_verified),
        "flips_vs_control": {"gained_attributable": len(gained & set(attr)),
                             "gained_not_attributable": len(gained - set(attr)), "lost": len(lost),
                             "lost_by_concept": dict(Counter(meta[u]["concept"] for u in lost).most_common()),
                             "gained_not_attr_by_concept": dict(Counter(meta[u]["concept"]
                                                                        for u in gained - set(attr)).most_common()),
                             "test_correct_gained_not_attributable": len((tc_wake - ctl_tc) - set(attr)),
                             "test_correct_lost": len(ctl_tc - tc_wake)},
        "attributable_tasks_per_primitive": dict(per_prim.most_common()),
        "adoptions": [{"name": r["name"], "signature": f"({', '.join(r['args'])}) -> {r['ret']}", "doc": r["doc"],
                       "attributable_tasks": per_prim.get(r["name"], 0),
                       "proposed_round": r["round"], "proposed_E": r["E"],
                       "adopted_E": r.get("adopted_E", r["E"]), "via": r.get("via", "gate"),
                       "chosen_turn": r.get("chosen_turn"), "reason": r.get("reason")} for r in adopted],
        "proposals": {"n": len(recs), "calls": sum(len(r.get("turns", [])) for r in recs.values()),
                      "verdicts": dict(Counter(r.get("verdict", "none") for r in recs.values())),
                      "reasons": dict(Counter(re.sub(r":\d+/\d+$", "", str(r.get("reason", "")))
                                              for r in recs.values()).most_common()),
                      "teacher_fail": dict(Counter(r.get("fail_reason") for r in recs.values()
                                                   if r.get("status") != "ok")),
                      "seed_fully_matched_turn0": sum(1 for r in recs.values() if r.get("turns") and
                                                      (r["turns"][0].get("matched") or [0])[0] ==
                                                      (r["turns"][0].get("n") or [-1])[0]),
                      "seed_fully_matched_any_turn": sum(1 for r in recs.values() if any(
                          (t.get("matched") or [0])[0] == (t.get("n") or [-1])[0] for t in r.get("turns", []))),
                      "refusals": sum(1 for r in recs.values() for t in r.get("turns", [])
                                      if t.get("fail_reason") == "refused")},
        "usd": {"total": usd, "per_adoption": usd / len(adopted) if adopted else None,
                "per_attributable_task": usd / len(attr) if attr else None,
                "ledger_run": None},
        "probation": {"entered": len(prob_recs), "adopted_from_probation": sum(1 for r in prob_recs
                                                                                if r.get("via") == "probation"),
                      "waits_E": [r["adopted_E"] - r["E"] for r in prob_recs if r.get("via") == "probation"],
                      "checks": len(pev), "tasks_checked": sum(e["checked"] for e in pev),
                      "hits": sum(e["hits"] for e in pev), "check_cpu": sum(e["cpu"] or 0 for e in pev),
                      "pool_at_end": sum(1 for r in recs.values() if r.get("verdict") == "probation")},
        "cpu_s": {"wake": sum(r["cpu"] or 0 for r in mine),
                  "consolidate": sum(s["consolidate_cpu"] or 0 for s in st["sleeps"]),
                  "sleep": sum(s["sleep_cpu"] or 0 for s in st["sleeps"]),
                  "gate_and_probation": sum(v["gate_cpu"] or 0 for v in st["verdicts"]) +
                  sum(e["cpu"] or 0 for e in pev)},
        "wall_s": walls,
    }


def eval_part(run: str, ctrl: str, S: TaskStore | None = None) -> dict:
    P = W.paths(run)
    out = {}
    for E in CKPTS:
        for split in SPLITS:
            for B in BUDGETS:
                pi = P["trusted"] / f"scored_eval_E{E}_{split}_B{B}.jsonl"
                pc = WS / ctrl / f"eval_E{E}_{split}_B{B}_full.jsonl"
                cell = {}
                if pi.exists():
                    r = rows(pi)
                    cell["invention"] = {"n": len(r), "solved": sum(x["solved"] for x in r),
                                         "correct": sum(x["correct_all"] for x in r),
                                         "correct_via_invented": sum(1 for x in r if x["correct_all"]
                                                                     and x["invented_used"]),
                                         "selected_uses_invented": sum(1 for x in r if x["invented_used"]),
                                         "correct_via_invented_by_concept": dict(Counter(
                                             S.meta(x["tid"])["concept"] for x in r if x["correct_all"] and
                                             x["invented_used"]).most_common()) if S is not None else None,
                                         "invented_names_used_correct": dict(Counter(
                                             n for x in r if x["correct_all"] for n in x["invented_used"])),
                                         "cpu_s_per_task": sum(x["cpu"] for x in r) / len(r)}
                if pc.exists():
                    r = rows(pc)
                    cell["control"] = {"n": len(r), "solved": sum(x["solved"] for x in r),
                                       "correct": sum(x["correct_all"] for x in r),
                                       "cpu_s_per_task": sum(x["cpu"] for x in r) / len(r)}
                if cell:
                    out[f"E{E}|{split}|B{B}"] = cell
    return out


def router_part(run: str, ctrl: str) -> dict:
    """ws_router.py logic: the learner answers when it finds a consistent program, else the memoryless LLM."""
    P = W.paths(run)
    out = {}
    llm = {s: {r["tid"]: r for r in rows(CA / f"ws_memless_{s}.jsonl")} for s in SPLITS}
    for E in CKPTS:
        for B in BUDGETS:
            for who, path in (("invention", lambda s: P["trusted"] / f"scored_eval_E{E}_{s}_B{B}.jsonl"),
                              ("control", lambda s: WS / ctrl / f"eval_E{E}_{s}_B{B}_full.jsonl")):
                tot = {"n": 0, "claimed": 0, "router_correct": 0, "usd": 0.0}
                ok = True
                for s in SPLITS:
                    p = path(s)
                    if not p.exists():
                        ok = False
                        break
                    L = {r["tid"]: r for r in rows(p)}
                    ids = [t for t in L if t in llm[s]]
                    claimed = [t for t in ids if L[t]["solved"]]
                    tot["n"] += len(ids)
                    tot["claimed"] += len(claimed)
                    tot["router_correct"] += sum((L[t]["correct_all"] if t in claimed else all(llm[s][t]["right"]))
                                                 for t in ids)
                    tot["usd"] += sum(llm[s][t]["usd"] for t in ids if t not in claimed)
                if ok and tot["n"]:
                    out[f"E{E}|B{B}|{who}"] = {**tot, "usd_per_task": tot["usd"] / tot["n"]}
    n = sum(len(v) for v in llm.values())
    out["memoryless"] = {"n": n, "correct": sum(all(r["right"]) for v in llm.values() for r in v.values()),
                         "usd_per_task": sum(r["usd"] for v in llm.values() for r in v.values()) / n}
    return out


def verdicts(res: dict) -> dict:
    orders = list(res)
    v = {}

    def ev(o, E, split, B, who):
        c = res[o]["eval"].get(f"E{E}|{split}|B{B}", {})
        return c.get(who, {}).get("correct")
    # INV1
    inv1 = {o: {"adopted": len(res[o]["stream"]["adoptions"]),
                "verified_invention": res[o]["stream"]["verified"]["invention_incl_gate"],
                "verified_control": res[o]["stream"]["verified"]["control"],
                "attributable": res[o]["stream"]["attributable"]["n"]} for o in orders}
    grows = all(x["adopted"] >= 1 and x["verified_invention"] > x["verified_control"] for x in inv1.values())
    reach = all(x["attributable"] >= 10 for x in inv1.values())
    v["INV1"] = {"per_order": inv1,
                 "note": "verified_invention = verified at wake plus failed tasks re-solved and verified by the "
                         "gate or probation (the learner's corpus); at-wake-only counts are in the stream sections",
                 "grows (>=1 adopted and verified > control, every order)": grows,
                 "reach extended (>=10 attributable, every order)": reach,
                 "verdict": "supported" if grows else "not supported",
                 "reach_extended": "yes" if reach else "no"}
    # INV2
    cells = {f"{o}|B{B}": (ev(o, 1071, "EVAL_B", B, "invention"), ev(o, 1071, "EVAL_B", B, "control"))
             for o in orders for B in BUDGETS}
    complete = all(a is not None and b is not None for a, b in cells.values())
    v["INV2"] = {"cells (invention, control) EVAL_B correct at E1071": cells,
                 "correct_via_invented": {f"{o}|B{B}": res[o]["eval"].get(f"E1071|EVAL_B|B{B}", {})
                                          .get("invention", {}).get("correct_via_invented") for o in orders
                                          for B in BUDGETS},
                 "verdict": ("supported" if all(a >= b for a, b in cells.values()) else "not supported")
                 if complete else "incomplete"}
    # INV3
    cells = {f"{o}|B{B}": (ev(o, 1071, "EVAL_C", B, "invention"), ev(o, 1071, "EVAL_C", B, "control"))
             for o in orders for B in BUDGETS}
    complete = all(a is not None and b is not None for a, b in cells.values())
    via = {o: max((res[o]["eval"].get(f"E1071|EVAL_C|B{B}", {}).get("invention", {}).get("correct_via_invented")
                   or 0) for B in BUDGETS) for o in orders}
    v["INV3"] = {"cells (invention, control) EVAL_C correct at E1071": cells,
                 "no harm (not below control by more than 1, every cell)":
                 all(a >= b - 1 for a, b in cells.values()) if complete else None,
                 "EVAL_C correct via invented (max over budgets)": via,
                 "transfer beyond experienced concepts (>=1 in every order)": all(x >= 1 for x in via.values()),
                 "verdict": ("incomplete" if not complete else
                             "supported" if all(a >= b - 1 for a, b in cells.values()) else "not supported"),
                 "transfer_beyond": "yes" if all(x >= 1 for x in via.values()) else "no"}
    # INV4
    share = {o: res[o]["stream"]["attributable"]["second_half_wake_share"] for o in orders}
    spend = {f"{o}|B{B}": (res[o]["router"].get(f"E1071|B{B}|invention", {}).get("usd_per_task"),
                           res[o]["router"].get(f"E1071|B{B}|control", {}).get("usd_per_task"))
             for o in orders for B in BUDGETS}
    complete = all(a is not None and b is not None for a, b in spend.values())
    a1 = all(x is not None and x >= 0.5 for x in share.values())
    a2 = all(a < b for a, b in spend.values()) if complete else None
    v["INV4"] = {"second-half attributable solved at wake (share; needs >= 0.5)": share,
                 "router LLM $ per EVAL task at E1071 (invention, control); pooled EVAL_B+EVAL_C": spend,
                 "wake share part": a1, "router spend part (lower in every order and budget)": a2,
                 "verdict": "incomplete" if a2 is None else ("supported" if a1 and a2 else "not supported")}
    return v


def fmt(x):
    if isinstance(x, float):
        return f"{x:.4f}" if x < 1 else f"{x:.1f}"
    return str(x)


def write_md(res: dict, ver: dict, path: Path) -> None:
    L = ["# Amendment I1 results: learned growth of the representation (DEV)", "",
         "Invention runs (v3: seed-first feedback, wider probation checks) against their no-invention controls "
         "(`L1_main`, `L1_shuf`; same code, order and schedule). Auto-generated tables (`ws_invent_analyze.py`; "
         "the narrative is `ws_invent_results.md`). Counts, signatures and docs only.", "", "## Verdicts", ""]
    for k in ("INV1", "INV2", "INV3", "INV4"):
        L.append(f"- **{k}: {ver[k]['verdict']}**")
        for kk, vv in ver[k].items():
            if kk != "verdict":
                L.append(f"  - {kk}: `{json.dumps(vv)}`")
    for o, r in res.items():
        s = r["stream"]
        L += ["", f"## Order: {o} (`{r['run']}` vs `{r['control']}`)", "",
              f"- Identical to the control for the first {s['identical_to_control_for_first_positions']} positions; "
              f"first adoption at E = {s['first_adoption_E']}.",
              f"- Verified experience tasks: control {s['verified']['control']}; invention at wake "
              f"{s['verified']['invention_at_wake']}, including gate/probation re-solves "
              f"{s['verified']['invention_incl_gate']}.",
              f"- Solved at wake: control {s['solved_at_wake']['control']}, invention {s['solved_at_wake']['invention']}"
              f". Selected test-correct at wake: control {s['test_correct_selected_at_wake']['control']}, invention "
              f"{s['test_correct_selected_at_wake']['invention']}.",
              f"- Attributable tasks (corpus program calls an invented primitive): **{s['attributable']['n']}** "
              f"({s['attributable']['test_correct']} test-correct). By how / half: "
              f"`{json.dumps(s['attributable']['by_how_and_half'])}`. Second-half wake share: "
              f"{fmt(s['attributable']['second_half_wake_share'])}.",
              f"- Family concentration: {s['attributable']['families']} families; top family share "
              f"{fmt(s['attributable']['top_family_share'])}. By concept: "
              f"`{json.dumps(s['attributable']['by_concept'])}`.",
              f"- Flips not attributable to invention: `{json.dumps(s['flips_vs_control'])}`.",
              f"- Model spend: ${s['usd']['total']:.3f} total; per adoption "
              f"{fmt(s['usd']['per_adoption'])}; per attributable task {fmt(s['usd']['per_attributable_task'])}.",
              f"- Proposals: `{json.dumps(s['proposals'])}`.",
              f"- Probation: `{json.dumps(s['probation'])}`.",
              f"- CPU s: `{json.dumps({k: round(v, 1) for k, v in s['cpu_s'].items()})}`; wall s: "
              f"`{json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in s['wall_s'].items()})}`.",
              "", "### Adoptions", "", "| name | signature | adopted at E | via | attributable tasks | doc (model) |",
              "|---|---|---|---|---|---|"]
        for a in s["adoptions"]:
            L.append(f"| {a['name']} | {a['signature']} | {a['adopted_E']} | {a['via']} | {a['attributable_tasks']} | "
                     f"{a['doc']} |")
        L += ["", "### Frozen evaluation (solved / correct; invention vs control)", "",
              "| cell | invention | via invented (correct / selected) | control |", "|---|---|---|---|"]
        for k, c in r["eval"].items():
            i, cc = c.get("invention"), c.get("control")
            L.append(f"| {k} | {'' if not i else f'{i['solved']} / {i['correct']}'} | "
                     f"{'' if not i else f'{i['correct_via_invented']} / {i['selected_uses_invented']}'} | "
                     f"{'' if not cc else f'{cc['solved']} / {cc['correct']}'} |")
        L += ["", "### Router view (pooled EVAL_B + EVAL_C; memoryless LLM answers what the learner does not claim)",
              "", "| cell | claimed | router correct | LLM $ / task |", "|---|---|---|---|"]
        for k, c in r["router"].items():
            if k == "memoryless":
                L.append(f"| memoryless LLM | 0 | {c['correct']} | {c['usd_per_task']:.5f} |")
            else:
                L.append(f"| {k} | {c['claimed']} | {c['router_correct']} | {c['usd_per_task']:.5f} |")
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="main:inv_main:L1_main,shuf:inv_shuf:L1_shuf")
    ap.add_argument("--out", default="ws_invent_results")
    a = ap.parse_args()
    S = TaskStore()
    res = {}
    for spec in a.runs.split(","):
        o, run, ctrl = spec.split(":")
        if not (W.paths(run)["box"] / "stream.jsonl").exists():
            continue
        res[o] = {"run": run, "control": ctrl, "stream": stream_part(S, run, ctrl), "eval": eval_part(run, ctrl, S),
                  "router": router_part(run, ctrl)}
        try:
            sys.path.insert(0, str(W.TRACK / "experiments" / "swm3" / "transfer"))
            from swm2.carc.budget import SessionBudget
            res[o]["stream"]["usd"]["ledger_run"] = SessionBudget("/home/user/carc/session").spent(f"p5inv_{run}")
        except Exception:                                # noqa: BLE001
            pass
    ver = verdicts(res) if len(res) >= 1 else {}
    out = {"results": res, "verdicts": ver}
    (RES / f"{a.out}.json").write_text(json.dumps(out, indent=1))
    write_md(res, ver, RES / f"{a.out}_tables.md")
    print(json.dumps(ver, indent=1))


if __name__ == "__main__":
    main()
