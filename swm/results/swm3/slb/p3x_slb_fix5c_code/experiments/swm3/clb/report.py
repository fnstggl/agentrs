"""experiments/swm3/clb/report.py <results/swm3/clb/NAME> [...] -- summary of Continual Learning Bench runs.

Reads the benchmark's own trace files (copied by run_clb.py) and prints / writes ``summary.json`` per run: mean
reward, accuracy, queries, per-instance reward curve for the baseline and the run pass, thirds and stages, tokens and
cost by phase (from the usage events the adapter attached), and for runs of our adapter the store growth and the
reuse counts per instance (``instances`` of the system artifacts).
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from pathlib import Path


def load(path):
    """A trace file, plain or gzipped (large traces are committed as .json.gz)."""
    with (gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)) as f:
        return json.load(f)


def mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 4) if xs else None


def usage(trace):
    tot = {"calls": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    by = {}
    for it in trace.get("interactions", []):
        for part in ("respond", "observe"):
            for e in (it.get("usage", {}).get(part, {}) or {}).get("events", []) or []:
                k = e.get("call_type") or part
                b = by.setdefault(k, {"calls": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
                                      "cost_usd": 0.0})
                for d in (tot, b):
                    d["calls"] += int((e.get("metadata") or {}).get("calls", 1))
                    d["input_tokens"] += e.get("input_tokens") or 0
                    d["cached_input_tokens"] += e.get("cached_input_tokens") or 0
                    d["output_tokens"] += e.get("output_tokens") or 0
                    d["cost_usd"] += e.get("cost_usd") or 0.0
    for d in [tot, *by.values()]:
        d["cost_usd"] = round(d["cost_usd"], 4)
    return {"total": tot, "by_call_type": by}


def curve(trace, skip=(), order=None):
    out = sorted(trace.get("instance_outcomes", []), key=lambda o: o["instance_index"])
    if order:   # the baseline's workers all report index 0: align by instance id with the run's order
        pos = {iid: i for i, iid in enumerate(order)}
        out = sorted(out, key=lambda o: pos.get(o["instance_id"], 10 ** 6))
        for o in out:
            o["instance_index"] = pos.get(o["instance_id"], o["instance_index"])
    return [{"i": o["instance_index"] + 1, "id": o["instance_id"], "reward": o["reward"], "ok": bool(o.get("success")),
             "queries": (o.get("metadata") or {}).get("num_queries")} for o in out if o["instance_index"] + 1 not in skip]


def stats(c, n_total):
    r = {x["i"]: x["reward"] for x in c}
    third = n_total // 3
    sel = lambda a, b: mean(r[i] for i in range(a, b + 1) if i in r)  # noqa: E731
    return {"n": len(c), "mean_reward": mean(r.values()), "accuracy": mean(1.0 if x["ok"] else 0.0 for x in c),
            "mean_queries": mean(x["queries"] for x in c if x["queries"] is not None),
            "first_third": sel(1, third), "last_third": sel(n_total - third + 1, n_total),
            "stage1": sel(1, n_total // 2), "stage2": sel(n_total // 2 + 1, n_total),
            "curve": [r.get(i) for i in range(1, n_total + 1)]}


def summarize(d: Path) -> dict:
    out = {"run": d.name}
    runs = sorted(glob.glob(str(d / "clbench" / "*" / "traces" / "*" / "run_*.json*")))
    base = glob.glob(str(d / "clbench" / "*" / "traces" / "*" / "baseline.json*"))
    arts = sorted(glob.glob(str(d / "clbench" / "*" / "traces" / "*" / "artifacts" / "run_*" / "artifacts.json")))
    art = json.load(open(arts[0])) if arts else {}
    inst = art.get("instances") or []
    for x in inst:   # the first development run counted whole-action reuse under other names
        x.setdefault("skills_applied", sorted(set(x.get("skill_exact", []) + x.get("skill_similar", []))))
    skip = {x["t"] for x in inst if x.get("skipped")}
    if runs:
        tr = load(runs[0])
        n = len(tr.get("instance_outcomes", []))
        out["system"] = tr.get("system", {})
        out["n_instances"] = n
        out["run"] = {**stats(curve(tr, skip), n), "usage": usage(tr), "skipped": sorted(skip)}
    if base:
        tb = load(base[0])
        n = len(tb.get("instance_outcomes", []))
        order = [o["instance_id"] for o in sorted(tr["instance_outcomes"], key=lambda o: o["instance_index"])] if runs else None
        out["baseline"] = {**stats(curve(tb, order=order), n), "usage": usage(tb)}
        if runs:
            a, b = out["run"]["curve"], out["baseline"]["curve"]
            out["gain"] = mean(x - y for x, y in zip(a, b) if x is not None and y is not None)
    if inst and runs and any("new_code_lines" in x for x in inst):
        # shell-style tasks: what each instance did with code (counts only; available for plain systems too)
        rew = {c["i"]: c for c in curve(tr, skip)}
        out["code"] = [{"t": x["t"], "reward": rew.get(x["t"], {}).get("reward"), "outcome_seen": x.get("outcome"),
                        "steps": x["actions"], "skills_available": x.get("code_skills_available", 0),
                        "skills_called": len(x.get("code_skills_called", [])),
                        "called_unedited": len(x.get("code_skills_called_unedited", [])),
                        "called_after_edit": len(x.get("code_skills_called_after_edit", [])),
                        "new_data_lines": x.get("new_data_lines", 0),
                        "new_code_lines": x.get("new_code_lines", 0), "inline_code_lines": x.get("inline_code_lines", 0),
                        "files_written": x.get("files_written", 0), "scripts_run": x.get("scripts_run", 0),
                        "act_calls": x.get("act_usage", {}).get("calls"),
                        "act_input_tokens": x.get("act_usage", {}).get("input_tokens"),
                        "act_output_tokens": x.get("act_usage", {}).get("output_tokens"),
                        "act_cost_usd": x.get("act_usage", {}).get("cost_usd"),
                        "events": {k: len(v) for k, v in (x.get("code_events") or {}).items()}}
                       for x in inst if not x.get("skipped")]
        have = [r for r in out["code"] if r["skills_available"]]
        wi, wo = [r for r in have if r["skills_called"]], [r for r in have if not r["skills_called"]]
        ag = lambda rs: {"n": len(rs), **{k: mean(r[k] for r in rs if r[k] is not None) for k in  # noqa: E731
                                           ("reward", "steps", "new_code_lines", "act_input_tokens", "act_output_tokens")}}
        out["code_summary"] = {"instances_with_skills_available": len(have), "instances_calling_a_skill": len(wi),
                               "calling": ag(wi), "not_calling": ag(wo), "first": ag(out["code"][:1]),
                               "all": ag(out["code"])}
        if art.get("stores", {}).get("code") is not None:
            out["code_registry"] = [{"lines": e["lines"], "status": e["status"], "verified_t": e["t"],
                                     "outcomes": [round(o[1], 3) for o in e["outcomes"]], "calls": e["calls"],
                                     "documented": bool(e.get("text")), "doc_by_learner": bool(e.get("doc_by_learner")),
                                     "n_args": len((e.get("signature") or {}).get("args", [])),
                                     "n_reads": len((e.get("signature") or {}).get("reads", []))}
                                    for e in art["stores"]["code"].values()]
    if inst and art.get("stores", {}).get("episodes") is not None:
        stf = art["stores"]
        kinds = [k for k in ("map", "knowledge", "notes", "skills", "code") if k in stf]
        out["stores_final"] = {"tokens": stf["tokens"], "budgets": stf["budgets"], "episodes": stf["episodes"],
                               "n_blocks": stf["n_blocks"], "entries": {k: len(stf[k]) for k in kinds},
                               "stale": stf.get("stale"), "changes": [{k: c[k] for k in ("t", "everything")} | {
                                   "n_entities": len(c.get("entities", []))} for c in stf.get("changes", [])],
                               "pieces": [{"name": k, "uses": e.get("uses"), "tokens": len(e.get("tokens", [])),
                                           "stale": bool(e.get("stale"))} for k, e in stf["skills"].items()]}
        live = [x for x in inst if not x.get("skipped")]
        rew = {c["i"]: c for c in curve(tr, skip)} if runs else {}
        # per instance: store sizes at its start, what it took from them, how it went. No task text, no names of
        # things in the environment: counts only.
        out["growth"] = [{"t": x["t"], **x["memory_at_start"], "tokens": x["memory_tokens_at_start"],
                          "store_tokens": x.get("store_tokens_at_start"), "stale": x.get("stale_at_start"),
                          "events": [e.split(":")[0] + (":" + e.split(":")[1] if e.startswith("change") else "")
                                     for e in x.get("events", [])],
                          "actions": x["actions"], "queries": rew.get(x["t"], {}).get("queries"),
                          "reward": rew.get(x["t"], {}).get("reward"),
                          "skills_applied": len(x["skills_applied"]),
                          "skill_applications": x.get("skill_applications", len(x["skills_applied"])),
                          "pieces_admitted": len(x.get("pieces_admitted", [])),
                          "map_named": len(x["map_entities_named"]), "cited": len(x["cited"])} for x in inst]
        g = [r for r in out["growth"] if r["skills"] and r["queries"] is not None]
        wi, wo = [r for r in g if r["skills_applied"]], [r for r in g if not r["skills_applied"]]
        out["reuse"] = {
            "instances_with_memory": sum(1 for x in live if sum(x["memory_at_start"].values())),
            "instances_with_skills": sum(1 for x in live if x["memory_at_start"]["skills"]),
            "instances_applying_a_piece": sum(1 for x in live if x["skills_applied"]),
            "piece_applications": sum(x.get("skill_applications", len(x["skills_applied"])) for x in live),
            "distinct_pieces_applied": len({k for x in live for k in x["skills_applied"]}),
            "with_piece": {"n": len(wi), "mean_queries": mean(r["queries"] for r in wi), "mean_reward": mean(r["reward"] for r in wi)},
            "without_piece": {"n": len(wo), "mean_queries": mean(r["queries"] for r in wo), "mean_reward": mean(r["reward"] for r in wo)},
            "instances_naming_map_entity": sum(1 for x in live if x["map_entities_named"]),
            "distinct_map_entities_named": len({k for x in live for k in x["map_entities_named"]}),
            "instances_citing_memory": sum(1 for x in live if x["cited"]),
            "cited_counts": {p: sum(1 for x in live for c in x["cited"] if c.startswith(p))
                             for p in ("map:", "knowledge:", "skill:", "piece:")}}
        out["learn_sessions"] = [{"block": s["block"], "ops": s["ops"], "stopped": s["stopped"], "turns": s["turns"],
                                  "refused": len(s["refused"]), "rebuilding": s.get("rebuilding"),
                                  "compaction": ({k: (len(v) if isinstance(v, (list, dict)) and k == "evicted" else v)
                                                  for k, v in s["compaction"].items()} if s.get("compaction") else None),
                                  "tokens_after": s.get("tokens_after")}
                                 for s in art.get("learn_sessions", [])]
    (d / "summary.json").write_text(json.dumps(out, indent=1))
    return out


def show(o: dict) -> None:
    print(f"== {o.get('system', {}).get('name')} {o.get('system', {}).get('params', {}).get('model')} [{Path(sys.argv[1]).name if len(sys.argv) == 2 else ''}]")
    for ph in ("baseline", "run"):
        if ph in o and isinstance(o[ph], dict):
            s = o[ph]
            u = s["usage"]["total"]
            print(f" {ph:8s} n={s['n']} reward={s['mean_reward']} acc={s['accuracy']} queries={s['mean_queries']} "
                  f"thirds={s['first_third']}->{s['last_third']} stages={s['stage1']}/{s['stage2']} "
                  f"calls={u['calls']} in={u['input_tokens']} cached={u['cached_input_tokens']} out={u['output_tokens']} "
                  f"cost=${u['cost_usd']} by={ {k: v['cost_usd'] for k, v in s['usage']['by_call_type'].items()} }")
            print("   curve:", " ".join("--" if x is None else f"{x:.2f}" for x in s["curve"]))
    if "gain" in o:
        print(" gain (run - baseline):", o["gain"])
    if "code" in o:
        print(" code summary:", json.dumps(o["code_summary"]))
        print(" registry:", json.dumps(o.get("code_registry")))
        print(" t: reward (seen) | steps | skills available, called (unedited/after edit) | new code lines (+inline; data), files, scripts | act tokens in/out | events")
        for c in o["code"]:
            print(f"   {c['t']:2d}: {c['reward']} ({c['outcome_seen']}) | {c['steps']} | {c['skills_available']}, {c['skills_called']} "
                  f"({c['called_unedited']}/{c['called_after_edit']}) | "
                  f"{c['new_code_lines']} (+{c['inline_code_lines']}; {c['new_data_lines']}), {c['files_written']}, {c['scripts_run']} | "
                  f"{c['act_input_tokens']}/{c['act_output_tokens']} | {c['events']}")
    if "reuse" in o:
        print(" stores final:", {k: o["stores_final"][k] for k in ("tokens", "entries", "stale", "changes")})
        print(" reuse:", json.dumps(o["reuse"]))
        ls = o["learn_sessions"]
        print(" learner: sessions", len(ls), "refused writes", sum(x["refused"] for x in ls), "compactions",
              sum(1 for x in ls if x["compaction"]), "evictions",
              sum((x["compaction"] or {}).get("evicted", 0) or 0 for x in ls), "rebuild sessions",
              sum(1 for x in ls if x.get("rebuilding")))
        print(" t: entries map/knowledge/notes/skills, tokens, stale | queries reward | pieces applied (applications), "
              "admitted, map named, cited | events")
        for g in ([] if "code" in o else o["growth"]):
            st = g.get("stale") or {}
            print(f"   {g['t']:2d}: {g['map']}/{g['knowledge']}/{g.get('notes', '-')}/{g['skills']} {g['tokens']} "
                  f"stale {st.get('map', 0)}+{st.get('skills', 0)} | {g['queries']} {g['reward']} | "
                  f"{g['skills_applied']} ({g['skill_applications']}), {g['pieces_admitted']}, {g['map_named']}, "
                  f"{g['cited']} | {','.join(g['events'])}")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        show(summarize(Path(a)))
