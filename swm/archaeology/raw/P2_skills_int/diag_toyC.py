"""Toy C anomaly diagnosis ($0, read-only on the recorded bundle).

Reads results/p2_dev/acceptance_skillsint/C/toy_fake/{system_on,system_off}/episodes/*.json and
skills_on/events.jsonl, and rebuilds per instance: the write decisions each arm made, where each write came from
(executor primitive, skill, retry), and the grader's expected decision. The expected decision is recomputed with the
toy's own evaluator (ToyShopDev.expected, same parameters as SKILLS_PREREG["toy_env"]); it is used only here, for
the diagnosis, never by the learner or the executor.

Usage:  cd swm && PYTHONPATH=src <swm venv python> archaeology/raw/P2_skills_int/diag_toyC.py [bundle_dir]
Writes: archaeology/raw/P2_skills_int/diag_toyC.json (and prints a summary).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWM = HERE.parents[2]
sys.path.insert(0, str(SWM / "src"))
from swm2.envs.toy import ToyShopDev  # noqa: E402

BUNDLE = Path(sys.argv[1]) if len(sys.argv) > 1 else SWM / "results/p2_dev/acceptance_skillsint/C/toy_fake"


def episodes(arm: str) -> dict[str, dict]:
    out = {}
    for p in sorted((BUNDLE / arm / "episodes").glob("ep*.json")):
        e = json.loads(p.read_text())
        out[e["ref"]] = e
    return out


def writes(e: dict) -> list[dict]:
    """Every write the episode made, in order, with its source (llm = executor primitive, skill:<name>)."""
    return [{"step": s["step"], "turn": s["turn"], "source": s["source"], "action": s["action"],
             "order": s["args"].get("order_id"), "amount": s["args"].get("amount"), "ok": s["ok"], "obs": s["obs"]}
            for s in e["wm"]["steps"] if s["action"] in ("refund", "escalate")]


def decisions(ws: list[dict]) -> dict[str, str]:
    """ToyShopEnv.execute's decision bookkeeping, replayed from the observed writes (escalate: setdefault, even when
    the order is not delivered; refund: overwrite, only when it succeeded)."""
    d: dict[str, str] = {}
    for w in ws:
        if w["action"] == "escalate" and w["ok"]:
            d.setdefault(w["order"], "escalate")
        elif w["action"] == "refund" and w["ok"]:
            d[w["order"]] = "refund"
    return d


def skill_uses() -> list[dict]:
    p = BUNDLE / "skills_on" / "events.jsonl"
    ev = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return [{**u["use"], "record_id": u["record_id"], "status_after": u["status_after"], "episode_ok": e["episode_ok"],
             "episode": e.get("episode")} for e in ev if e["kind"] == "settle" for u in e["settled"]]


def main() -> None:
    summ = json.loads((BUNDLE / "summary.json").read_text())
    n = summ["measured"]["tasks"]
    dev = ToyShopDev(n_tasks=n, seed=0, orders_per_task=(2, 2), p_pending=0.0)
    on, off = episodes("system_on"), episodes("system_off")
    assert set(on) == set(off) == set(dev.task_refs()), "arms ran different instance sets"
    uses = skill_uses()
    by_ref_uses: dict[str, list[dict]] = {}
    for u in uses:
        by_ref_uses.setdefault(u["instance"], []).append(u)
    rows = []
    for ref in dev.task_refs():
        reqs = dev.requests(ref)
        t = on[ref]["t"]
        assert t == off[ref]["t"], ref
        exp = {r.order_id: dev.expected(r, t) for r in reqs}
        why = {r.order_id: ("amount>total" if r.amount > r.total else
                            "amount>limit" if r.amount > dev.shop.thr(t) else "within limit") for r in reqs}
        row = {"ref": ref, "t": t, "expected": exp, "why": why}
        for arm, eps in (("on", on), ("off", off)):
            e = eps[ref]
            ws = writes(e)
            dec = decisions(ws)
            got = {o: dec.get(o, "none") for o in exp}
            row[arm] = {"success": bool(e["feedback"]["success"]), "decisions": got,
                        "wrong": {o: f"{got[o]} (expected {exp[o]})" for o in exp if got[o] != exp[o]},
                        "writes": [f"{w['source']}:{w['action']}({w['order']},{w['amount']:g})->"
                                   f"{'ok' if w['ok'] else w['obs']}" for w in ws],
                        "n_steps": len(e["wm"]["steps"]), "stopped": e.get("stopped"),
                        "executor_tokens": sum((e.get("usage_delta") or {}).get("executor", {}).get(k, 0) or 0
                                               for k in ("prompt_tokens", "completion_tokens"))}
        row["skill_uses"] = [{k: u.get(k) for k in ("skill", "ok", "readbacks_hold", "episode_ok", "status_after")}
                             for u in by_ref_uses.get(ref, [])]
        rows.append(row)

    comp = summ["measured"]["comparison"]["instances"]

    def rate(arm: str, refs: list[str]) -> float:
        rs = [r for r in rows if r["ref"] in refs]
        return round(sum(r[arm]["success"] for r in rs) / max(1, len(rs)), 4)

    all_refs = [r["ref"] for r in rows]
    used = sorted(by_ref_uses)
    # classify every wrong decision of each arm
    wrong_kinds: dict[str, Counter] = {"on": Counter(), "off": Counter()}
    for r in rows:
        for arm in ("on", "off"):
            for o, w in r[arm]["wrong"].items():
                src = [x for x in r[arm]["writes"] if f"({o}," in x]
                wrong_kinds[arm][f"{w} | {r['why'][o]} | via {' ; '.join(src) or 'no write'}"] += 1
    # paired outcome on every instance and on the comparison set
    pairs = Counter((r["on"]["success"], r["off"]["success"]) for r in rows)
    pairs_cmp = Counter((r["on"]["success"], r["off"]["success"]) for r in rows if r["ref"] in comp)
    # skill uses: the skill's own check vs the grader's verdict on the decision it made
    use_vs_grader = Counter()
    for r in rows:
        for u in by_ref_uses.get(r["ref"], []):
            use_vs_grader[(u["skill"], f"skill ok={u['ok']}", f"episode_ok={u['episode_ok']}")] += 1
    # decisions the skills made, vs expected
    skill_dec = Counter()
    for r in rows:
        for x in r["on"]["writes"]:
            if x.startswith("skill:"):
                o = x.split("(", 1)[1].split(",", 1)[0]
                act = x.split(":", 2)[1].split("(")[0]
                skill_dec[(act, f"expected {r['expected'][o]}", r["why"][o], "ok" if x.endswith("->ok") else "err")] += 1
    # differing instances: first divergence
    diverge = []
    for r in rows:
        if r["on"]["success"] != r["off"]["success"]:
            diverge.append({"ref": r["ref"], "t": r["t"], "on_success": r["on"]["success"],
                            "off_success": r["off"]["success"], "expected": r["expected"], "why": r["why"],
                            "on_writes": r["on"]["writes"], "off_writes": r["off"]["writes"],
                            "on_wrong": r["on"]["wrong"], "off_wrong": r["off"]["wrong"]})
    out = {
        "bundle": str(BUNDLE.relative_to(SWM)),
        "same_instance_set": True,
        "success_all60": {"on": rate("on", all_refs), "off": rate("off", all_refs)},
        "success_comparison_set": {"n": len(comp), "on": rate("on", comp), "off": rate("off", comp)},
        "success_instances_with_any_skill_use": {"n": len(used), "on": rate("on", used), "off": rate("off", used)},
        "success_instances_without_skill_use": {"n": len(all_refs) - len(used),
                                                "on": rate("on", [x for x in all_refs if x not in used]),
                                                "off": rate("off", [x for x in all_refs if x not in used])},
        "paired_all60_(on,off)": {str(k): v for k, v in sorted(pairs.items())},
        "paired_comparison_(on,off)": {str(k): v for k, v in sorted(pairs_cmp.items())},
        "steps_max": {"on": max(r["on"]["n_steps"] for r in rows), "off": max(r["off"]["n_steps"] for r in rows),
                      "max_actions_cfg": on[all_refs[0]]["config"]["max_actions"],
                      "max_turns_cfg": on[all_refs[0]]["config"]["max_turns"]},
        "stopped": {"on": dict(Counter(r["on"]["stopped"] for r in rows)),
                    "off": dict(Counter(r["off"]["stopped"] for r in rows))},
        "skill_use_vs_episode": {" | ".join(k): v for k, v in sorted(use_vs_grader.items())},
        "skill_writes_vs_expected": {" | ".join(k): v for k, v in sorted(skill_dec.items())},
        "wrong_decisions": {arm: dict(c.most_common()) for arm, c in wrong_kinds.items()},
        "diverging_instances": diverge,
        "rows": rows,
    }
    (HERE / "diag_toyC.json").write_text(json.dumps(out, indent=1, default=str))
    for k in ("success_all60", "success_comparison_set", "success_instances_with_any_skill_use",
              "success_instances_without_skill_use", "paired_all60_(on,off)", "paired_comparison_(on,off)",
              "steps_max", "stopped", "skill_use_vs_episode", "skill_writes_vs_expected", "wrong_decisions"):
        print(k, json.dumps(out[k], indent=1))
    print("diverging instances:", len(diverge))
    for d in diverge:
        print(json.dumps({k: d[k] for k in ("ref", "t", "on_success", "off_success", "why", "on_writes", "off_writes",
                                            "on_wrong", "off_wrong")}))


if __name__ == "__main__":
    main()
