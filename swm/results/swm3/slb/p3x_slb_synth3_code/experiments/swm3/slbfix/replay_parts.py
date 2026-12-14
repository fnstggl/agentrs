"""Offline replay of the MULTI-PART machinery over recorded serving episodes (no model call, no environment).

    replay_parts.py --episodes <dir> [--n 200] [--out <json>]

The first ``--n`` recorded episodes are the learner's table (``block.add_episode``, focus mode). No learner model
runs: for every single-request type the pre-analysis candidates (``analysis.analyse``) are written through
``Rulebook.rule_set`` (so the machine check, the removal of accidental conditions and the classes are the real
ones), and for every multi-part type the combination read off the recorded decisions (``block.combo_candidate``)
is written through ``Rulebook.combine_set`` (checked on the recorded multi-part cases). Then, for every recorded
multi-part episode (in the table, and the later ones the "learner" never saw):

  * the parts and their joined facts (how many parts got the facts of their own lookups);
  * the per-part decisions the rules give, and the decision of the whole request by the combination;
  * the recorded decision against it: when the system's decision is fully determined --
        right     it equals the recorded one and that scored 100
        wrong     it equals the recorded one and that scored below 100, or differs from a recorded 100
        changes   it differs from a recorded decision that scored below 100 (the only place to gain)
    otherwise ``open`` (a part is left to the documents), split into compatible / incompatible with the record;
  * the guard (``block.guard_parts``, binding rules only) on the RECORDED decision call: fired on a call that
    scored 100 (a false alarm) or on one that scored below 100 (a failure it would have stopped).

Only recorded facts, decisions and scalar scores are used.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
sys.path.insert(0, str(HERE.parent))

from swm2.learner import analysis as an_  # noqa: E402
from swm2.learner import block as B  # noqa: E402
from swm2.learner import rulecheck as rc  # noqa: E402

import replay  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="")
    ap.add_argument("--show", type=int, default=3)
    a = ap.parse_args()
    recs = replay.load(Path(a.episodes))
    root = Path(tempfile.mkdtemp(prefix="replay_parts_"))
    state: dict = {}
    for r in recs[: a.n]:
        B.add_episode(root, state, r, focus=True)
    st = state[B.STATE_KEY]
    cases = B.cases_of(root, st)
    kinds = B.by_kind(cases)
    by_id = {r["id"]: r for r in recs}
    log: list[str] = []
    for kind in sorted(kinds):
        if B.parts_setup(st, kind, cases) is not None:
            continue
        book = B.Rulebook(st, by_id, budget_tokens=4000, max_writes=40, block=1, history=[], cases=cases, kind=kind)
        for c in an_.analyse(kinds[kind], kind, an_.generic_args(cases))["candidates"]:
            res = book.rule_set(None, {"applies_to": "candidate", "rule": "pre-analysis candidate", "when": c["when"],
                                       "decision_action": c["decision_action"], "decision_args": c["decision_args"]})
            log.append(f"[{kind}] {rc.when_text(c['when'][1:]) or 'default'} => "
                       f"{rc.call_text(c['decision_action'], c['decision_args'])}: {res.observation[:150]}")
    B.recheck(st, cases)
    combos = {}
    for kind in sorted(kinds):
        view = B.parts_setup(st, kind, cases)
        if view is None:
            continue
        rows = B.combo_rows(st, kind, cases, view)
        cand = B.combo_candidate(rows, kinds.get(view["pk"], []), view)
        book = B.Rulebook(st, by_id, budget_tokens=4000, max_writes=4, block=1, history=[], cases=cases, kind=kind)
        res = book.combine_set(None, cand or {})
        combos[kind] = {"parts_as": view["pk"], "candidate": cand, "written": res.ok, "answer": res.observation[:400]}
    later = B.with_kinds(st, [rc.case_of(r) for r in recs[a.n:]])
    rep: dict = {"episodes": len(recs), "table": len(cases), "rules": {k: sum(1 for r in st["rules"].values()
                 if r["status"] == k) for k in ("settled", "tentative", "contradicted")}, "combos": combos,
                 "rule_writes": log, "by_kind": {}}
    shown = collections.Counter()
    samples = []
    for name, cs in (("table", cases), ("later", later)):
        for c in cs:
            kind = str(c["facts"].get(rc.KIND_FIELD))
            view = (st.get("part_kinds") or {}).get(kind)
            combo = (st.get("combos") or {}).get(kind)
            if not view or not (c.get("parts") or {}).get(view["member"]):
                continue
            d = rep["by_kind"].setdefault(kind, {}).setdefault(name, collections.Counter())
            parts, rules = B.parts_of_case(st, c, view)
            d["cases"] += 1
            d["parts"] += len(parts)
            d["parts_decided_by_rule"] += sum(1 for r in rules if r is not None)
            tied = {v for p in parts for v in p["member"].values() if isinstance(v, str) and len(v) >= 4}
            if tied:
                looked = {str(v) for _, args, _ in c.get("lk") or [] for v in args.values()}
                d["parts_with_own_lookup"] += sum(1 for p in parts if {v for v in p["member"].values()
                                                                       if isinstance(v, str)} & looked)
                d["parts_needing_lookup"] += len(parts)
            full = c["score"] >= 1.0
            d["recorded_100"] += int(full)
            if combo:
                outs = [None if r is None else (r["decision_action"], dict(r.get("decision_args") or {})) for r in rules]
                call, det = rc.combo_predict(combo, parts, outs)
                ok, _, _ = rc.combo_judge(combo, parts, outs, c.get("calls") or [])
                if det and call is not None:
                    d["right" if ok and full else "wrong" if ok or full else "changes"] += 1
                else:
                    d["open_compatible" if ok else "open_incompatible"] += 1
                    d["open_compatible_100" if ok and full else "open_incompatible_100" if full else "open_below"] += 1
                calls = c.get("calls") or []
                if calls:
                    steps = [{"action": lk_[0], "args": lk_[1], "ok": True, "obs": "", "read": True} for lk_ in []]
                    rec = by_id[c["id"]]
                    steps = [s for s in rec["steps"] if s["read"]]
                    g = B.guard_parts(st, steps, calls[0][0], calls[0][1], rec["instruction"])
                    if g:
                        d["guard_fired_on_100" if full else "guard_fired_on_below"] += 1
                if shown[kind] < a.show and name == "later":
                    shown[kind] += 1
                    brief = B.parts_briefing(st, c)
                    samples.append({"id": c["id"], "kind": kind, "score": c["score"], "recorded": calls,
                                    "briefing": brief[0] if brief else None})
    rep["by_kind"] = {k: {n: dict(v) for n, v in d.items()} for k, d in rep["by_kind"].items()}
    rep["samples"] = samples
    rep["briefing"] = B.render(st["rules"], None, st)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("samples", "briefing", "rule_writes")}, indent=1,
                     default=str))
    print("\n".join(log))
    for s in samples:
        print(f"\n--- {s['id']} [{s['kind']}] recorded score {s['score']} decided {json.dumps(s['recorded'])[:300]}\n"
              f"{s['briefing']}")
    print("\n" + rep["briefing"])


if __name__ == "__main__":
    main()
