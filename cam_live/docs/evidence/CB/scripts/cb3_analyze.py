"""CB3 analysis (evaluation only): EV1 vs EV1-T per seed, paired differences, thinking statistics, and the
sentences of the reasoning that refer to the evidence / earlier results."""
import json, os, re, sys, statistics
R, OUT = sys.argv[1], sys.argv[2]
SEEDS = [0, 1]
KEYS = re.compile(r"(evidence|executed|repeat|P\(new|new result|refus|queued|already|again|rate limit|retry|"
                  r"same (action|result)|earlier|previous|did not change|no change|nothing new|approval)", re.I)

def objectives(path):
    if not os.path.exists(path):
        return {}
    r = json.load(open(path))
    return {o["family"]: o for o in r.get("objectives", []) if "decisions" in o}

def m(o):
    sl = o.get("staging_logs") or {}
    return {"verified_value": o.get("verified_value"), "decisions": o.get("decisions"),
            "identical_repeats": o.get("identical_repeats"), "distinct_operations": o.get("distinct_operations"),
            "notes_written": o.get("notes_written"), "refusals_ignored": o.get("refusals_ignored"),
            "pages": sl.get("web_pages_ok", o.get("pages_visited_distinct")), "links_followed": sl.get("web_links_followed"),
            "searches": sl.get("web_searches"), "seconds_per_decision": o.get("seconds_per_decision"),
            "by_operation": o.get("by_operation")}

table, diffs, think = {}, {}, {}
for seed in SEEDS:
    for arm in ("EV1", "EV1-T"):
        for fam, o in objectives(os.path.join(R, f"{arm}_s{seed}.json")).items():
            table.setdefault(fam, {}).setdefault(arm, {})[seed] = m(o)
    p = os.path.join(R, f"thinking_EV1-T_s{seed}.jsonl")
    if os.path.exists(p):
        rows = [json.loads(x) for x in open(p)]
        fin = [f for r in rows for f in r["finished"]]
        tok = [t for r in rows for t in r["think_tokens"]]
        hits = []
        for i, r in enumerate(rows):
            for s, t in enumerate(r["thinking"]):
                for sent in re.split(r"(?<=[.!?])\s+", t):
                    if KEYS.search(sent):
                        hits.append({"call": r["call"], "sample": s, "text": sent.strip()[:400]})
        think[seed] = {"calls": len(rows), "samples": len(fin), "finished_within_budget": sum(fin),
                       "mean_think_tokens": statistics.mean(tok) if tok else None,
                       "mean_seconds_think": statistics.mean(r["seconds_think"] for r in rows) if rows else None,
                       "mean_seconds_generate": statistics.mean(r["seconds_total"] for r in rows) if rows else None,
                       "evidence_sentences": len(hits), "calls_with_evidence_sentence":
                           len({h["call"] for h in hits}), "examples": hits[:60]}
for fam, arms in table.items():
    for k in ("verified_value", "decisions", "identical_repeats", "distinct_operations", "notes_written",
              "refusals_ignored", "pages", "links_followed", "searches", "seconds_per_decision"):
        d = []
        for seed in SEEDS:
            a = (arms.get("EV1-T") or {}).get(seed, {}).get(k)
            b = (arms.get("EV1") or {}).get(seed, {}).get(k)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                d.append(round(a - b, 3))
        if d:
            diffs.setdefault(fam, {})[k] = {"per_seed": d, "mean": round(statistics.mean(d), 3)}
json.dump({"table": table, "paired_differences_T_minus_EV1": diffs, "thinking": think}, open(OUT, "w"), indent=1)
for fam, v in diffs.items():
    print(fam)
    for k, x in v.items():
        print("   ", k, x["per_seed"], "mean", x["mean"])
for seed, t in think.items():
    print("seed", seed, {k: v for k, v in t.items() if k != "examples"})
