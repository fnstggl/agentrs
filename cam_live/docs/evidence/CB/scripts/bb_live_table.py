"""BB: per-objective table of paired competence result files (evaluation only)."""
import json, sys
cols = ("achieved", "verified_value", "decisions", "executable_rate", "identical_repeats", "refusals_ignored",
        "distinct_operations", "notes_written", "seconds_per_decision")
print("| arm | objective | " + " | ".join(cols) + " | web pages / links / searches | oom | invalid |")
print("|" + "---|" * (len(cols) + 5))
for p in sys.argv[1:]:
    r = json.load(open(p))
    name = r.get("arm_name") or r.get("arm")
    for o in r.get("objectives", []):
        if "error" in o or "skipped" in o:
            print(f"| {name} | {o.get('family')}:{o.get('problem')} | {(o.get('error') or o.get('skipped'))[:60]} |")
            continue
        sl = o.get("staging_logs") or {}
        web = f"{sl.get('web_pages_ok', '')} / {sl.get('web_links_followed', '')} / {sl.get('web_searches', '')}" if sl else ""
        vals = []
        for c in cols:
            v = o.get(c)
            vals.append("" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v)))
        print(f"| {name} | {o['family']}:{o['problem']} | " + " | ".join(vals) +
              f" | {web} | {sum(v for k, v in (o.get('oom_retries') or {}).items() if k.startswith('oom:'))} | "
              f"{o.get('invalid') or ''} |")
