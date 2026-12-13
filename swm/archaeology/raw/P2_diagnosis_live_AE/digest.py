"""Per-episode digest for manual failure classification (writes to out/digest_<run>.txt; contains rubric detail)."""
import json, glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ACC = os.path.abspath(os.path.join(HERE, "..", "..", "..", "results", "p2_dev", "acceptance"))
RUNS = {"A": "A/ab_live/system", "E_on": "E/ab_live/system_on", "E_off": "E/ab_live/system_off"}

def short(x, n):
    s = x if isinstance(x, str) else json.dumps(x, default=str)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."

for run, sub in RUNS.items():
    out = open(os.path.join(HERE, "out", f"digest_{run}.txt"), "w")
    for p in sorted(glob.glob(os.path.join(ACC, sub, "episodes", "*.json"))):
        ep = json.load(open(p))
        rep = json.load(open(os.path.join(HERE, "out", "replay", f"{run}__{ep['episode']}.json")))
        fb = ep["feedback"]
        trs = ep["transitions"]
        writes = [t for t in trs if t["action"] == "api_fetch" and str(t["args"].get("method", "GET")).upper() != "GET"]
        errs = [t for t in trs if not t["ok"]]
        wm_calls = [c for c in ep["tool_calls"] if c["plugin"]]
        turns_wm_only = len({c["turn"] for c in ep["tool_calls"]} - {c["turn"] for c in ep["tool_calls"] if not c["plugin"]})
        first_write = writes[0]["step"] if writes else None
        print(f"\n######## {run} {ep['episode']} t={ep['t']} {ep['ref']} score={fb['score']:.2f} succ={int(fb['success'])} "
              f"stopped={ep['stopped']} actions={len(trs)} writes={len(writes)} (ok {sum(t['ok'] for t in writes)}) "
              f"first_write_step={first_write} errors={len(errs)} plugin_calls={len(wm_calls)} wm_only_turns={turns_wm_only}", file=out)
        print("INSTR:", short(ep["instruction"], 1400), file=out)
        for a in rep["assertions"]:
            if a.get("excluded"):
                continue
            print(("  PASS " if a["passed"] else "  FAIL ") + a["type"] + " " + short(a["params"], 260), file=out)
        for t in trs:
            if t["action"] == "api_search":
                continue
            m = t["args"].get("method", "")
            u = t["args"].get("url", "")
            body = t["args"].get("body") or t["args"].get("params") or ""
            print(f"   s{t['step']:02d} t{t['turn']:02d} {m} {short(u, 110)} {short(body, 230 if m != 'GET' else 120)} -> "
                  f"{'ok' if t['ok'] else 'ERR'} {short(t['observation'], 160 if not t['ok'] or m != 'GET' else 90)}", file=out)
        for n in ep.get("notes", []):
            print(f"   NOTE after s{n['step']}: {short(n['text'], 400)}", file=out)
        print("FINAL:", short(ep["final"], 500), file=out)
    out.close()
