"""Compact digest of failing episodes: instruction, failed assertions, writes, errors, final (out/, gitignored)."""
import json, glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ACC = os.path.abspath(os.path.join(HERE, "..", "..", "..", "results", "p2_dev", "acceptance"))
RUNS = {"A": "A/ab_live/system", "E_on": "E/ab_live/system_on", "E_off": "E/ab_live/system_off"}
def short(x, n):
    s = x if isinstance(x, str) else json.dumps(x, default=str)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."
run = sys.argv[1]; eps = sys.argv[2:]
for p in sorted(glob.glob(os.path.join(ACC, RUNS[run], "episodes", "*.json"))):
    ep = json.load(open(p))
    if eps and ep["episode"] not in eps:
        continue
    rep = json.load(open(os.path.join(HERE, "out", "replay", f"{run}__{ep['episode']}.json")))
    if ep["feedback"]["score"] >= 1.0 and not eps:
        continue
    trs = ep["transitions"]
    print(f"\n#### {run} {ep['episode']} {ep['ref']} score={ep['feedback']['score']:.2f} stopped={ep['stopped']} actions={len(trs)}")
    print("INSTR:", short(ep["instruction"], 600))
    for a in rep["assertions"]:
        if not a.get("excluded") and not a["passed"]:
            print("  FAIL", a["type"], short(a["params"], 200))
    npass = sum(1 for a in rep["assertions"] if not a.get("excluded") and a["passed"])
    print(f"  ({npass} scored assertions passed)")
    reads = 0
    for t in trs:
        m = str(t["args"].get("method", "")).upper()
        if t["action"] == "api_fetch" and m != "GET" or not t["ok"]:
            if reads:
                print(f"   .. {reads} reads"); reads = 0
            body = t["args"].get("body") or t["args"].get("params") or ""
            print(f"   s{t['step']:02d} t{t['turn']:02d} {m} {short(t['args'].get('url',''), 90)} {short(body, 180)} -> {'ok' if t['ok'] else 'ERR'} {short(t['observation'], 110)}")
        else:
            reads += 1
    if reads:
        print(f"   .. {reads} reads")
    for n in (ep.get("notes", []) if os.environ.get("NOTES") else []):
        print(f"   NOTE s{n['step']}: {short(n["text"], 160)}")
    print("FINAL:", short(ep["final"], 350))
