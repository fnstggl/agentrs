"""Print each E-ON L1 chain with its trigger transition, note, the next actions and the episode outcome (out/)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
ACC = os.path.abspath(os.path.join(HERE, "..", "..", "..", "results", "p2_dev", "acceptance", "E", "ab_live"))
ch = json.load(open(os.path.join(ACC, "chain_instances.json")))
def short(x, n):
    s = x if isinstance(x, str) else json.dumps(x, default=str)
    s = " ".join(s.split()); return s if len(s) <= n else s[:n-3] + "..."
for c in ch:
    ep = json.load(open(os.path.join(ACC, "system_on", "episodes", c["episode"] + ".json")))
    off = json.load(open(os.path.join(ACC, "system_off", "episodes", c["episode"] + ".json")))
    l1 = next(x for x in ep["wm"]["l1"] if x["chain_id"] == c["chain"])
    k = l1["step"]
    trs = ep["transitions"]
    tr = trs[k]
    print(f"\n=== {c['chain']} {ep['ref']} ON={ep['feedback']['score']:.2f} OFF={off['feedback']['score']:.2f} trigger={c['surprise']['why']} step={k}/{len(trs)} accepted={c['l1_accepted']}")
    print("  TRIG:", tr["action"], short(tr["args"], 160), "->", "ok" if tr["ok"] else "ERR", short(tr["observation"], 200))
    print("  OBS-CLASS:", short(c["surprise"].get("observed"), 120), "| predicted:", short(c["surprise"].get("predicted"), 80))
    print("  NOTE:", c["note"])
    for t in trs[k+1:k+4]:
        print(f"   next s{t['step']}: {t['action']} {short(t['args'], 150)} -> {'ok' if t['ok'] else 'ERR'} {short(t['observation'], 100)}")
