import json, sys
from collections import Counter
from pathlib import Path
for tag in sys.argv[1:]:
    d = Path(f"/tmp/claude-0/s/037109926040/scratchpad/H/{tag}/H/toy_fake/system_small/ckpt/wm")
    hs = json.loads((d / "hypotheses.json").read_text())
    ev = [json.loads(l) for l in open(d / "events.jsonl")]
    rw = [h for h in hs if h["target"] == "reward"]
    print(f"== {tag}: hyps {len(hs)} reward hyps {len(rw)} status {dict(Counter(h['status'] for h in rw))}")
    print("   events by kind/target", dict(Counter((e['kind'], e['target']) for e in ev if e['target'] in ('reward',))))
    print("   all events", dict(Counter(e['kind'] for e in ev)))
    for h in sorted(rw, key=lambda h: h.get("created_n", 0))[:40]:
        st = h["stats"]
        print(f"   n={h.get('created_n'):3d} {h['status']:9s} {st['correct']}/{st['n']} {h['proposer']:12s} {('IF ' + ' AND '.join(str(l) for l in h.get('lits', [])))[:90]} -> {h.get('pred')}")
    tr = [json.loads(l) for l in open(d / "transitions.jsonl")]
    rv = [(t["action"], t["outcome"].get("reward"), t["t"]) for t in tr if "reward" in t["outcome"]]
    print("   reward outcomes", Counter((a, r) for a, r, _ in rv))
