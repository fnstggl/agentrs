import json, os, sys
from crucible6.kernel.store import RunStore
D = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(D, "runs.jsonl"))]
tot = live_kills = 0
for r in rows:
    s = RunStore(os.path.join(D, r["store_base"], "ref"), "run")
    alive = {int(c["tick"]): int(s.load(c["state_sha"])["agent_alive"].sum()) for c in s.checkpoints()}
    last = max([t for t, a in alive.items() if a > 0], default=None)
    ks = []
    for a in r["attempts"]:
        if not a["landed"]:
            continue
        tot += 1
        # resume point after this kill = checkpoint_after; was an agent alive there?
        al = alive.get(a["checkpoint_after"], None)
        live_kills += bool(al)
        ks.append((a["kill"].get("stage") or "ext", a["checkpoint_after"], al))
    print(r["config"], r["seed_used"], "last_ckpt_with_alive", last, "landed kills (kind, resume_ckpt, alive_there)", ks)
print("landed", tot, "with >=1 alive agent at the resume checkpoint", live_kills)
