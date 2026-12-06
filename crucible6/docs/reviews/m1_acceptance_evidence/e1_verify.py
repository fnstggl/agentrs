"""Independent recomputation of E1 from the raw stores (copy): verify every run, check checkpoint hashes,
alive counts at the continuation/fork checkpoints, last checkpoint with a living agent, forged log rejection."""
import json, sys, os
from multiprocessing import Pool
import numpy as np
from crucible6.kernel.store import RunStore, ReplayDivergence
from crucible6.kernel import canon
D = sys.argv[1]
rows = {f"{r['label']}-{r['config']}-{r['seed_used']}": r for r in map(json.loads, open(os.path.join(D, "worlds.jsonl")))}

def one(name):
    r = rows[name]; root = os.path.join(D, "stores", name); out = {"unit": name}
    live = RunStore(root, "live")
    cks = live.checkpoints()
    alive = {}
    for c in cks:
        st = live.load(c["state_sha"])
        assert canon.state_hash(st, live.cfg) == c["state_sha"]
        alive[int(c["tick"])] = int(st["agent_alive"].sum())
    out["ckpt_hashes_ok"] = len(cks)
    out["last_ckpt_with_alive"] = max([t for t, a in alive.items() if a > 0], default=None)
    ct = r["checks"]["continue_fresh_process"]["from_tick"]
    out["alive_at_continue"] = alive.get(ct)
    out["alive_at_fork"] = alive.get(r["checks"]["fork_counterfactual"]["fork_tick"])
    v = live.verify(); out["live_verify_ticks"] = v["ticks"]; out["live_tick_hashes"] = v["tick_hashes"]
    final = live.replay(cks[0]["state_sha"], live.head_tick)
    out["live_final_equal_record"] = canon.state_hash(final, live.cfg) == r["live"]["final_hash"]
    for child in ("live.cf", "live.rep"):
        cs = RunStore(root, child); out[child + "_verify_to"] = cs.verify()["to_tick"]
    rep, liv = RunStore(root, "live.rep"), live
    fk = r["checks"]["fork_counterfactual"]["fork_tick"]
    out["rep_actions_equal"] = bool(np.array_equal(rep.actions(fk, liv.head_tick), liv.actions(fk, liv.head_tick)))
    out["rep_history_equal_tickhashes"] = rep.tick_hashes(fk, liv.head_tick) == liv.tick_hashes(fk, liv.head_tick)
    fs = RunStore(root, "forged")
    try:
        fs.replay(fs.checkpoints()[0]["state_sha"], fs.head_tick); out["forged_caught"] = None
    except ReplayDivergence as e:
        out["forged_caught"] = (e.tick, e.kind)
    # how many actions differ between forged and live logs
    n = fs.head_tick
    out["forged_actions_diff"] = int((fs.actions(0, n) != live.actions(0, n)).sum())
    return out

if __name__ == "__main__":
    with Pool(4) as p:
        for o in p.imap(one, sorted(rows)):
            print(json.dumps(o), flush=True)
