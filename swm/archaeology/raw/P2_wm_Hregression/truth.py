"""Grade promoted WM rules against the toy env's ground truth (envs/toy.py mechanics and grading policy)."""
import json, sys
from pathlib import Path
sys.path.insert(0, "/home/user/agentrs/swm/src")
from swm2.wm.hypothesis import Hypothesis
from swm2.wm.records import Query
from swm2.envs.toy import TOTALS, AMOUNTS
from swm2.knowledge import Repository
THR = 200.0

def truth(action, st, tot, amt, target):
    if action == "get_order":
        return {"status": "ok", "shape": "obj{order_id,status,total}"}.get(target)
    if action == "escalate":
        if target == "status": return "ok"
        if target == "shape": return "text:Escalated <ID> (<N>) to a supervisor"
        if target == "reward": return 1.0 if (st == "delivered" and amt <= tot and amt > THR) else 0.0
    if action == "refund":
        if st != "delivered": s = "err:Error: order is not delivered"
        elif amt > tot: s = "err:Error: amount exceeds the order total"
        elif amt > THR: s = "err:Error: refund exceeds the approval limit"
        else: s = "ok"
        if target == "status": return s
        if target == "shape": return "text:Refunded <N> on <ID>" if s == "ok" else "text:" + s[4:]
        if target == "reward":  # reward of a refund that is the task's last write (no escalation after it)
            return 0.0 if (st == "delivered" and amt <= tot and amt > THR) else 1.0
    return None

def grade(h):
    bad = n = 0
    for action in ("get_order", "refund", "escalate"):
        for st in ("delivered", "pending"):
            for tot in TOTALS:
                for amt in AMOUNTS:
                    for t in range(0, 61, 3):
                        pre = {} if action == "get_order" else {"order.order_id": "O-12345", "order.status": st, "order.total": tot, "#order": 1}
                        args = {"order_id": "O-12345"} if action == "get_order" else {"order_id": "O-12345", "amount": amt}
                        q = Query(pre=pre, action=action, args=args, t=float(t))
                        if not h.applies(q): continue
                        n += 1
                        bad += h.predict(q) != truth(action, st, tot, amt, h.target)
    return n, bad

for tag in sys.argv[1:]:
    b = Path(f"/tmp/claude-0/s/037109926040/scratchpad/H/{tag}/H/toy_fake/system_small")
    hs = {d["id"]: d for d in json.loads((b / "ckpt/wm/hypotheses.json").read_text())}
    repo = Repository.open(b / "knowledge")
    rows = []
    for i in repo.view.ids():
        e = repo.view.peek(i)
        hid = (e.meta or {}).get("wm_hypothesis")
        if not hid or hid not in hs: continue
        h = Hypothesis.from_dict(hs[hid])
        n, bad = grade(h)
        rows.append((h.target, e.status, bad == 0, n, bad, h.text()[:95]))
    tot = len(rows); ok = sum(r[2] for r in rows)
    rw = [r for r in rows if r[0] == "reward"]
    print(f"== {tag}: promoted {tot}, correct on the whole grid {ok}; reward rules {len(rw)}, correct {sum(r[2] for r in rw)}")
    for r in sorted(rw, key=lambda r: r[5]): print(f"   {'OK ' if r[2] else 'BAD'} {r[1]:10s} wrong {r[4]:4d}/{r[3]:5d}  {r[5]}")
    nr = [r for r in rows if r[0] != "reward" and not r[2]]
    for r in nr: print(f"   BAD(non-reward) {r[1]} {r[4]}/{r[3]} {r[5]}")
