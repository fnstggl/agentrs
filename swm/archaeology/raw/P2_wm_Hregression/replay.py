"""Replay a saved WM stream (transitions.jsonl, reward amended at episode end) into a fresh WorldModel of the
imported swm2 and list the rules the ScriptedL2 promotion test accepts (supported, n >= 3, c == n).
usage: [SWM_SRC=src] replay.py TRANSITIONS.jsonl"""
import dataclasses, json, os, sys
sys.path.insert(0, os.environ.get("SWM_SRC", "/home/user/agentrs/swm/src"))
from swm2.wm.model import WorldModel
from swm2.wm.proposers import EnumerativeProposer
from swm2.wm.store import TransitionStore
trs = list(TransitionStore.load_jsonl(sys.argv[1]))
wm = WorldModel(proposers=[EnumerativeProposer()])
by_ep = {}
for tr in trs: by_ep.setdefault(tr.episode, []).append(tr)
for ep, lst in by_ep.items():
    pend = {}
    for tr in lst:
        out = dict(tr.outcome)
        r = out.pop("reward", None)
        if r is not None: pend[tr.id] = r
        wm.observe(dataclasses.replace(tr, outcome=out))
    for tid, r in pend.items():
        wm.amend(tid, {"reward": r})
prom = []
for hid, h in wm.hyps.items():
    st = wm.stats[hid]
    if h.status == "supported" and st.n >= 3 and st.c == st.n:
        prom.append((h.target, h.text()))
for t, x in sorted(prom): print(t, "|", x)
print("TOTAL", len(prom), "reward", sum(t == "reward" for t, _ in prom))
