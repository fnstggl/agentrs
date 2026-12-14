"""Count-only read-outs of the full arc2 seed-0 run (round 4), from the run directories on the VM disk:
    experiments/swm3/carc/vm.sh python experiments/swm3/carc/full_report.py
"""
import json, os
from collections import Counter
h=os.path.expanduser
from continual_arc.configs import build_schedule, test_schedule
smoke_s={x.task_id for x in build_schedule("arc2-smoke",0,epilogue=False).slots}
smoke_h={y.task_id for y in test_schedule("arc2-smoke",0,"held-out").slots}
def recs(n):
    p=h(f"~/swm/runs/carc/{n}/records.jsonl"); R=[json.loads(l) for l in open(p)]
    tr={}
    tp=h(f"~/swm/runs/carc/{n}/trace.jsonl")
    if os.path.exists(tp):
        for l in open(tp):
            e=json.loads(l); tr[e["step"]]=e
    for r in R: r["ev"]=tr.get(r["step"],{})
    return R
def agg(rs):
    n=len(rs)
    if not n: return None
    return {"n":n,"used":round(100*sum(r["cost"] for r in rs)/(16*n),2),"solved":round(100*sum(r["solved"] for r in rs)/n,1),
            "demos":round(sum(r["demo_requests"] for r in rs)/n,2),"wrong":round(sum(r["wrong_attempts"] for r in rs)/n,2)}
def exposure(rs):
    out={}
    for lab,lo,hi in (("first",0,0),("2-3",1,2),("4-6",3,5),("7+",6,99)):
        out[lab]=agg([r for r in rs if lo<=r["exposure_index"]<=hi])
    return out
ours=recs("f200_ours"); rst=recs("f200_reset")
seen=[r for i in range(4) for r in recs(f"f200_seen_p{i}")]
ho=[r for i in range(4) if os.path.exists(h(f"~/swm/runs/carc/f200_ho_p{i}/records.jsonl")) for r in recs(f"f200_ho_p{i}")]
ns=lambda rs,S:[r for r in rs if r["task_id"] not in S]
print("STREAM ours",agg(ours),"| no-smoke",agg(ns(ours,smoke_s)))
print("STREAM reset",agg(rst),"| no-smoke",agg(ns(rst,smoke_s)), "n records", len(rst))
print(" ours by exposure",exposure(ours)); print(" ours by exposure no-smoke",exposure(ns(ours,smoke_s)))
print(" reset by exposure",exposure(rst)); print(" exp2+ ours",agg([r for r in ours if r["exposure_index"]>0]),"reset",agg([r for r in rst if r["exposure_index"]>0]))
print("SEEN",agg(seen),"| no-smoke",agg(ns(seen,smoke_s)))
print("HELDOUT",agg(ho),"| no-smoke",agg(ns(ho,smoke_h)),"| smoke8",agg([r for r in ho if r["task_id"] in smoke_h]))
for name,rs in (("stream",ours),("seen",seen),("heldout",ho)):
    esc=[r for r in rs if r["ev"].get("esc_used")]
    trig=Counter(r["ev"].get("esc_trigger") for r in esc)
    print(name,"esc instances",len(esc),"tasks",len({r["task_id"] for r in esc}),dict(trig),"with live strong program",sum(1 for r in esc if r["ev"].get("esc_live")),"solved",sum(r["solved"] for r in esc),
          "| zero-cost", sum(1 for r in rs if r["solved"] and r["cost"]==0 and not r["ev"].get("calls") and not r["ev"].get("esc_used")),
          "| unsolved",sum(1 for r in rs if not r["solved"]), "unsolved&escalated", sum(1 for r in esc if not r["solved"]))
    by=Counter(); ok=Counter()
    for r in rs:
        for s in r["ev"].get("submits",[]):
            by[s["kind"]]+=1; ok[s["kind"]]+=int(bool(s["correct"]))
    print("   submissions", {k:(ok[k],by[k]) for k in by})
ho_prog=sum(1 for r in ho if any(m[2] for m in r["ev"].get("members",[])))
print("heldout: instances ending with a consistent program",ho_prog,"of",len(ho))
esc_tasks={r["task_id"] for r in ours if r["ev"].get("esc_used")}
st=json.load(open(h("~/swm/runs/carc/f200_ours/final-state.json")))["stores"]
print("stream tasks escalated",len(esc_tasks),"of which with stored ensemble",sum(1 for t in esc_tasks if t in st["ens"]),"with escalated member",sum(1 for t in esc_tasks if any(m["origin"]=="escalated" for m in st["ens"].get(t,[]))))
print("tasks with ensemble",len(st["ens"]),"members",sum(len(v) for v in st["ens"].values()),"unsolved",[k for k,v in st["status"].items() if v=="unsolved"].__len__(), "esc counts",sorted(st.get("esc",{}).values()))
# per-task ours for the unsolved ones
bad=Counter(r["task_id"] for r in ours if not r["solved"]); print("stream unsolved instances per task",sorted(bad.values()))
bad=Counter(r["task_id"] for r in rst if not r["solved"]); print("reset unsolved instances per task",sorted(bad.values()), "tasks never solved by reset", sum(1 for t in {r['task_id'] for r in rst} if not any(r['solved'] for r in rst if r['task_id']==t)))
# published
for m in ("KP","KP0","KC","KC0"):
    P=[json.loads(l) for l in open(h(f"~/swm/carc/pub/{m}.records.jsonl"))]
    print(m,agg(P),"no-smoke",agg(ns(P,smoke_s)), "same task set as ours:", {r["task_id"] for r in P}=={r["task_id"] for r in ours}, "same instances:", [r["instance_seed"] for r in P]==[r["instance_seed"] for r in ours])
