"""Independent equivalence by partition refinement, plus script and timing checks."""
import numpy as np
import json
from lift_eval import task
from word_agent import deploy_from_arrays
from lift_model import practice,compile_list,mix
from word_software import software
from grow_other import other
from random import Random
from lift import investigate
from grow_agent import export


def equal(a,b):
    if b is None:return False
    n=len(a["labels"])
    trans=a["graph"]+[[i+n for i in row] for row in b["graph"]]
    partition=a["labels"]+b["labels"]
    while True:
        d={}
        new=[]
        for l,r in zip(partition,trans):
            q=(l,*(partition[i] for i in r))
            new.append(d.setdefault(q,len(d)))
        if new[0]!=new[n]:return False
        if len(d)==len(set(partition)):return True
        partition=new


def audit(rows):
    result={}
    for row in rows:
        base=51000000+row["i"]*10000
        runs=[(software if j<4 else other)(base+j,2) for j in range(8)]
        Random(base+11).shuffle(runs)
        h,log=practice(runs,base+111)
        b=compile_list(mix(h))
        assert [list(v) for v in log]==row["acquisition"]
        for j,k in enumerate(("queue","editor","mixed","novel")):
            r=result.setdefault(k,dict(checked=0,correct=0,too_early=0,miss=[],false_confident=[]))
            for n in (3,4,5):
                s=base+1000+j*100+n
                v=row["scores"][k][n-3]
                run,a=task(k,n,s)
                ref=deploy_from_arrays(a["graph"],a["labels"])
                g=Random(s+345)
                for _ in range(50):
                    actions=g.choices(range(4),k=60)
                    assert run(actions)==ref(actions)
                t,z,notes=investigate(b,run,s+90)
                e=export(b,z,t)
                r["checked"]+=1
                hit=equal(a,e)
                assert hit==v["live"][0]
                r["correct"]+=int(hit)
                if not hit:r["miss"].append([row["i"],n,notes[-1][0]])
                if v["live"][6] and not v["live_stop"][0]:
                    r["false_confident"].append([row["i"],n,v["live"][5]])
                    r["too_early"]+=int(v["live"][5]<32)
                if row["i"]==0 and n==4:
                    assert e==v["example"][2]
    return result


if __name__=="__main__":
    import sys
    print(json.dumps(audit([json.loads(l) for l in open(sys.argv[1])]),separators=(",",":")))
