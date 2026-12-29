"""Post-hoc checks of held-out scoring, not called by the investigator."""
import json
from random import Random
import numpy as np
from word_exact import _queue,_compare
from word_agent import deploy_from_arrays
from word_software import software
from grow_panel import reverse_rotation, teach
from grow_agent import investigate,export,infer
from grow_model import explore,access,solve
from grow_other import other

def audit():
    why={"queue":[0]*4,"other":[0]*4}
    total=0
    failures=[]
    twin=0
    for j in range(4):
        for line in open(f"grow_panel{j}.jsonl"):
            row=json.loads(line)
            seed=43000000+10000*row["i"]
            for fn,name,start in [(software,"queue",seed),(other,"other",seed+100)]:
                for i in range(4):
                    f=fn(start+i,2)
                    t,_=explore(f,start+i+411)
                    r=access(t) if t else None
                    if not r:why[name][0]+=1
                    else:
                        a,_,p=r
                        lam=tuple(f(tuple(a[i] for i in w))[-1] for w in p)
                        h=solve(t,lam)
                        why[name][1 if h else 2]+=1
                        if h is None:
                            from grow_model import rewrite,rules
                            counts=[sum(all(rewrite(x,len(a),r[1],v)==p[z[b]] for x,z in zip(p,t)) for v in rules(len(a),r[1])) for b in range(4)]
                            why[name][3]+=int(0 in counts)
            b=teach(software,seed)[0]["full"]
            for n in (3,4,5):
                k=seed+300+n
                pred=software(k,n)
                ref=_queue(k,n)
                rev=reverse_rotation(k,n)
                assert not _compare(ref,rev)["exact"]
                sim=deploy_from_arrays(**dict(table=ref["graph"],labels=ref["labels"]))
                r=Random(k+715617)
                for _ in range(100):
                    w=r.choices(range(4),k=80)
                    assert pred(w)==sim(w)
                    total+=1
                t,z,_=investigate(b,pred,k+900)
                e=export(b,z,t)
                replay=export(b,infer(b,t),t)
                assert replay==e
                v=_compare(ref,e)
                assert v["exact"]==row["rows"]["queue"+str(n)]["live_exact"]
                if not v["exact"]:
                    run=deploy_from_arrays(e["graph"],e["labels"])
                    w=v["witness"]
                    assert run(w)!=pred(w)
                    correct=sum(_compare(ref,export(b,([idx],None,z[2][l:l+1]),t))["exact"] for l,idx in enumerate(z[0]))
                    failures.append([row["i"],n,w,pred(w)[-1],run(w)[-1],len(z[0]),correct,len(b[0])])
                twin+=1
    return dict(why=why,checks=total,replayed=twin,failures=failures)

if __name__=="__main__":
    print(json.dumps(audit(),indent=1))
