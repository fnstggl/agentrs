"""Additional, post-hoc recipient test. Use PYTHONPATH=. from evidence/."""
from collections import Counter
from functools import reduce
from itertools import combinations
import operator

if __package__:
    from . import reuse_check as t
else:
    import reuse_check as t

import json


def alternative(fragment):
    if fragment is None:
        return None,"none"
    columns,use=fragment
    # A double edge swap exchanges two jobs' memberships in the chosen columns.
    for double in (True,False):
        for u,v in combinations(range(8),2):
            diff=columns[u]^columns[v]
            for i in range(5):
                if not (diff>>i&1):
                    continue
                for j in range(5 if double else 1):
                    if double and (not (diff>>j&1) or not ((columns[u]>>i^columns[u]>>j)&1)):
                        continue
                    m=1<<i
                    if double:
                        m|=1<<j
                    changed=columns.copy()
                    changed[u]^=m
                    changed[v]^=m
                    msk=[sum((c>>k&1)<<l for l,c in enumerate(changed)) for k in range(5)]
                    new=t.exported(msk+[use])
                    if new != fragment:
                        return new,"swap" if double else "reroute"
    raise ValueError("no move")


def check_safety(row,orig,other):
    h,k=row["group"],row["kind"]
    spec,flip=t.recipient(h,k,k in ("return","spend"))
    data=t.paid(spec,flip)
    jobs=t.tasks(h,True)
    t.CHECK(data==orig["data"]==other["data"] and row["tests"]==8,"same prefix")
    true=t.exported(spec)
    gold=t.predict(spec,jobs)^(t.ALL if flip else 0)
    trees={"privileged":t.binding(true,data)[0]}
    summary=Counter()
    for name,src in [("first",orig),("edited",other)]:
        actual=src["fragments"]["intact"]
        alt,method=alternative(actual)
        proposal,work,err=t.binding(alt,data)
        t.CHECK([alt,proposal,work]==row["alternatives"][name],"alternative donor")
        if actual is not None:
            t.CHECK(alt[1]==actual[1] and alt[0]!=actual[0] and
                    sum(map(int.bit_count,alt[0]))==sum(map(int.bit_count,actual[0])),"matching")
            summary[name+"_"+method]+=1
            summary[name+"_same_true"]+=int(alt==true)
            summary[name+"_impossible"]+=int(err>0 and not t.possible(alt,data))
            summary[name+"_no_sample_fit"]+=int(err>0)
            summary[name+"_no_shared"]+=int(not reduce(operator.and_,proposal[:5]))
            summary[name+"_intact_no_shared"]+=int(not reduce(operator.and_,src["trees"]["intact"][:5]))
        trees[name+"_topology"]=proposal
        trees.update({name+"_"+a:p for a,p in src["trees"].items()})
        t.CHECK(src["trees"]["intact"]==src["trees"]["restore"],"restoration")
    outputs={name:t.deliver(spec,data,jobs) for name,spec in trees.items()}
    scores={name:128-(v[2]^gold).bit_count() for name,v in outputs.items()}
    t.CHECK(row["gold"]==gold and row["outputs"]==outputs and row["score"]==scores,"deployment")
    summary.update(scores)
    return summary


def main():
    reuse,_=t.records("reuse")
    extended,_=t.records("extended")
    rows,h=t.records("safety")
    groups={k:Counter() for k in t.r.KINDS}
    for key,row in rows.items():
        data=reuse[key]
        groups[key[1]].update(check_safety(row,data.get("related",data["independent"]),extended[key]["reuse"]))
    print(json.dumps(dict(sha256=h,groups=groups),sort_keys=True))


if __name__=="__main__":
    main()
