"""Recover matched prefixes. No simulation schedule from the release is used to score."""
import csv, json, sys, time
from pathlib import Path
import numpy as np
from collections import defaultdict, Counter
from field_test import readcsv, run

def load(folder):
    # Local audit.csv contains only the columns below, extracted from the pinned original.
    original=Path(folder)/"allHorizonData_cut.csv"
    if not original.exists():
        original=Path(folder)/"audit.csv"
    with original.open() as stream:
        src={(int(r["subjectNumber"]),int(r["block"]),int(r["game"])):r
             for r in csv.DictReader(stream) if int(r["subjectNumber"])<=31}
    assert len(src)==31*320
    data={}
    for fn in ("train_data","test_data"):
        for r in readcsv(folder,fn):
            k=tuple(int(r[v]) for v in ("participant_id","block","game","trial"))
            assert k not in data
            data[k]=r
    timeline={}
    for r in readcsv(folder,"timeline_structure"):
        k=tuple(int(r[v]) for v in ("participant_id","block","game","trial_num_block"))
        assert k not in timeline
        timeline[k]=r
    assert len(timeline)==len(data)==74400
    def signature(records):
        rows=defaultdict(list)
        for (person,b,g,t),r in sorted(records.items()):
            if t<=4:
                rows[person].append((b,g,t,int(r["gameLength"]),float(r.get("m1",r.get("reward_mean_H"))),
                                     float(r.get("m2",r.get("reward_mean_I"))),r["choice"],float(r["reward"])))
        return [tuple(row) for row in rows.values()]
    keys=signature(data)
    groups=[keys.index(k) for k in keys]
    assert len(set(signature(timeline)))==1
    print("unmatched keys per side",len(data.keys()-timeline.keys()),
          "forced schedule multiplicities",dict(Counter(Counter(groups).values())),file=sys.stderr)
    saved=[]
    for sub in range(1,32):
        forced=np.zeros((320,4))
        act=np.zeros((320,4),int)
        mu=np.zeros((320,2))
        life=np.zeros(320,int)
        human=np.zeros((320,6),int)
        actual=np.zeros_like(human)
        for i in range(320):
            key=sub,1+i//80,i+1
            ref=src[key]
            life[i]=int(ref["gameLength"])-4
            mu[i]=int(ref["m1"]),int(ref["m2"])
            for t in range(1,5+life[i]):
                r=data[(*key,t)]
                j={"H":0,"I":1}[r["choice"]]
                val=int(r["reward"])
                assert int(r["gameLength"])==4+int(r["horizon"])==4+life[i]
                assert int(ref[f"c{t}"])==j+1 and int(ref[f"r{t}"])==val
                assert list(mu[i])==[int(r["m1"]),int(r["m2"])]
                assert r["type"]==("forced" if t<=4 else "free")
                if t<=4:
                    forced[i,t-1]=val
                    act[i,t-1]=j
                else:
                    human[i,t-5]=j
                    actual[i,t-5]=val
        assert (life==1).sum()==(life==6).sum()==160
        assert np.all((act.sum(1)>0)&(act.sum(1)<4))
        saved.append((forced,act,life,mu,human,actual))
    return groups,saved


def inputs(forced,act,mu,seed):
    # Beyond the first decision we have no counterfactual reward from
    # the actual study. Simulate fresh feedback for BOTH options.
    pay=np.zeros((len(mu),10,2))
    pay[np.arange(len(mu))[:,None],np.arange(4),act]=forced
    rng=np.random.default_rng(seed)
    pay[:,4:]=np.clip(np.rint(mu[:,None,:]+8*rng.normal(size=(len(mu),6,2))),1,100)
    return pay


if __name__=="__main__":
    start=time.perf_counter()
    groups,data=load(sys.argv[1])
    for index,(forced,act,life,mu,human,actual) in enumerate(data):
        pay=inputs(forced,act,mu,10500+index)
        record=run(pay,act,life,(mu,human,actual),92001+index)
        # Exclude all later human choices and realized outcomes from comparison.
        # Keep mean first-choice metrics only, calculated with latent means.
        for key in list(record["human"]):
            if key not in ("short","regret","first","q0","q1","q2","q3"):
                del record["human"][key]
        del record["different"]
        record["cluster"]=groups[index]
        print(json.dumps(record,separators=(',',':')),flush=True)
    print("seconds",time.perf_counter()-start,file=sys.stderr)
