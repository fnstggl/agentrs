"""Locked panel for learning hidden dynamics from active command sequences."""
import json,sys,time
import numpy as np
from word_eval import suite,grade,history
from word_world import make,rail,software
from word_mine import memory,library
from word_agent import interact,deploy,posterior,select,deploy_from_arrays

schedule=json.load(open("word_schedules.json"))


def mixture(lib,traces):
    post=posterior(lib,traces)
    if post is None:return deploy(lib,-1,traces)
    ids,p,lab=post
    pick=np.argsort(-p,kind="stable")[:128]
    learners=[(p[i],deploy(lib,ids[i],traces)) for i in pick]
    def predict(words):
        votes=np.zeros((len(words),4))
        for mass,predict_one in learners:
            votes[np.arange(len(words)),predict_one(words)]+=mass
        return votes.argmax(1)
    return predict


def evaluate(libs,kind,wseed,seed,trace=False):
    run=make(kind,wseed) if not kind.startswith("queue") else software(wseed,int(kind[-1]))
    s=suite(run,seed+3000000)
    q,y,target,fresh=s
    lampless=None
    if kind in ("pair","coupled"):
        other=rail(wseed,kind,wseed+6000000)
        lampless=suite(other,seed+3000000)
    lib=libs["full"]
    out={}
    def record(key,p,s=s):
        a,h=grade(p,s)
        out[key]=a
        out[key+"_goal"]=h
    def score(key,bank,j,t):
        p=deploy(bank,j,t)
        record(key,p)
        return p
    live=schedule["live"]
    t,r=interact(lib,run,seed,"live",live)
    final=r[-1]["idx"]
    first=r[0]["idx"]
    out.update(start=r[0]["alive"],remaining=r[-1]["alive"],
               changed=int(first!=final),op=int(lib[2][final]) if final>=0 else 0,
               chance=float((y[96:].reshape(-1,6)[:,0]==target).mean()),
               attainable=float((y[96:].reshape(-1,6)==target[:,None]).any(1).mean()))
    for i,row in enumerate(r):
        p=score(["eight","sixteen","twentyfour","live"][i],lib,row["idx"],t[:i+1])
    if final>=0:
        reload=deploy_from_arrays(**json.loads(json.dumps(dict(table=p.graph,labels=p.labels))))
        assert np.array_equal(p(q),[reload(w)[-1] for w in q])
        out["export"]=dict(graph=p.graph,labels=p.labels)
    if trace:out["audit"]=dict(actions=t,revisions=r)
    # Same evidence, same graph family, all calculations redone.
    refit=select(posterior(lib,t))
    assert refit==final
    score("restart",lib,refit,t)
    assert out["restart"]==out["live"]
    replay=t[:1]*4
    assert select(posterior(lib,replay))==first
    score("replay",lib,first,replay)
    score("fixed8",lib,first,t)
    score("merge",lib,-1,t)
    record("mixture",mixture(lib,t))
    score("fresh",lib,final,fresh)
    score("fresh8",lib,first,fresh)
    out["retained"]=(out["fresh"]-out["fresh8"]) if final>=0 else 0.
    if lampless:
        record("recolor",deploy(lib,final,lampless[3]),lampless)
        record("recolor8",deploy(lib,first,lampless[3]),lampless)
        out["new_lamps"]=(out["recolor"]-out["recolor8"]) if final>=0 else 0.
    for k in ("single","pair","small","mixed"):
        # Hold every real observation fixed when changing the structural prior.
        b=libs[k]
        j=select(posterior(b,t))
        score(k+"_read",b,j,t)
    for name,k,mode,weights in [
            ("blind","full","blind",schedule["blind"]),
            ("matched_blind","full","blind",live),
            ("sever","full","imagine",live),
            ("passive","full","random",live),
            ("coverage","full","live",0.),
            ("paired","pair","live",live),
            ("few","small","live",live),
            ("mixed","mixed","live",live)]:
        b=libs[k]
        seq,rec=interact(b,run,seed,mode,weights)
        assert seq[0]==t[0]
        exported=score(name,b,rec[-1]["idx"],seq)
        if name=="mixed" and rec[-1]["idx"]>=0 and kind.startswith("queue"):
            out["mixed_export"]=dict(graph=exported.graph,labels=exported.labels)
        if name=="sever":
            assert t[1]==seq[1]
            out["sever_word"]=int(seq[2:]!=t[2:])
            out["sever_graph"]=int(rec[-1]["idx"]!=final)
            if trace:out["alternative"]=seq
            assert interact(lib,run,seed,"live",live)==(t,r)
        if name in ("blind","sever"):
            score(name+"_fresh",b,rec[-1]["idx"],fresh)
        if name=="passive":
            score("passive_merge",b,-1,seq)
            random=np.random.default_rng(seed+7800000)
            for j in range(12):
                w=tuple(random.integers(4,size=8).tolist())
                seq.append((w,run(w)))
                if j in (3,11):
                    size=str(len(seq)*8)
                    score("passive"+size,b,select(posterior(b,seq)),seq)
                    score("merge"+size,b,-1,seq)
    return out


def panel(i,pilot=False):
    base=(22000000 if pilot else 30000000)+i*10000
    start=time.perf_counter()
    bank,log=history(base,32)
    small,_=history(base,2)
    prior,more=memory([software(base+100+j,2) for j in range(4)],base+500)
    libs={"small":library(small,"gate"),"single":library(bank,"single"),
          "pair":library(bank),"full":library(bank,"gate"),
          "mixed":library(bank,"gate",prior)}
    build=time.perf_counter()-start
    rows={}
    for j,kind in enumerate(("pair","coupled","queue2","queue3")):
        rows[kind]=[evaluate(libs,kind,base+1000+10*j+k,base+2000+10*j+k,
                             trace=(i==0 and k==0)) for k in range(3)]
    return dict(i=i,build=build,seconds=time.perf_counter()-start,
                graphs={k:len(v[0]) for k,v in libs.items()},
                practice=sum(r["actions"] for r in log),
                rejected=sum(not r["accepted"] for r in log),
                early=sum(r["actions"] for r in log[:2]),
                software=sum(r["actions"] for r in more),
                old=len(bank),new=len(prior),rows=rows)


if __name__=="__main__":
    for i in range(int(sys.argv[1]),int(sys.argv[2])):
        print(json.dumps(panel(i,"pilot" in sys.argv),separators=(",",":")),flush=True)
