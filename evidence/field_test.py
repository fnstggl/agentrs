"""Freeze graphs before evaluation. Only this module joins human grades."""
import numpy as np
import json,time,sys,csv,hashlib
from pathlib import Path
from field_train import prefix
from field_belief import refit, choices, features, compile_graph, append, kg

FILES={"train_data":"4914e7cb971cef4fe32aa27096201114239f6d81",
       "test_data":"b9402c3915d36cd3996c4943dbb7f6b637217009",
       "timeline_structure":"eb2cb211364903aa561497c7bd177a2ae372f664"}


def readcsv(folder,name):
    file=Path(folder)/(name+".csv")
    b=file.read_bytes()
    assert hashlib.sha1(b"blob %d\0"%len(b)+b).hexdigest()==FILES[name]
    with file.open(newline="") as f:
        yield from csv.DictReader(f)


def people(folder):
    timeline={}
    for row in readcsv(folder,"timeline_structure"):
        key=tuple(int(row[k]) for k in ("participant_id","block","game","trial_num_block"))
        assert key not in timeline
        timeline[key]=row
    data={}
    for name in ("train_data","test_data"):
        for r in readcsv(folder,name):
            key=tuple(int(r[k]) for k in ("participant_id","block","game","trial"))
            assert key not in data
            data[key]=r
    assert set(data)==set(timeline)
    nbad=0
    schedules=set()
    for person in sorted(set(k[0] for k in data)):
        pay=np.zeros((320,10,2))
        act=np.zeros((320,4),int)
        mean=np.zeros((320,2))
        life=np.zeros(320,int)
        human=np.zeros((320,6),int)
        actual=np.zeros_like(human)
        for key in sorted(k for k in data if k[0]==person):
            r,q=data[key],timeline[key]
            _,b,g,t=key
            i=g-1
            val=float(r["reward"])
            j={"H":0,"I":1}[r["choice"]]
            assert int(r["gameLength"])==int(q["gameLength"])==4+int(r["horizon"])
            assert int(q["horizon"])==int(r["horizon"])
            mu=[int(r["m1"]),int(r["m2"])]
            assert mu==[float(q["reward_mean_H"]),float(q["reward_mean_I"])]
            if t>1:
                assert list(mean[i])==mu and life[i]==int(r["horizon"])
            life[i]=int(r["horizon"])
            mean[i]=mu
            assert r["type"]==q["type"]==("forced" if t<=4 else "free")
            pay[i,t-1]=[float(q["reward_H"]),float(q["reward_I"])]
            if t<=4:
                assert r["choice"]==q["choice"] and val==float(q["reward"])==pay[i,t-1,j]
                act[i,t-1]=j
            else:
                human[i,t-5]=j
                actual[i,t-5]=val
                nbad+=int(val!=pay[i,t-1,j])
        assert len(life[life==1])==len(life[life==6])==160
        assert np.all((act.sum(1)>0)&(act.sum(1)<4))
        schedules.add(pay.tobytes())
        yield pay,act,life,(mean,human,actual)
    print("distinct schedules",len(schedules),"mismatched observed free outcomes",nbad,file=sys.stderr)


def oracle():
    # Privileged, knows the experimenter's exact paired mean distribution.
    for a in (40,60):
        for gap in (4,8,12,20,30):
            for b in (a+gap,a-gap):
                # This diagnostic uses an exact, separate support.
                yield (a,b)
                yield (b,a)


def privileged(s,left):
    x,y=np.array(list(oracle())).T.astype(float)
    a,b,_,d,e,_=s.T
    ll=-.5*(a[:,None]*(x-b[:,None]/a[:,None])**2+d[:,None]*(y-e[:,None]/d[:,None])**2)/64
    p=np.exp(ll-ll.max(1,keepdims=True))
    p/=p.sum(1,keepdims=True)
    from scipy.special import ndtr
    z=[]
    for r in (x,y):
        pm=np.diff(ndtr((np.arange(.5,100,1.)-r[:,None])/8),axis=1,prepend=0.,append=1.)
        z.append(p@r+left*np.maximum(0,(p*(x-y))@pm).sum(1))
    return np.stack(z,axis=1)


def rollout(initial,model,life,choose,ties,observe,broken=None):
    """Policies receive only current states. Exchange is confined to the chooser."""
    s=initial.copy()
    out=np.zeros((len(s),6),int)
    for t in range(6):
        idx=np.flatnonzero(life>t)
        if not len(idx):break
        left=life[idx]-1-t
        x=choose(s[idx],initial[idx],model,left)
        a=choices(x,ties[idx,t])
        out[idx,t]=a
        y=observe(idx,t,a)
        if broken is not None:
            y=broken(idx,t,a)
        s[idx]=append(s[idx],a,y)
    return out


def rule(name,graphs):
    def choose(s,initial,model,left):
        if name=="sample":
            return s[:,[1,4]]/s[:,[0,3]]
        if name=="ucb":
            return s[:,[1,4]]/s[:,[0,3]]+model[1]*(left[:,None]>0)/np.sqrt(s[:,[0,3]])
        if name=="oracle":
            return privileged(s,left)
        if name.startswith("kg"):
            return kg(s,model,left,True)
        if name=="greedy":
            return features(s,model,left)[:,0]
        if name=="blind":
            s=initial
        if name=="no_time":
            left=left*0
        feat=features(s,model,left)
        return graphs[name if name in graphs else "live"](feat)
    return choose


def run(pay,act,life,truth,seed):
    base=prefix(pay,act)
    idx=np.arange(len(act))
    ties=np.random.default_rng(seed).integers(2,size=(len(idx),6))
    all_out={}
    models=[]
    # Only past forced environmental readings enter cross-game memory.
    cuts=[0,16,32,64,96,128,160,192,224,256,288,320]
    for lo,hi in zip(cuts,cuts[1:]):
        m={k:refit(base[:lo],k) for k in ("joint","independent","flat")}
        models.append((lo,hi,m))
    def play(name,graphs,variant=None):
        out=[]
        for lo,hi,m in models:
            prior=m["independent" if name=="kg_ind" else "flat" if name in ("kg_flat","cold") else "joint"]
            def own(i,t,a):return pay[i+lo,t+4,a]
            def cross(i,t,a):
                # Reassign unseen outcomes from another long game in this batch.
                return own(np.roll(i,1),t,a)
            b=rollout(base[lo:hi],prior,life[lo:hi],rule(name,graphs),ties[lo:hi],
                      own,cross if variant=="cross" else None)
            out.append(b)
        return np.concatenate(out)
    for name in ["sample","ucb","kg","kg_flat","kg_ind","greedy"]+(["oracle"] if truth else []):
        all_out[name]=play(name,{})[None,...]
    for j in range(5111,5116):
        f=json.loads(Path(f"field_{j}.json").read_text())
        graphs={name:compile_graph(f[name]["graph"]) for name in ("live","blind","short")}
        for name in ("live","blind","short","cross","cold","no_time"):
            outcome=play(name,graphs,name)
            all_out.setdefault(name,[]).append(outcome)
            if name=="live" and j==5111:
                assert np.array_equal(play(name,graphs),outcome)
        assert np.array_equal(all_out["cross"][-1][:,0],all_out["live"][-1][:,0])
    info={}
    if truth:
        mu,human,actual=truth
        all_out["human"]=human[None,...]
        valid=np.arange(6)[None,:]<life[:,None]
        mm=(actual!=pay[idx[:,None],np.arange(4,10),human])&valid
        info["different"]=int(mm.sum())
    long=life==6
    for name,b in all_out.items():
        b=np.asarray(b)
        assert b.ndim==3
        observed=pay[idx[:,None],np.arange(4,10),b]
        z={"long":observed[:,long,:].mean((1,2)).tolist(),
           "first_long":observed[:,long,0].mean(1).tolist(),
           "last_long":observed[:,long,-1].mean(1).tolist(),
           "switch":(b[:,long,1:]!=b[:,long,:-1]).mean((1,2)).tolist()}
        if truth:
            quality=mu[idx[:,None],b]
            ok=quality==mu.max(1)[None,:,None]
            regret=mu.max(1)[None,:,None]-quality
            z.update(short=ok[:,~long,0].mean(1).tolist(),
                     regret=regret[:,~long,0].mean(1).tolist(),
                     long_regret=regret[:,long,:].mean((1,2)).tolist(),
                     first=ok[:,long,0].mean(1).tolist(),
                     last=ok[:,long,-1].mean(1).tolist())
            for step in (0,1,2,3):
                g=(~long)&(idx//80==step)
                z[f"q{step}"]=ok[:,g,0].mean(1).tolist() if g.any() else []
        info[name]=z
    info["edges"]=[int((m["joint"][0]>.02/441+1e-10).sum()) for l,h,m in models]
    return info


def simulation(src,n):
    from field_world import compression,caches,make
    for i in range(n):
        pay,a=make(compression if src=="compress" else caches,320,79522+i)
        yield pay,a,np.full(320,6),None


if __name__=="__main__":
    src=sys.argv[1]
    stream=people(sys.argv[2]) if src=="human" else simulation(src,int(sys.argv[2]))
    start=time.perf_counter()
    for index,row in enumerate(stream):
        print(json.dumps(run(*row,seed=92001+index),separators=(',',':')),flush=True)
    print("seconds",time.perf_counter()-start,file=sys.stderr)
