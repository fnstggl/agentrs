"""Practice to deployment. Judge functions are used only to score frozen predictions."""
import sys,json,time
from random import Random
import numpy as np
from grow_agent import generate,draw,infer,export,predictor
from grow_panel import relabel
from lift_model import practice,mix,compile_list
from word_agent import deploy_from_arrays
from word_eval import suite,grade
from word_exact import _compare


def resolved(bank,z):
    # Certify agreement relative to current hypotheses, never the true machine.
    if z is None or len(z[0])>32:return False
    ids,lamp,p=z
    if (lamp==-1).sum(1).max()>1:return False
    models=[export(bank,([i],None,np.ones(1)),[]) for i in ids]
    from grow_agent import complete
    for i,model in enumerate(models):
        model["labels"]=np.asarray(complete(lamp[i]))[bank[1][ids[i],:bank[2][ids[i]]]].tolist()
    return all(_compare(models[0],m)["exact"] for m in models[1:])


def fit_script(bank,z,seed):
    # Empirical risk training on imaginary students. For equal-weight draws,
    # best possible classification accuracy equals occupied cells / draws
    # when classifying the sampled student index from its answer vector.
    from grow_agent import draw,pathcodes,distinguish
    if z is None:return None
    rng=np.random.default_rng(seed)
    g,y=draw(bank,z,rng,96)
    proposals=rng.integers(4,size=(144,8))
    for j in range(72):
        p=distinguish(g[j],g[(j+23)%96],y[j],y[(j+23)%96])
        proposals[j,:len(p)]=p
    transcript=pathcodes(g,y,proposals)
    used=np.zeros((len(g),1),np.uint64)
    out=[]
    for j in range(3):
        trial=65536*used+transcript
        sorted_trial=np.sort(trial,axis=0)
        score=(sorted_trial[1:]!=sorted_trial[:-1]).sum(0)
        k=int(score.argmax())
        out.append(tuple(proposals[k].tolist()))
        used=trial[:,k:k+1]
    return out


def investigate(bank,run,seed,mode="live",allow_stop=False):
    start=tuple(np.random.default_rng(seed).integers(4,size=8).tolist())
    t=[(start,run(start))]
    z=first=choose=infer(bank,t)
    counter=None
    if mode=="swap" and z:
        a,y=draw(bank,z,np.random.default_rng(seed+5111),1)
        counter=deploy_from_arrays(a[0],y[0])
        assert counter(start)==t[0][1]
    script=fit_script(bank,z,seed+392) if mode=='trained' else None
    log=[]
    for j in range(4):
        settled=resolved(bank,z)
        log.append([len(z[0]) if z else 0,settled,None])
        if j==3 or (allow_stop and settled):break
        if script:w,pred=script[j],None
        else:
            w,pred=generate(bank,choose,np.random.default_rng(seed*100+j),mode,
                            [v for v,_ in t[1:]] if mode=="blind" else [])
        log[-1][-1]=pred
        t.append((w,run(w)))
        if z:z=infer(bank,t[-1:],z)
        if counter:choose=infer(bank,[(w,counter(w))],choose)
        elif mode not in ("blind","trained"):choose=z
    return t,z,log


def exam(banks,kind,seed,n,keep):
    from lift_eval import task
    run,truth=task(kind,n,seed)
    s=suite(run,seed+1700)
    for w,y in s[-1]:
        assert deploy_from_arrays(truth["graph"],truth["labels"])(w)==y
    labels=np.array(Random(seed+1201).sample(range(4),4))
    def score(b,t,z):
        e=export(b,z,t)
        hit,goal=grade(predictor(e,t),s)
        eq=e is not None and _compare(truth,e)["exact"]
        return [int(eq),hit,goal,relabel(e,s,labels) if e else 0.,int(e is None)]
    out={}
    for key in ("live","blind","trained","swap","entropy","random","linked","restricted","informed"):
        b=banks.get(key,banks["live"])
        mode=key if key in ("blind","trained","swap","random","entropy") else "live"
        start=time.process_time()
        t,z,log=investigate(b,run,seed+90,mode)
        stop=next((j+1 for j,r in enumerate(log) if r[1]),4)
        e=export(b,z,t)
        elapsed=time.process_time()-start
        out[key]=score(b,t,z)+[stop*8,int(log[stop-1][1]),elapsed]
        if key in ("live","blind"):
            cut,cz,_=investigate(b,run,seed+90,mode,True)
            assert cut==t[:stop]
            out[key+"_stop"]=score(b,cut,cz)
        if key=="live":
            reference=t
            for j in range(1,4):
                out[str(8*j)]=score(b,t[:j],infer(b,t[:j]))


            assert export(b,infer(b,t),t)==e
            if keep:out["example"]=[t,log,e]
        if key in ("swap","blind"):
            assert t[:2]==reference[:2]
            out[key+"_moved"]=int(t[2:]!=reference[2:])
            if key=="swap":assert investigate(b,run,seed+90)[0]==reference
        if key in ("linked","restricted","informed"):
            out[key+"_same"]=score(b,reference,infer(b,reference))
    return out


def panel(i,oracle,pilot=False):
    from word_software import software
    from grow_other import other
    base=(47000000 if pilot else 51000000)+i*10000
    prior=[(software if j<4 else other)(base+j,2) for j in range(8)]
    Random(base+11).shuffle(prior)
    now=time.process_time()
    h,c=practice(prior,base+111)
    bs=dict(live=compile_list(mix(h)),linked=compile_list(mix(h,False)),
            restricted=compile_list(mix(h,True,False)),informed=oracle)
    log=dict(i=i,acquisition=c,history=len(h),forms=len(mix(h)),
             graphs=[len(b[0]) if b else 0 for b in bs.values()],practice_cpu=time.process_time()-now)
    out={}
    for j,kind in enumerate(("queue","editor","mixed","novel")):
        out[kind]=[exam(bs,kind,base+1000+100*j+n,n,i==0 and n==4) for n in (3,4,5)]
    log["scores"]=out
    return log


if __name__=="__main__":
    from lift_eval import informed
    full=informed()
    for i in range(int(sys.argv[1]),int(sys.argv[2])):
        print(json.dumps(panel(i,full,"pilot" in sys.argv),separators=(",",":")),flush=True)
