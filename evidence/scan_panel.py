"""Shared prior, intervention and refit panel."""
import sys,json,time
from random import Random
import numpy as np
from lift_model import mix,practice,compile_list
from word_software import software
from grow_other import other
from scan import make,merge,bind,lessons,initial
from grow_agent import infer,export,predictor
from lift import investigate
from grow_panel import relabel
from word_eval import grade,suite
from word_exact import _compare


def exam(arms,device,seed,show):
    run,truth=device
    s=suite(run,seed+77)
    perm=np.array(Random(seed+810).sample(range(4),4))
    def read(b,t,z):
        e=export(b,z,t)
        return [int(bool(e) and _compare(truth,e)["exact"]),
                *grade(predictor(e,t),s),relabel(e,s,perm) if e else 0.,int(e is None)]
    out={}
    for key,b in arms.items():
        mode=key if key in ("trained","swap","blind") else "live"
        start=time.process_time()
        t,z,log=investigate(b,run,seed,mode)
        cpu=time.process_time()-start
        out[key]=[read(b,t[:j],infer(b,t[:j])) for j in (1,2,3)]+[read(b,t,z)]
        out[key+"_cpu"]=cpu
        if key=="later":
            ref=t
            assert export(b,infer(b,t),t)==export(b,z,t)
            if show:out["example"]=[t,log,export(b,z,t)]
        else:
            assert t[0]==ref[0]
        if key=="swap":
            assert t[1]==ref[1]
            assert investigate(b,run,seed)[0]==ref
        if key=="plain":
            live=arms["later"]
            out["chooser"]=[read(b,ref[:j],infer(b,ref[:j])) for j in (1,2,3,4)]
            out["reader"]=[read(live,t[:j],infer(live,t[:j])) for j in (1,2,3,4)]
    return out


def panel(i,pilot=False):
    from scan_world import build,flip_head,random_rule
    from lift_eval import task
    start=time.process_time()
    seed=(55500000 if pilot else 57000000)+i*10000
    prior=[(software if j<4 else other)(seed+j,2) for j in range(8)]
    Random(seed+13).shuffle(prior)
    h,c=practice(prior,seed+511)
    f=mix(h)
    old=compile_list(f)
    lib=merge(make(f),old)
    rule,alternate=random_rule(seed+200),random_rule(seed+300)
    pool=[build(rule,seed+1000+j,3)[0] for j in range(4)]
    m,trace=lessons(lib,pool,seed+1200)
    # Same number and form of practice episodes with unrelated command laws.
    alt=[build(random_rule(seed+2000+j),seed+1000+j,3)[0] for j in range(4)]
    wrong,_=lessons(lib,alt,seed+1200)
    # Four fresh equivalent fits. Independently acquired with frozen acquisition
    # policy and the same posterior update, rule slots and target investigator.
    static=initial()
    from scan import update
    ordinary=bind(lib,initial())
    for j,run in enumerate(pool):
        _,post,_=investigate(ordinary,run,seed+1200+j)
        static=update(lib,static,post)
    top=np.zeros_like(m[1])
    top[m[1].argmax()]=1
    later=bind(lib,m[-1])
    arms=dict(later=later,plain=bind(lib,initial()),first=bind(lib,m[1]),
              fixed=bind(lib,top),static=bind(lib,static),foreign=bind(lib,wrong[-1]),blind=later,trained=later,swap=later,old=old)
    obj=dict(i=i,bank=len(later[0]),practice=c,learn=[v.tolist() for v in m],
             seconds=time.process_time()-start,arms={})
    if i==0:obj["lessons"]=trace
    for j,(group,p) in enumerate((("related",rule),("unrelated",alternate))):
        obj["arms"][group]=[exam(arms,build(p,seed+3010+10*j+n,n),seed+4010+10*j+n,i==0 and n==4) for n in (3,4,5)]
    # Do not tell the researcher where the previous unsolved local action occurs.
    # No targeted practice for that device. Monitor forgetting on original tasks.
    obj["arms"]["head"]=[exam(arms,build(flip_head(),seed+5001,3+i%3),seed+6001,i==0)]
    obj["arms"]["original"]=[exam(arms,task("queue" if i%2 else "editor",3+i%3,seed+5002),seed+6002,False)]
    return obj


if __name__=="__main__":
    for i in range(int(sys.argv[1]),int(sys.argv[2])):
        print(json.dumps(panel(i,"pilot" in sys.argv),separators=(",",":")),flush=True)
