"""Acquisition before grading. The learner is given queries and the calibrated source only."""
from hashlib import sha256
import json,sys,resource,time
import numpy as np
from .rack_edit import Search,practice,acquire,offers,fit,compile_edit
from .predictive import infer
from .worlds.rack import read,device
from .graph import check

KINDS=('keep','relabel','sensor','wire','interaction','double')


def stream(h,j,t):
    return np.random.default_rng([h,j,t,184])


def source(h):
    d=device(h,0,'keep')
    seen=[]
    def ask(w):
        y=read(d,w)
        seen.append((w,y))
        return y
    g,c=infer([()]+offers(stream(h,0,1),[],96),ask)
    check(g is not None)
    c['hash']=sha256(json.dumps(seen).encode()).hexdigest()
    return g,c


def digest(g):
    return sha256(g.encode()).hexdigest()


def one(h,j,kind,raw,model,blind,live,opening_plan=None,engine=Search):
    target=device(h,j,kind)
    rng=stream(h,j,2)
    audit=[]
    def ask(w):
        bit=read(target,w)
        audit.append((w,bit))
        return bit
    search=engine(raw)
    probes=opening_plan if opening_plan is not None else [w for side in (0,1) for w in offers(rng,search.keys,4,side)]
    opening=[(w,ask(w)) for w in probes]
    log=[]
    def before(event):
        check(len(audit)==8+len(log))
        log.append(event)
    clock=time.process_time()
    rows,H=acquire(search,model,opening,ask,stream(h,j,3),before,blind=None if live else blind)
    chosen=search.pick(H)
    secs=time.process_time()-clock
    work=search.work
    moves=offers(stream(h,j,4),[],16)
    check(rows==audit)
    # No recipient response beyond the cut may enter this object.
    structure=search.edits(chosen)
    fingerprint=digest(compile_edit(raw,structure).dump())
    rows=rows+[(w,ask(w)) for w in moves]
    check(rows==audit)
    fixed=search.lib[search.lib[:,2]==0]
    ans=dict(kind=kind,j=j,h=h,live=live,words=rows,trace=log,choice=chosen.tolist(),
             graph=fingerprint,structure=structure,acquisition_s=secs,acquisition_steps=work,
             words_steps=sum(len(w) for w,y in rows),read={})
    for k in (16,32):
        prefix=rows[:k]
        t=time.process_time()
        cold=engine(raw)
        C=cold.start(prefix)
        picked=cold.pick(C)
        seconds=time.process_time()-t
        if k==16:
            check(np.array_equal(H,C))
        F=search.preds(fixed,[w for w,y in prefix])
        error=(F!=np.array([y for w,y in prefix])[:,None]).sum(0)
        a=np.minimum(error,k-error)
        # Library uses no joint edits. Prefer the shortest literal on ties.
        best=fixed[np.lexsort((search.depth(fixed),a))[0]]
        random=H[stream(h,j,6).integers(len(H))]
        replay=search.pick(search.start(opening+opening))
        arms=dict(online=structure,restore=structure,cut=structure[1:],frozen=[],
                  library=search.edits(best),restart=search.edits(picked),
                  replay8=search.edits(replay),random=search.edits(random))
        report={}
        for key,ed in arms.items():
            t=time.process_time()
            head=fit(raw,ed,prefix)
            p=compile_edit(raw,ed,head).dump()
            report[key]=dict(edit=ed,head=head,artifact=digest(p),bytes=len(p),
                             fit_s=time.process_time()-t)
        check(digest(compile_edit(raw,structure).dump())==fingerprint)
        check(report['restore']['artifact']==report['online']['artifact'])
        ans['read'][str(k)]=dict(arms=report,consistent=len(C),restart_steps=cold.work,
                                  restart_s=seconds,library_min=int(a.min()))
    ans['aux_steps']=search.work-work
    return ans


def history(h,f):
    t=time.process_time()
    raw,cal=source(h)
    s=Search(raw)
    model,blind=practice(s,stream(h,0,5))
    def write(row):
        print(json.dumps(row,separators=(',',':')),file=f,flush=True)
    write(dict(h=h,raw=raw,source=cal,blind=blind,train=list(model.w.items()),
               simulations=s.work,practice_s=time.process_time()-t))
    for j in range(3):
        for kind in KINDS:
            for live in (True,False):
                write(one(h,j,kind,raw,model,blind,live))
    write(dict(cpu_s=time.process_time()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=='__main__':
    with open(sys.argv[2],'x') as f:
        history(int(sys.argv[1]),f)
