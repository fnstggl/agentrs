"""Exposed first inverse experiment. From evidence run python -m rheology.study GROUP ..."""
import json
import resource
import sys
from random import Random
from time import process_time,monotonic
import numpy as np

from lab.graph import check
from lab.path_memory import compile_graph,design,STATIC
from lab.path_baseline import collect,fit
from lab.path_search import investigate,analytic,bind,data,project
from work.route import canonical,commit_once,digest
from .host import GROUPS,KINDS,anchors,menu,goals,reading,system
from .pilot import ARMS,BUYERS,TMP,deploy,reference
from .teach import load
from .challenge import child,archive
from . import inverse

TAPES=dict(zip(GROUPS,Random(2719283).sample(range(100000,200000),len(GROUPS))))
MODES=('live','flat','shuffle')
PREFIX=('zero','hundred','thousand')
ABLATE=(*PREFIX,'flat','shuffle','analytic','disabled','reverse_order','pooled','mass')
LATE=('replay','neutral','suppress','mutate')
POLICIES=('live',*BUYERS)


def models(h):
    return {**{name:load(h,name) for name in MODES},
            **{key:load(h,'live',n) for key,n in zip(PREFIX,(0,100,1000))}}


def get_rows(initial,offers,ask,policy,model):
    if policy=='live':
        rows,history=investigate(initial,offers,ask,model)
        return rows,history,None
    return collect(initial,offers,ask,policy)


def replay(rows,offers,h):
    it=iter(rows[2:])
    def check_paid(w):
        word,y=next(it)
        check(word==w)
        return y
    return investigate(rows[:2],offers,check_paid,load(h))


def alter(rows,key):
    if key=='replay':
        return rows[:16]*2
    if key=='neutral':
        return rows[:16]+rows[:2]*8
    if key=='suppress':
        return rows[:24]
    if key=='mutate':
        return rows[:24]+[[w,1000-y] for w,y in rows[24:]]
    if key=='reverse_order':
        return rows[:2]+rows[2:][::-1]
    return rows


def propose(rows,key,bundle,mode):
    t=process_time()
    subset=alter(rows,key)
    d=dict(input=digest(canonical(subset)))
    if key=='integer':
        spec,stats=inverse.fit(subset)
        d.update(stats)
        p=None
    else:
        x,y=data(subset)
        # Conservative allowance for dictionary, projection and selection.
        d['words']=x.size+2*128*569+6*52*(len(subset)+128)
        if key in ARMS:
            spec=fit(x,y,key,mode)
            p=None
        else:
            if key=='analytic':
                p=analytic(x,y)
            elif key=='disabled':
                p=np.r_[np.full(468,.5/468),np.full(100,.5/100),0.]
            else:
                p=bundle.get(key,bundle['live']).infer(x,y)
            d['posterior']=digest(p.tobytes())
            spec=project(x,y,p,key)
    d['cpu']=process_time()-t
    return spec,d,p


def score(graphs,rows,tests,law):
    cache,alias,run={},{},{}
    for name,raw in graphs.items():
        if raw in cache and name not in ('identity','restore'):
            alias[name]=cache[raw]
        else:
            cache.setdefault(raw,name)
            run[name]=raw
    before=child()
    res=deploy(run,rows,tests,law)
    res.update(aliases=alias,child=child()-before)
    for key,other in alias.items():
        for field in ('score','mae','outputs'):
            res[field][key]=res[field][other]
    for key,raw in graphs.items():
        check(res['outputs'][key][0]==digest(raw.encode()))
    return res


def dense(pred,paid,tests,gold):
    # Diagnostic continuous forecast, calibrated only by the two anchors.
    a=design(tests)
    start,end=paid[0][1],paid[1][1]
    out={}
    for key,p in pred.items():
        values=np.rint(start+(end-start)*(a@p)).astype(int)
        error=abs(values-gold)
        out[key]=[int((error<=20).sum()),float(error.mean()),digest(canonical(values.tolist()))]
    return out


def experiment(h,kind,policy):
    start,wall,c=process_time(),monotonic(),child()
    law=system(h,kind)
    offers=menu(TAPES[h])
    initial=[[w,reading(law,w)] for w in anchors()]
    main=policy=='live'
    bundle=models(h) if main else {'live':load(h)}
    boot=process_time()-start
    tick=process_time()
    paid,trace,mode=get_rows(initial,offers,lambda w:reading(law,w),policy,bundle['live'])
    acquire=process_time()-tick
    audit=None
    check(len(paid)==32 and len(trace)==30)
    if main:
        tick=process_time()
        again,log=replay(paid,offers,h)
        check(canonical([paid,trace])==canonical([again,log]))
        audit=dict(cpu=process_time()-tick,hash=digest(canonical([again,log])),words=log[-1]['cost'])
    specs,graphs,bill,posterior,caps={},{},{},{},{}
    target=None
    for n in (16,32):
        prefix=paid[:n]
        suffix='' if n==16 else '32'
        keys=(('live',*ARMS,'integer',*ABLATE) if main else
                 ('live','nnls','separate','integer','pooled','analytic'))
        if main and n==32:
            keys=(*keys,*LATE)
        for key in keys:
            tag=key+suffix
            spec,m,p=propose(prefix,key,bundle,mode)
            check(trace[n-3]['cost']+m['words']<=10000000)
            specs[tag],bill[tag]=spec,m
            if p is not None:
                posterior[tag]=p
            graphs[tag]=compile_graph(spec)
        if main and n==16:
            check(graphs['live']==compile_graph(trace[14]['candidate']))
            check(bill['live']['posterior']==trace[14]['posterior'])
            graphs['identity']=compile_graph(log[14]['candidate'])
            target=bind(specs['live'])
            for op in ('cut','sham'):
                graphs[op]=compile_graph(specs['live'],op,target)
            graphs['restore']=compile_graph(specs['live'])
        if n==16:
            specs['reference']=reference(law)
            graphs['reference']=compile_graph(specs['reference'])
        tests=goals(h)
        res=score(graphs,prefix,tests,law)
        check(res['score']['reference']==128)
        if main:
            for same in ('identity','restore'):
                check(res['outputs'][same]==res['outputs']['live'])
            check(res['outputs']['sham'][1:4]==res['outputs']['live'][1:4])
        res['dense']=dense(posterior,prefix,tests,res['gold'])
        caps[str(n)]=res
    check(all(r[0]==caps['32']['outputs'][key][0] for key,r in caps['16']['outputs'].items()))
    return dict(group=h,kind=kind,policy=policy,tape=TAPES[h],paid=paid,trace=trace,mode=mode,
         audit=audit,specs=specs,bill=bill,caps=caps,target=target,charge=len(paid)*14,
         cpu=process_time()-start,wall=monotonic()-wall,boot=boot,acquire=acquire,child=child()-c,
         peak=resource.getrusage(0).ru_maxrss)


def path(h,k,b):
    return TMP/f'study-{h}-{k}-{b}.json'


def run(groups,policies):
    for b in policies:
        for h in groups:
            check(h in GROUPS)
            for k in KINDS:
                f=path(h,k,b)
                if not f.exists():
                    commit_once(f,canonical(experiment(h,k,b)))
                r=json.loads(f.read_bytes())
                check((h,k,b)==(r['group'],r['kind'],r['policy']))
                print(h,k,b,[r['caps'][n]['score']['live'] for n in ('16','32')],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        for b in POLICIES:
            archive('study-'+b,[json.loads(path(h,k,b).read_bytes()) for h in GROUPS for k in KINDS])
    else:
        run(list(map(int,sys.argv[2:])),POLICIES if sys.argv[1]=='all' else (sys.argv[1],))
