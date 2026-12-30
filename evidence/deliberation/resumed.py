import json,time,sys,resource
import numpy as np
from collections import Counter
from memory import Evidence,apply,execute,Program
from prepare import load
from train2 import load2
from panel import digest,grade
from service import service,graph,refit,transplant,pooled
from quotient import Space
from oracle import query

def test(key,trees,programs,rows,read):
    # One clean VM subprocess per recipient. Deduplicate only byte-identical
    # artifacts and score every named arm.
    unique=list(dict.fromkeys(programs.values()))
    outputs=grade(rows,unique)
    actual=read(rows)
    scores={}
    for k,v in programs.items():
        right=outputs[unique.index(v)]==actual
        scores[k]=[int(right.sum()),int(right.all(1).sum())]
    key.update(trees=trees,digests={k:digest(v) for k,v in programs.items()},
          deployments=len(unique),scores=scores,tests=digest(rows),truth=digest(actual.tolist()))

def case(seed,system,kind,editor,heads):
    rng=np.random.default_rng(seed)
    cols=rng.choice(10,5,replace=False)
    def read(w):
        return query(system,kind,cols,w)
    prefix=[[int(i)]*8 for i in rng.choice(1024,8,replace=False)]
    start=list(zip(prefix,read(prefix).tolist()))
    common=[[0]+w for w in rng.integers(1024,size=(24,7)).tolist()]
    rows=rng.integers(1024,size=(96,12)).tolist()
    rec=dict(seed=seed,system=system,kind=kind,cols=cols.tolist(),prefix=start)
    logs,perf,trees,arts,work={},{},{},{},{}
    for mode in ['live','blind','sever','vote','cover','passive','force']:
        s=time.process_time()
        o,t,a,j=service(start,common,read,seed+500,editor,heads,mode)
        perf[mode]=time.process_time()-s
        logs[mode]=j
        trees[mode]=t
        arts[mode]=a
        if mode=='live':
            incumbent=t
            early=o.tape[:]
    late=list(zip(common[8:],read(common[8:]).tolist()))
    for n,tape in [(16,early),(32,early+late)]:
        suf=str(n)
        obs=Evidence(start)
        for w,v in tape[8:]:
            obs.observe(w,v)
        for k,surgery in [('lock','live'),('cut','cut'),('restore','live'),('sham','sham'),('fixed','live')]:
            name=k+suf
            trees[name]=0 if k=='fixed' else incumbent
            arts[name]=refit(obs,trees[name],surgery)
        assert arts['lock'+suf]==arts['restore'+suf]==arts['live']
        for mode in ['optimal','gini','cold','small','reverse']:
            name=mode+suf
            s=time.process_time()
            count=Counter()
            p=tape if mode!='reverse' else tape[:8]+tape[8:][::-1]
            t=pooled(p,editor,mode,count)
            trees[name]=t
            arts[name]=refit(obs,t)
            perf[name]=time.process_time()-s
            work[name]=dict(count)
    count=Counter()
    replay=pooled(early+early,editor,'cold',count)
    trees['replay']=replay
    r=Evidence(start)
    for w,v in early[8:]+early:
        r.observe(w,v)
    arts['replay']=refit(r,replay)
    work['replay']=dict(count)
    rec.update(late=late,logs=logs,clock=perf,work=work)
    test(rec,trees,arts,rows,read)
    return rec

def recipient(seed,system,kind,donor,wrong,editor):
    rng=np.random.default_rng(seed+9000)
    cols=rng.choice(10,5,replace=False)
    def read(w):
        return query(system,kind,cols,w)
    commissioned=[[int(rng.integers(1024))]*8]
    words=commissioned+[[0]+w for w in rng.integers(1024,size=(7,7)).tolist()]
    tape=list(zip(words,read(words).tolist()))
    obs=Evidence(tape[:1])
    for w,v in tape[1:]:
        obs.observe(w,v)
    count=Counter()
    base=graph(obs,Space().update(*obs.labels()),editor,count)
    trees={'none':base}
    audit={}
    for tag,obj in [('intact',donor),('deleted',0),('wrong',wrong),('restored',donor)]:
        t,spent,ok,binding=transplant(obj,obs,base)
        trees[tag]=t
        audit[tag]=[spent,ok,binding]
    arts={k:refit(obs,t) for k,t in trees.items()}
    assert arts['restored']==arts['intact']
    rec=dict(seed=seed,system=system,kind=kind,cols=cols.tolist(),tape=tape,transfer=audit)
    test(rec,trees,arts,rng.integers(1024,size=(96,12)).tolist(),read)
    return rec

def run(seed,editor,heads):
    a=time.process_time()
    records=[case(seed,s,k,editor,heads) for s in ['prior','sum'] for k in ['steady','relabel','switch','range']]
    for i in (2,3,6,7):
        rec=records[i]
        other='sum' if rec['system']=='prior' else 'prior'
        rec['recipient']=recipient(seed,other,rec['kind'],rec['trees']['live'],records[i^1]['trees']['live'],editor)
    return dict(seed=seed,rows=records,cpu=time.process_time()-a,
                child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime,
                peakKiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    begin,end,filename=sys.argv[1:]
    editor,heads=load()[0],load2()
    with open(filename,'x') as fp:
        for seed in range(int(begin),int(end)):
            result=run(seed,editor,heads)
            print(json.dumps(result,separators=(',',':')),file=fp,flush=True)
            print(seed,result['cpu'],result['child'],result['peakKiB'],flush=True)
