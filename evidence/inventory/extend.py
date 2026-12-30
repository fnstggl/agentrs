"""Two post-hoc contrasts, original data and unmodified utility coefficients."""
import json
import resource
import sys
import time
import numpy as np
from lab.bench import condition,proposals
from lab.utility import features,edit,choose
from lab.graph import check
from work.route import canonical,commit_once,digest
from .screen import public_design
from .host import world,goals
from .study import deploy,code
from .reuse import transfer
from .practice import ROOT,TMP,GROUPS


def rank(rows,prior,allow=True):
    state=condition(rows)
    pool=proposals(state)
    if allow and not state[0]:
        pool=edit(rows,pool)
    x=features(pool,public_design())
    weights=np.array(prior['live'])
    sham=np.array(prior['shuffle'])
    fixed=np.zeros_like(weights)
    fixed[0]=-1
    choices={}
    for count,name in [(128,'utility'),(len(pool),'expanded')]:
        for prefix,w in [('',weights),('fixed_',fixed),('shuffle_',sham)]:
            choices[prefix+name]=choose(pool[:count],x[:count],w,state[0])
    # Distinct cold reduction, reversing tie order. It may also recover the same graph.
    if state[0]:
        choices['reverse']=choices['expanded']
    else:
        vals=x@weights
        choices['reverse']=pool[len(pool)-1-vals[::-1].argmax()].tolist()
    return choices,dict(size=len(pool),unique=len(np.unique(pool,axis=0)),
                        rejected=(0 if state[0] else 256-len(pool)),pool=digest(canonical(pool.tolist())),
                        scores=digest(canonical((x@weights).tolist())),forecast=len(pool)*128*3)


def test(r,prior):
    h,k=r['group'],r['kind']
    data=r['rows']
    trees,first=rank(data[:16],prior)
    check(trees['fixed_utility']==r['trees']['medoid'])
    repeat,audit=rank(data[:16],prior)
    check(repeat==trees and first==audit)
    trees['identity']=repeat['expanded']
    caps={}
    for n in (16,32):
        if n==32:
            later,last=rank(data,prior)
            trees.update({key+'32':v for key,v in later.items()})
        raw={key:code(v) for key,v in trees.items()}
        main=trees['expanded']
        raw.update({op:code(main,op) for op in ('cut','sham')})
        raw['restore']=code(main)
        caps[n]=deploy(raw,data[:n],goals(h),world(h,k))
        out=caps[n]['outputs']
        check(out['expanded']==out['identity']==out['restore'] and out['expanded'][1:3]==out['sham'][1:3])
    check(all(v[0]==caps[32]['outputs'][key][0] for key,v in caps[16]['outputs'].items()))
    return dict(group=h,kind=k,early=first,audit=audit,late=last,caps=caps,trees=trees)


def run(h,prior):
    cases=[r for r in map(json.loads,(ROOT/'rows.jsonl').read_text().splitlines()) if r['group']==h]
    outputs={}
    for r in cases:
        k=r['kind']
        file=TMP/f'extended-{h}-{k}.json'
        if not file.exists():
            t,c=time.process_time(),resource.getrusage(-1).ru_utime
            x=test(r,prior)
            x.update(cpu=time.process_time()-t,child=resource.getrusage(-1).ru_utime-c)
            commit_once(file,canonical(x))
        outputs[k]=json.loads(file.read_bytes())
    for k,x in outputs.items():
        t,c=time.process_time(),resource.getrusage(-1).ru_utime
        other=outputs['return' if k=='spend' else 'spend']['trees']['expanded']
        x['reuse']=transfer(h,k,other,x['trees']['expanded'],k in ('return','spend'))
        x.update(bind=time.process_time()-t,refit=resource.getrusage(-1).ru_utime-c)
    return outputs.values()


if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    priors={r['group']:r for r in map(json.loads,(ROOT/'utility.jsonl').read_text().splitlines())}
    for h in map(int,sys.argv[1:]):
        check(h in GROUPS)
        p=TMP/f'extended{h}.jsonl'
        if not p.exists():
            commit_once(p,b''.join(canonical(v)+b'\n' for v in run(h,priors[h])))
        print(h,flush=True)
