"""Prefix-only quality and censoring diagnostics using the unchanged original learner."""
from time import process_time
import numpy as np
import json
from lab.bench import evaluate
from lab.requirements import choose,score_slots
from lab.graph import check
from .study import TRAIN,code
from .practice import ROOT,TMP
from .screen import fit
from .host import goals
from work.route import canonical,commit_once

STEPS=(0,1,2,4,8,16,24)


def profile(r):
    h=r['group']
    data=r['rows']
    words=goals(h)
    gold=r['caps']['16']['gold']
    weights={p['n']:np.array(p['weights']['live']) for p in TRAIN if p['group']==h}
    weights[0]=np.zeros(128)
    answer={}
    for n,w in weights.items():
        points=[]
        for extra in STEPS:
            paid=data[:8+extra]
            spec=choose(paid,score_slots(paid,w))
            head=fit(code(spec),paid)
            raw=evaluate(np.array([spec]),words)[0]
            bits=sum(head[int(v)]<<i for i,v in enumerate(raw))
            quality=128-(bits^gold).bit_count()
            points.append(quality)
            if extra==8:
                key={0:'zero',100:'p100',1000:'p1000',10000:'live'}[n]
                check(bits==r['caps']['16']['outputs'][key][2] and spec==r['trees'][key])
            if n==10000 and extra<24:
                check(spec==r['pre'][extra][2])
            if n==10000 and extra==24:
                check(bits==r['caps']['32']['outputs']['revision'][2])
        first=next((s for s,q in zip(STEPS,points) if q==128),None)
        answer[n]=dict(correct=points,first_perfect=first,cap_charged=14*(8+(24 if first is None else first)))
    return dict(group=h,kind=r['kind'],steps=list(STEPS),profile=answer)


if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    for r in map(json.loads,(ROOT/'rows.jsonl').read_text().splitlines()):
        f=TMP/'prefix-{}-{}.json'.format(r['group'],r['kind'])
        if not f.exists():
            t=process_time()
            record=profile(r)
            record['cpu']=process_time()-t
            commit_once(f,canonical(record))
        print(f.read_text(),flush=True)
