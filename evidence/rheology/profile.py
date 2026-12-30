"""Secondary experience curve. Scores use the exact D01 terminal feature formula."""
import json
from time import process_time,monotonic
import sys
import numpy as np
from lab.path_memory import quantize,compile_graph,bounds,design
from lab.path_conditional import compress
from lab.path_search import data
from lab.graph import check
from .challenge import archive,records
from .host import GROUPS,goals
from .pilot import TMP
from .teach import load,STEPS
from work.route import commit_once,canonical,digest

CAPS=(2,3,4,6,10,16,18,32)
NAMES=('zero','hundred','thousand','conditional')


def evaluate(spec,paid,mat,gold):
    z=quantize(spec)
    ids,weight=map(np.array,zip(*z))
    # Normalize only through the fresh head. All moment arithmetic before
    # the last division uses arbitrary-precision Python integers.
    out=(np.rint(mat[:,ids]*bounds()[2][ids]).astype(np.int64)@weight).tolist()
    x=out[:len(paid)]
    y=[v for _,v in paid]
    n=len(y)
    a=sum(x)
    b=sum(y)
    d=n*sum(t*t for t in x)-a*a
    cov=n*sum(u*v for u,v in zip(x,y))-a*b
    def apply(u):
        guess=round((b*d+cov*(n*u-a))/(n*d)) if d else round(b/n)
        return max(0,min(1000,guess))
    prediction=[apply(u) for u in out[-len(gold):]]
    return dict(program=digest(compile_graph(spec).encode()),prediction=digest(canonical(prediction)),
               correct=sum(abs(v-u)<=20 for v,u in zip(gold,prediction)))


def curve(r,base,models):
    t,w=process_time(),monotonic()
    rows=r['paid']
    a=design([word for word,v in rows]+goals(r['group']))
    gold=r['caps']['16']['gold']
    measurements=[]
    for name,model in zip(NAMES,models):
        for n in CAPS:
            observed=rows[:n]
            for condition in ('real','old','neutral'):
                if n==2 and condition!='real':
                    continue
                part=(observed if condition=='real' else
                      (rows[:2]+[rows[0]]*(n-2) if condition=='neutral' else (rows[:2]*16)[:n]))
                x,y=data(part)
                p=model.infer(x,y)
                spec=compress(x,y,p)
                result=evaluate(spec,observed,a,gold)
                if condition=='real' and n in (16,32):
                    cap=base['caps'][str(n)]
                    tag=name+('32' if n==32 else '')
                    ref=cap['outputs'][tag]
                    check(result['correct']==cap['score'][tag] and
                          result['program']==ref[0] and result['prediction']==digest(canonical(ref[3])))
                measurements.append(dict(prior=name,n=n,selection=condition,
                    input=digest(canonical(part)),posterior=digest(p.tobytes()),spec=spec,**result))
    return dict(group=r['group'],kind=r['kind'],rows=measurements,
                cpu=process_time()-t,wall=monotonic()-w)


if __name__=='__main__':
    out=[]
    current=None
    for r,base in zip(records('study-live'),records('compress'),strict=True):
        h,k=r['group'],r['kind']
        f=TMP/f'profile-{h}-{k}.json'
        if not f.exists():
            if current!=h:
                models=[load(h,'live',n) for n in STEPS]
                current=h
            commit_once(f,canonical(curve(r,base,models)))
        entry=json.loads(f.read_bytes())
        check((h,k)==(entry['group'],entry['kind']))
        out.append(entry)
        print(h,k,flush=True)
    archive('profile',out)
