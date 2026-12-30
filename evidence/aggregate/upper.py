"""Retrospective assessment-side one-term maxima and best possible cell votes."""
from collections import Counter,defaultdict
import json,sys,time
from pathlib import Path
import numpy as np
from lab.mixture import SPEC,check,feature_ids,design,normalize,round_count
from lab.indicator import assemble,refit,infer
from work.route import canonical,commit_once,digest
from .plant import answers,systems,goals


def errors(columns,y):
    hist=defaultdict(Counter)
    for code,target in zip(columns,y,strict=True):
        hist[code.tobytes()][int(target)]+=1
    return len(hist),int(len(y)-sum(max(c.values()) for c in hist.values()))


def all_hits(paid,goals,truth,ids,observations):
    # Solve the KKT block with a shared inverse for 15 retained columns.
    x=paid[:,ids]
    z=goals[:,ids]
    m=np.block([[x.T@x+np.eye(len(ids)),np.ones((len(ids),1))],
                [np.ones((1,len(ids))),np.zeros((1,1))]])
    b=np.append(x.T@observations,8)
    v=np.vstack([x.T@paid,np.ones(paid.shape[1])])
    a=np.linalg.inv(m)
    w=a@b
    off=a@v
    denom=1+paid.sum(axis=0)-(v*off).sum(axis=0)
    check(np.min(denom)>0)
    move=(observations@paid-w@v)/denom
    pred=(z@w[:-1])[:,None]+(goals-z@off[:-1])*move
    hits=(round_count(pred)==truth[:,None]).sum(axis=0)
    hits[ids]=-1
    return hits


def one(root,g,k):
    rows=json.loads((root/'obs'/f'{g}-{k}-integrated.json').read_bytes())[0]['rows']
    artifact=json.loads((root/'transfer'/f'{g}-{k}-live.json').read_bytes())[0]['16']
    ids=feature_ids(artifact['terms'])
    check(len(ids)==len(set(ids))==16)
    check(artifact['raw']==digest(assemble(artifact['terms']).dump().encode()))
    system=systems(g)[k]
    words=goals(g)
    y=np.array([answers(system,w) for w in words])
    trials=design(words)
    cells,err=errors(trials[:,ids],y)
    result=dict(cells=cells,forced=err)
    for n in [16,32]:
        measured,flip=normalize(rows[:n])
        target=8-y if flip else y
        x=design([w for w,_ in rows[:n]])
        scores=[]
        original=artifact['score'][str(n)]['hits']
        for i in range(16):
            hits=all_hits(x,trials,target,ids[:i]+ids[i+1:],measured)
            check(int(hits[ids[i]])==original)
            scores.append(hits)
        a=np.stack(scores)
        hits=int(a.max())
        i,j=map(int,np.unravel_index(a.argmax(),a.shape))
        winner=ids.copy()
        winner[i]=j
        vm=assemble([SPEC[p] for p in winner]).dump()
        fitted=refit(vm,len(winner),rows[:n])
        pred=infer(vm,fitted,words)
        check(int((pred==y).sum())==hits)
        result[str(n)]=dict(original=original,hits=hits,position=i,predicate=j,
                     ties=int((a==hits).sum()),better=int((a>original).sum()),
                     digest=digest(a.astype('<i2').tobytes()),verified=digest(vm.encode()),
                     population=int((a>=0).sum()))
    return result


if __name__=='__main__':
    src=Path(sys.argv[1])
    out=src/'upper'
    out.mkdir(exist_ok=True)
    table={}
    for g in range(16):
        for k in ('select','store'):
            start=time.process_time()
            key=f'{g}-{k}'
            f=out/(key+'.json')
            if not f.exists():
                v=one(src,g,k)
                commit_once(f,canonical([v,time.process_time()-start]))
            table[key]=json.loads(f.read_bytes())[0]
    print(canonical(table).decode())
