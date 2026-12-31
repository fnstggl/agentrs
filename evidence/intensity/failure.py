"""Evaluator-only witness on the first Design Motion release that retained no delay."""
import json
from .records import read,FIRST,require,canonical,commit_once,digest
from .host import device,response
from .grade import predict
from .compile import emit
from pathlib import Path


def report():
    panel=read('learn-design')
    k='Motion'
    g=next(g for g in range(FIRST,FIRST+8)
           if not any(m for m,_,_ in panel[g,k]['arms']['live']['sp']))
    arm=panel[g,k]['arms']['live']
    log=panel[g,k]['logs']['16']['live']
    sp,h=device(g,k)
    gold=emit(sp)
    head=read('grade-learn-design')[g,k]['arms']['live']['16']['head']['h']
    def test(pair):
        z=predict(arm['raw'],pair)
        t=predict(gold['raw'],pair)
        require((z[0]==z[1]).all(),'feature mismatch')
        mu=response(sp,h,pair)
        require(abs(mu[0,-1]-mu[1,-1])>320,'not distinguished')
        y=head[0]+z@head[1:]
        return dict(words=pair,features=z[0].tolist(),targets=mu.tolist(),
                    gold_features=t.tolist(),prediction=y[0].tolist())
    words=[[i] for i in range(1,4097)]
    classes={}
    mu=response(sp,h,words)
    for i,a in enumerate(predict(arm['raw'],words)[:,0]):
        j=classes.setdefault(tuple(a),i)
        if abs(mu[i,0]-mu[j,0])>320:
            shortest=test([words[j],words[i]])
            break
    else:
        raise ValueError('no one-frame witness')
    m,d,v=min(sp,key=lambda x:x[1])
    w=1+sum((val>=0)<<i for i,val in enumerate(v))
    timed=test([[i]+[0]*(d-1)+[w] for i in (w,4097-w)])
    return dict(g=g,k=k,sha=arm['sha'],prefix=log['read'],head=head,base=log['keep'],
                attempts=[[z['choice'],z['rank'],z['unique']] for z in log['path']],
                shortest=shortest,interference=timed)


if __name__=='__main__':
    details=report()
    commit_once(Path(__file__).with_suffix('.json'),canonical(details))
    print(json.dumps(details))
