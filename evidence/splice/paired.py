"""Synthesize one graph per public transcript before grading."""
import json
from pathlib import Path
from time import process_time
import numpy as np
import torch
from lab.graph import check
from lab.future_fit import generate,costs,rerank,native
from lab.future_pairs import forecast
from work.route import canonical,commit_once,digest
from .obscured import draw,artifact,A,LAWS
from .course import frozen,modelhash
from . import within,edsm

ROOT=Path(__file__).parent
FOLDER=ROOT/'.cache'/'fits'
NEURAL=('true','once','initial','rotate','within')
SEARCH=NEURAL+('prior','pair','future','pooled')
ARMS=SEARCH+('merge','constant','last','two')


def models():
    nets={k:frozen(k) if k!='within' else within.frozen() for k in NEURAL}
    receipt=json.loads((ROOT/'traces.json').read_bytes())
    alt=json.loads((ROOT/'within.json').read_bytes())
    for k,net in nets.items():
        expected=(alt if k=='within' else receipt[k] if k=='rotate' else receipt['true'])
        value=expected['initial'] if k=='initial' else expected['history'][0 if k=='once' else -1]['sha']
        check(modelhash(net)==value)
    return nets


def probabilities(nets,rows,counts):
    pred={}
    timing={}
    for name in NEURAL:
        t=process_time()
        pred[name]=forecast(nets[name],rows)
        timing[name]=process_time()-t
    t=process_time()
    u,v,j,m=counts
    y,p,e=pred['true']
    mu=m/j if rows[0][1]==0 else 1-m/j
    pred['prior']=(np.full(y.shape,mu),np.full(p.shape,v/u),e)
    timing['prior']=process_time()-t
    check(all(np.array_equal(z[2],e) for z in pred.values()))
    return pred,timing


def prepare(rows,pred):
    values={k:costs(A,rows,*v) for k,v in pred.items()}
    for k in ('pair','future'):
        values[k]=costs(A,rows,*pred['true'],term=k)
    return values


def code(t):
    return ''.join(format(x,'x') for x in t) if t else None


def fit(nets,rows,counts,validate=False):
    signal,timing=probabilities(nets,rows,counts)
    t=process_time()
    values=prepare(rows,signal)
    timing['advantages']=process_time()-t
    ordered=sorted(rows,key=lambda r:(len(r[0]),r[0]))
    t=process_time()
    alt=forecast(nets['true'],ordered)
    values['pooled']=costs(A,ordered,*alt)
    timing['alternate']=process_time()-t
    banks={}
    for name in SEARCH:
        t=process_time()
        alt_mode=name=='pooled'
        r=ordered if alt_mode else rows
        pool,score,stats=generate(A,r,values[name],alternate=alt_mode)
        timing[name+'-search']=process_time()-t
        if validate and pool:
            check(np.max(abs(rerank(A,r,pool,values[name])-score))<1.e-11)
        banks[name]=dict(pool=list(map(code,pool)),work=stats,
                         score=digest(score.tobytes()),best=float(score[0]) if len(score) else None)
    t=process_time()
    q=edsm.fit(A,rows)
    timing['merge']=process_time()-t
    banks['merge']=dict(pool=[code(q['table'])] if q['table'] else [],work=q['stats'])
    for name,table in [('constant',[0]*A),('last',list(range(A))*A),
                       ('two',[(s%A)*A+x for s in range(A*A) for x in range(A)])]:
        banks[name]=dict(pool=[code(table)])
    for name in ARMS:
        b=banks[name]
        raw=artifact([int(x,16) for x in b['pool'][0]]) if b['pool'] else None
        b['export']=digest(raw.encode()) if raw else None
    data=dict(bank=banks,input=digest(canonical(rows)),signals={k:[y.tolist(),p.tolist()]
           for k,(y,p,e) in signal.items()},mask=signal['true'][2].astype(int).tolist())
    return data,timing


def solve(nets,rows,counts,i):
    data,cpu=fit(nets,rows,counts,validate=True)
    repeat,cost=fit(nets,rows,counts)
    check(canonical(data)==canonical(repeat))
    return dict(results=data,cpu=cpu,audit=cost,case=i,sha=digest(canonical(data)))


def cases():
    for k in LAWS:
        for i in range(32):
            yield k,i


def production():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    n=models()
    native()
    counts=json.loads((ROOT/'purchases.json').read_bytes())['counts']
    FOLDER.mkdir(parents=True,exist_ok=True)
    index=[]
    for law,i in cases():
        _,rows,_=draw('test-pair',law,i)
        stamps=[]
        for b in [16,32]:
            label=f'{law}-{i}-{b}'
            path=FOLDER/(label+'.json')
            if not path.exists():
                commit_once(path,canonical(solve(n,rows[:b],counts,label)))
            r=json.loads(path.read_bytes())
            check(r['case']==label and digest(canonical(r['results']))==r['sha'])
            check(digest(canonical(rows[:b]))==r['results']['input'])
            stamps.append(r['sha'])
        index.append([law,i,*stamps])
        if (i+1)%8==0:
            print(law,i+1,stamps[0][:12],flush=True)
    commit_once(ROOT/'selection.json',canonical(index))


if __name__=='__main__':
    production()
