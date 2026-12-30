"""Open one extra word per fork after verifying committed forecasts."""
import base64,gzip,json,sys
from pathlib import Path
from collections import Counter
from time import process_time_ns
from .stream_probe import cases,pool,predict,key,fit,digest
from .stream_session import cold
from .stream_verify import _score,_walk
from .worlds.stream_edit import device

def answer(problem,q):
    seed,kind,tables,data=problem
    start=process_time_ns()
    assert (seed,kind)==(q['seed'],q['kind'])
    work=Counter()
    models=pool(tables,data,work)
    assert all(q['bill'][k]==v for k,v in work.items())
    assert q['identity']==digest([m for op,m in models]) and q['options']==[op for op,m in models]
    for mode in ('active','random'):
        w,forecasts=q[mode]
        assert len(w)==10 and all(w!=a for a,_ in data)
        assert forecasts==[list(predict(m,w)) for op,m in models]
    base,hidden=device(seed,kind)
    truth=key(hidden['graph'],hidden['labels'])
    live=(tables['live'],fit(tables['live'],data))
    r=dict(seed=seed,kind=kind,deep=len(hidden['graph'])>=7,
           live=_score(*live,hidden),first=_score(*models[0][1],hidden),
           pool=len(models),perfect=next((i for i,(_,m) in enumerate(models) if key(*m)==truth),None))
    for mode in ('active','random'):
        w,forecasts=q[mode]
        new=[hidden['labels'][i] for i in _walk(hidden['graph'],w)]
        errors=[sum(a!=b for a,b in zip(new,f,strict=True)) for f in forecasts]
        best=errors.index(min(errors))
        rows=data+[(w,new)]
        g,bill=cold(base,rows,seed,'stream')
        r[mode]=dict(reply=new,best=best,min_errors=errors[best],tied=errors.count(errors[best]),
                    refuted=list(predict(live,w))!=new,chosen=q['options'][best],
                    rerank=_score(*models[best][1],hidden),
                    cold=_score(g,fit(g,rows),hidden),bill=bill,cold_graph=g)
    r['cpu_ns']=process_time_ns()-start
    return r

if __name__=='__main__':
    raw=gzip.decompress(base64.b64decode(Path('stream_questions.gz.b64').read_bytes()))
    questions=list(map(json.loads,raw.splitlines()))
    assert len(questions)==512
    with open(sys.argv[2],'x') as f:
        for p,q in zip(cases(sys.argv[1]),questions,strict=True):
            print(json.dumps(answer(p,q),separators=(',',':')),file=f,flush=True)
