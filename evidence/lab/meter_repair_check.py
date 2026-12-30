"""Separate reconstruction of the fixed-question diagnosis, without the repair solver."""
from pathlib import Path
import json,sys
import numpy as np
from .stream_verify import _fit,_verify_export,_valid
from .meter_verify import digest
from .propose import apply
from .export import compile_table
from .worlds.format_meter import instrument,questions

def check(row,source,reference,h):
    for key in ('kind','seed'):
        assert row[key]==source[key]==reference[key]
    d=source['data']
    q=questions(row['seed'])
    f=instrument(h,row['seed'],row['kind'])
    target=[f(w)[-1] for w in q]
    assert digest(q)==reference['questions'] and digest(target)==reference['targets']
    panel=np.array(q[:2048]).T
    out={}
    assert row['arms']['original']['graph']==source['graphs']['live']
    assert row['arms']['cold']['log'][-1]['code']==row['arms']['both']['log'][-1]['code']
    for a,r in row['arms'].items():
        g=r['graph']
        assert _valid(g)
        b=dict(graph=[[0]*4],labels=[0])
        for token in r['edits']:b=apply(b,token)
        assert b['graph']==g
        log=r['log']
        assert [v['cap'] for v in log]==([1800] if a=='cold' else [100]*8+[1000] if a in ('both','delayed') else [200]*9)
        assert all(0<=v['bill']['nodes']<=v['cap'] for v in log)
        states=np.zeros(2048,dtype=np.int64)
        graph=np.asarray(g)
        for letter in panel:states=graph[states,letter]
        scores=[]
        for n in (16,32):
            labels=_fit(g,d[:n])
            p=r['export16'] if n==16 else compile_table(g,labels).dump()
            _verify_export(p,g,labels,[w for w,y in d]+q[:3],True)
            scores.append(int(np.sum(np.asarray(labels)[states]==target[:2048])))
        out[a]=dict(hit=scores,empty=int(not log[-1]['candidates']),
                    nodes=sum(x['bill']['nodes'] for x in log),cpu_ns=r['cpu_ns'],
                    switches=sum(u['code']!=v['code'] for u,v in zip(log,log[1:])))
    for a in ('live','scratch','active','library','merge'):
        scores=[reference['scores'][a][n][0] for n in ('16','32')]
        if a=='live':assert scores==out['original']['hit']
        else:out[a]=dict(hit=scores)
    out['scratch32']=dict(hit=[None,reference['scores']['scratch32']['32'][0]])
    return dict(kind=row['kind'],seed=row['seed'],scores=out)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    folder,h=Path(sys.argv[1]),int(sys.argv[2])
    def read(stem):
        return list(map(json.loads,(folder/f'{stem}{h}.jsonl').read_text().splitlines()))
    h1,*rows=read('repair')
    h2,*sources=read('trial')
    refs=read('scores')
    assert h1['history']==h2['history']==h and len(rows)==20
    with (folder/f'checked{h}.jsonl').open('x') as f:
        for group in zip(rows,sources,refs,strict=True):
            print(json.dumps(check(*group,h),separators=(',',':')),file=f,flush=True)
