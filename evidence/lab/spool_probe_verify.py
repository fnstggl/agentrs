"""Fresh readout, independent replay and grade. No target supplied to policy."""
from .spool_verify import (digest,back,device,physical,projection,count,_fit,_score,isolate,_walk)
from .spool_counter import different
from .spool_followup import policy,ARMS,learn,KINDS
from pathlib import Path
from .stream_session import randoms
import json,sys

def verify(r,h,i,p):
    k,seed=r['kind'],r['seed']
    assert k==KINDS[i%5] and seed==62400000+100*h+i//5
    b,t,w=device(seed,k)
    def confirm(rows):
        for x,y in rows:
            assert [t['labels'][j] for j in _walk(t['graph'],x)]==y
    confirm(r['late'])
    assert [tuple(x) for x,y in r['late']]==randoms(f'followup/{seed}',16,12)
    out={}
    def grade(name,m,d,isolated=False,ns=(16,32)):
        g,s=physical(m)
        out[name]={}
        for n in ns:
            labels=projection(g,s,d[:n])
            shared=_score(g,labels,t)
            flat=count(g,d[:n],t)
            assert flat[:2]==_score(g,_fit(g,d[:n]),t)
            if isolated:isolate(r['programs'][str(n)],g,s,labels,d)
            out[name][str(n)]=dict(shared=shared,flat=flat)
    for a in ARMS:
        v=r['arms'][a]
        d=v['data']
        assert [tuple(x) for x,y in d[:8]]==w and [len(x) for x,y in d]==[6]*8+[10]*8
        confirm(d)
        symbols=list(dict.fromkeys(y for x,Y in d[:8] for y in Y))
        assert len(symbols)==3
        last=[]
        for j,q in enumerate(v['events'],8):
            e=q['before']
            assert q['seal']==digest(e) and e['prior']==digest(d[:j]) and e['word']==d[j][0]
            assert e['carried']==last
            m=e['candidates']
            pred=[back(g,e['word'],symbols) for g in m]
            assert pred==e['predictions']
            last=[g for g,y in zip(m,pred) if y==d[j][1]]
            assert last==q['survivors']
            if a=='drop':last=[]
            for slot,u,z,keys in e['witnesses']:
                assert back(m[u],keys,symbols)!=back(m[z],keys,symbols)
                if slot==e['index'] and a in ('target','drop'):
                    assert e['word'][:len(keys)]==keys and pred[u]!=pred[z]
        if a=='target':
            it=iter(d[8:])
            def response(x):
                old,ans=next(it)
                assert old==list(x)
                return ans
            check=policy(d[:8],response,p,seed,a)
            assert next(it,None) is None
            for field in ('events','finalists','winner','retained'):
                assert digest(check[field])==digest(v[field])
        if v['finalists']:
            assert v['winner']==v['finalists'][0]
            assert all(back(v['winner'],x,symbols)==y for x,y in d)
        rows=d+r['late']
        grade(a,v['winner'],rows,a=='target')
        grade(a+'_cold',v['cold'],rows)
    rows=r['arms']['target']['data']+r['late']
    g=r['arms']['target']['winner']
    z=[row[:] for row in r['cut']]
    if r['edge']:
        j,a,old,new=r['edge']
        assert j==0 and old>=1 and new==z[j][a]==r['source'][0][a]
        z[j][a]=old
    assert z==g
    for arm in ('source','cut','library'):grade(arm,r[arm],rows)
    grade('full',r['full'],rows,ns=(32,))
    return dict(kind=k,seed=seed,scores=out)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    root,h=Path(sys.argv[1]),int(sys.argv[2])
    header,*rows=map(json.loads,(root/f'probe{h}.jsonl').read_text().splitlines())
    p,z=learn(h)
    assert digest(z['memory'])==digest(header['memory']) and len(rows)==20
    with (root/f'grade{h}.jsonl').open('x') as f:
        for i,r in enumerate(rows):
            print(json.dumps(verify(r,h,i,p),separators=(',',':')),file=f,flush=True)
