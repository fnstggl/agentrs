"""Fresh numerical reader. Does not import learner, arithmetic source or VM."""
from functools import lru_cache
from collections import Counter,defaultdict
import json
import numpy as np
import sys

prev,now=np.indices((16,16)).reshape(2,256)
def truth(r):
    idx=r['bit']
    a,b,c,d=[((prev if j==idx else now)>>j)&1 for j in range(4)]
    if r['kind']=='overflow':
        z=(b&d)|((b|d)&a&c)
    elif r['kind']=='less':
        z=((1-b)&d)|((b==d)&(1-a)&c)
    else:
        assert r['kind']=='pair'
        z=(a+b+c+d==2)
    return z.astype(int)^r['flip']

@lru_cache(None)
def slots(text):
    g=json.loads(text)
    mem=[np.full(256,b) for b in g['initial']]
    for u in (prev,now):
        out=[]
        nxt=list(mem)
        for op,*a in g['nodes']:
            if op=='input':v=u
            elif op=='constant':v=np.full(256,a[0])
            elif op=='compare':v=out[a[0]]==out[a[1]]
            elif op=='select':v=np.where(out[a[0]],out[a[1]],out[a[2]])
            elif op=='gather':v=np.array(a[1])[out[a[0]]]
            elif op=='read':v=mem[a[0]]
            elif op=='write':nxt[a[0]]=out[a[1]];v=None
            else:raise ValueError(op)
            out.append(v)
        mem=nxt
    return out[g['out']]

def check(r):
    y=truth(r)
    ids=np.array([16*a+b for (a,b),_ in r['pool']])
    assert len(ids)==len(set(ids))==32
    assert np.array_equal(y[ids],[v for w,v in r['pool']])
    assert list(ids[:8])==[0,17,34,85,102,119,170,255]
    test=np.setdiff1d(np.arange(256),ids)
    def verify(s,grade,n):
        h=[int(2*y[ids[:n]][s[ids[:n]]==j].sum()>(s[ids[:n]]==j).sum()) for j in (0,1)]
        assert grade==[int((np.array(h)[s[test]]==y[test]).sum()),224,h]
    for i,f in enumerate(r['offers']):
        d=f['choice']
        assert len(f['alternatives'])==len(d['survivors'])
        if d['action'] is None:
            assert i==r['sought']
            continue
        assert d['action']==r['pool'][i+8][0]
        preds=np.array([((h>>(1-slots(raw)))&1) for raw,h in f['alternatives']])
        assert (preds[:,ids[:i+8]]==y[ids[:i+8]]).all()
        assert preds[:,ids[i+8]].tolist()==d['forecast']
        mass=np.unique(preds,axis=0)
        split=np.minimum(mass.sum(0),len(mass)-mass.sum(0))
        assert split.max()>0 and split.argmax()==ids[i+8]
    assert r['sought']==sum(x['choice']['action'] is not None for x in r['offers'])
    first=r['offers'][0]
    old=slots(first['alternatives'][0][0])
    assert not json.loads(first['alternatives'][0][0])['initial']
    assert first['before']['status']=='agreement on pool'
    for i,n in enumerate((16,32)):
        s=slots(r['live']['graph'])
        verify(s,r['live']['grade'][i],n)
        for tag in ('old','cut'):verify(old,r[tag][i],n)
        for tag in ('sham','restored'):verify(s,r[tag][i],n)
        # The grade after cutting a new read must equal that of the parent.
    for k,q in r['competitors'].items():
        verify(slots(q['graph']),q['grade'],16 if k in ['restart','exhaust'] else 32)
    assert len(r['live']['bills'])==len(r['competitors']['restart']['bills'])
    assert bool(r['hit'])==any(np.array_equal(slots(raw),y) or
        np.array_equal(1-slots(raw),y) for raw,h in first['alternatives'])

if __name__=='__main__':
    rows=list(map(json.loads,open('screen.jsonl')))
    assert len(rows)==len({(r['kind'],r['bit'],r['flip'],r['name']) for r in rows})==126
    for r in rows:check(r)
    print('126 complete records, validated fresh fits',126*14,'committed purchases',sum(x['sought'] for x in rows))
    print('changes per policy: live16 live32 same16 same32 all16 all32 old16 cut16',
          'coverage exactLock meanSplits 16unsupported liveCPU pooled16CPU exhaustive16CPU')
    for name in dict.fromkeys(r['name'] for r in rows):
        X=[r for r in rows if r['name']==name and r['bit']!=-1]
        assert len(X)==12
        S=lambda fn:sum(fn(r) for r in X)
        print(name,*[S(lambda r:r['live']['grade'][i][0]) for i in [0,1]],
              *[S(lambda r:r['competitors'][k]['grade'][0]) for k in ['restart','end','exhaust','exhaust32']],
              *[S(lambda r:r[k][0][0]) for k in ('old','cut')],
              S(lambda r:bool(r['hit'])),S(lambda r:r['live']['grade'][0][0]==224),
              round(S(lambda r:r['sought'])/12,2),S(lambda r:r['live']['err']>0),
              round(S(lambda r:r['live']['seconds']),3),
              *[round(S(lambda r:r['competitors'][k]['seconds']),3) for k in ['restart','exhaust']])
        print('  identical 16 graph to restart',S(lambda r:r['live']['graph']==r['competitors']['restart']['graph']),
              'multiport locks',S(lambda r:r['live']['site'] is not None and len(r['live']['site'][1])>1))
    for flip in [0,1]:
        X=[r for r in rows if r['bit']==-1 and r['flip']==flip]
        print('invert' if flip else 'keep',len(X),[sum(r['live']['grade'][i][0] for r in X) for i in [0,1]],
              'max',len(X)*224)
    for r in rows:
        if r['bit']!=-1 and r['name'] in ('net','benefit','all'):
            print(r['name'],r['kind'],r['bit'],r['live']['grade'][0][0],len(r['hit']),
                bool(r['live']['err']),r['sought'],r['live']['site'])
