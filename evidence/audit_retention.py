"""Check the retention contrast directly from paired episodes."""
from pathlib import Path
import sys,json
from statistics import mean


def table(pattern):
    return [json.loads(l) for p in sorted(Path('evidence').glob(pattern)) for l in p.read_text().splitlines()]


def effect(values):
    assert len(values)==12
    return dict(mean=mean(values),wins=sum(x>0 for x in values),ties=sum(x==0 for x in values),
                omit_best=mean(sorted(values)[:-1]),omit_worst=mean(sorted(values)[1:]))


def old():
    data=table('carried_?.jsonl')
    base=table('refined_?.jsonl')
    assert len(data)==len(base)==12
    evicted=0
    damage=[]
    for i,(b,earlier) in enumerate(zip(data,base)):
        assert b['i']==earlier['i']==i and b['seed']==earlier['seed']==2629000+i*3000
        assert len(b['rows'])==4
        for j,row in enumerate(b['rows']):
            a,c,m=[row[k] for k in ('old','carry','matched')]
            ref=earlier['rows'][j]['arms']['soft']
            assert [a['loss'][t] for t in (0,4,8,16,24)]==ref['loss']
            assert a['ids']==m['ids']==[t[0] for t in ref['path']]
            assert a['ids'][:4]==c['ids'][:4]
            assert a['fits']==m['fits']==c['fits']==531200
            assert c['loss'][4]==m['loss'][4]
            assert a['loss'][:4]==c['loss'][:4]
            if 4 in a['evicted']:
                evicted+=1
            else:
                assert a['loss'][4]==c['loss'][4]
            if a['loss'][4]>.4:
                damage.append([i,j,4 in a['evicted'],a['loss'][4],c['loss'][4]])
    def gap(b,k,t):
        return mean(r['old']['loss'][t]-r[k]['loss'][t] for r in b['rows'])
    return dict(evictions=evicted,large=damage,
                contrasts={k:{str(t+8):effect([gap(b,k,t) for b in data]) for t in [4,8,16,24]}
                           for k in ['carry','matched']})


def new():
    data=table('protected_?.jsonl')
    assert len(data)==12
    for i,b in enumerate(data):
        assert b['i']==i and b['seed']==4170000+i*3000
        assert len(b['rows'])==4
        for j,r in enumerate(b['rows']):
            assert (r['novel'],r['mode'],r['j'])==((i+j//2)%2,['related','changed'][j%2],j//2)
            a=r['arms']
            for k,v in a.items():
                assert len(set(t[0] for t in v['path']))==len(v['path'])==4
                assert v['fits']==(81600 if 'static' in k else 143200)
                baseline=a['blind' if 'blind' in k else 'saved']
                assert all(v[j]==baseline[j] for j in ('before','path','eight','prior'))
    def delta(x,y):
        return effect([mean(r['arms'][x]['loss']-r['arms'][y]['loss'] for r in b['rows']) for b in data])
    out={a+' minus '+b:delta(a,b) for a,b in [('restart','saved'),('static','saved'),('blind','saved'),
             ('blind_restart','blind'),('blind_static','blind'),('static','blind_static')]}
    out['fits']=sum(a['fits'] for b in data for r in b['rows'] for a in r['arms'].values())
    return out

if __name__=='__main__':
    print(json.dumps({'carry':old,'protect':new}[sys.argv[1]](),indent=2))
