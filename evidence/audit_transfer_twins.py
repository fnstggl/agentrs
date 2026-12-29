"""Validate crossed purchase histories and reconstruct paired contrasts."""
from pathlib import Path
import numpy as np, json, math, copy
BASE=Path(__file__).resolve().parent
arms=['info','variance','random','batch','cross','blank']
def require(ok):
    if not ok: raise ValueError('bad twin record')
def read():
    return [json.loads(line) for j in range(12) for line in (BASE/f'transfer_twins_{j}.jsonl').read_text().splitlines()]
def ids(a):
    return [q['id'] for q in a['trace']]
def validate(H):
    require([h['i'] for h in H]==list(range(95700,95748)))
    for h in H:
        require(len(h['out'])==2)
        a,b=[t['results'] for t in h['out']]
        require(ids(a['batch'])==ids(b['batch']))
        require(a['info']['trace'][0]['pred']==b['info']['trace'][0]['pred'])
        for t,o in zip(h['out'],[b,a]):
            r=t['results']
            require(set(r)==set(arms))
            require(ids(r['cross'])==ids(o['info']))
            require(ids(r['blank'])==ids(r['info']))
            require(ids(r['random'])==list(range(8)))
            require(len({v['eight'] for k,v in r.items() if k!='blank'})==1)
            seen={}
            for v in r.values():
                require(len(v['trees'])==16 and all(0<=x<576 for x in v['trees']))
                require(len(set(ids(v)))==len(v['trace'])==8)
                for q in v['trace']:
                    require(0<=q['id']<24 and math.isfinite(q['reply']))
                    require(seen.setdefault(q['id'],q['reply'])==q['reply'])
                require(all(math.isfinite(v[k]) and v[k]>=0 for k in ['eight','locked','sixteen','common']))
            require(all(math.isfinite(t[k]) and t[k]>=0 for k in ['restart','crossed','wrong']))
def summarize(H):
    validate(H)
    raw=[t for h in H for t in h['out']]
    def values(a,k):
        return np.array([t['results'][a][k] if a else t[k] for t in raw]).reshape(-1,2)
    idx=np.random.default_rng(70813).integers(48,size=(10000,48))
    def diff(x):
        d=x.mean(1)
        lo,hi=np.percentile(d[idx].mean(1),[2.5,97.5])
        omit=(d.sum()-d.max())/47
        return [float(v) for v in (d.mean(),lo,hi,omit)]+[int((d>0).sum()),bool(lo>0 and omit>0)]
    result={}
    for k in ['eight','sixteen','common','locked']:
        x=values('info',k)
        result[k]={a:[float(values(a,k).mean()),*diff(values(a,k)-x)] for a in arms}
    for k in ['restart','crossed','wrong']:
        x=values(None,k)
        result[k]=[float(x.mean()),*diff(x-values('info','common'))]
    result['locked16']=diff(values('info','locked')-values('info','sixteen'))
    result['gain16']=diff(values('info','eight')-values('info','sixteen'))
    result['claims']={'asking':all(result[k][a][-1] for k in ['sixteen','common'] for a in arms[1:5]),
        'revision':all(result[k][-1] for k in ['locked16','wrong','crossed']),
        'memory':all(result[k]['blank'][-1] for k in ['sixteen','common'])}
    result['timing']=[sum(h[k] for h in H) for k in ['ms','setup']]
    result['different_orders']=sum(ids(h['out'][0]['results']['info'])!=ids(h['out'][1]['results']['info']) for h in H)
    result['different_sets']=sum(set(ids(h['out'][0]['results']['info']))!=set(ids(h['out'][1]['results']['info'])) for h in H)
    result['harm']=int((values('info','sixteen')>values('info','eight')).sum())
    result['unseparated']=sum(h['disagreements']==0 for h in H)
    result['by_context']={k:values('info',k).mean(0).tolist() for k in ['mass','eight','sixteen','common']}
    result['chosen']=sum((v['results']['info']['mass']>.5)==(i%2) for i,v in enumerate(raw))
    return result
if __name__=='__main__':
    data=read()
    out=summarize(data)
    for j in range(5):
        bad=copy.deepcopy(data)
        a=bad[0]['out'][0]['results']
        if j==0: bad[-1]=bad[0]
        if j==1: a['cross']['trace'][1]['id']=a['cross']['trace'][0]['id']
        if j==2: a['random']['trace'][1]['id']=28
        if j==3: a['blank']['trace'][4]['reply']+=1
        if j==4: a['info']['sixteen']=float('nan')
        try: validate(bad)
        except ValueError: continue
        raise ValueError('mutant')
    print(json.dumps(out,indent=1,allow_nan=False))
