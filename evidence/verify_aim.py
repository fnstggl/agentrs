"""Cross-check endpoint deployments, corruption tests and exploratory change in gate form."""
from audit_aim import ROOT, ARMS, read, analyze, verify, np, json
from statistics import mean
import copy

def load(name):
    return [json.loads(s) for i in range(6) for s in (ROOT/f'{name}_{i}.jsonl').read_text().splitlines()]

def main():
    data=read()
    checks=load('check_aim')
    trial=load('bend')
    for L in [checks,trial]:
        assert [z['i'] for z in L]==list(range(92400,92424))
    assert all(z['replies']==40 and z['sets']==10 and len(z['loss'])==10 for z in checks)
    report=json.loads((ROOT/'aim_results.json').read_text())
    assert report==analyze(data)
    errors=[]
    for j,name in enumerate(['aligned','curved']):
        for k,arm in enumerate(ARMS):
            x=[z['loss'][5*j+k] for z in checks]
            errors.extend(abs(val-h['tests'][j][arm]['twelve']) for h,val in zip(data,x))
            assert abs(mean(x)-report[name][arm]['mean']['twelve'])<1e-11
            assert abs(mean(a-z['loss'][j*5] for a,z in zip(x,checks))-report[name][arm]['at12']['gain'])<1e-11
    assert max(errors)<1e-11
    for i in range(6):
        bad=copy.deepcopy(data)
        t=bad[0]['tests'][0]
        if i==0: bad[1]=bad[0]
        if i==1: t['project']['eight']+=.01
        if i==2: t['random']['trace'][0]['k']=3
        if i==3: t['masked']['trace'][0]['reply']+=1
        if i==4: t['coarse']['trace'].pop()
        if i==5: t['variance']['end']=-1
        try: verify(bad)
        except AssertionError: continue
        raise ValueError(i)
    out=dict(max_difference=max(errors),sets=240,replies=960,mutants=6,
             check_seconds=sum(z['ms'] for z in checks)/1000,bend_seconds=sum(z['ms'] for z in trial)/1000)
    ix=np.random.default_rng(99213).integers(24,size=(10000,24))
    def stat(v):
        lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int((v>0).sum()),np.sort(v)[:-1].mean()]
    for j,name in enumerate(['aligned','curved']):
        out[name]={}
        for n,key in enumerate(['twelve','end']):
            rows=[d['rows'][j][n] for d in trial]
            a,b,c=[np.array([r[k] for r in rows]) for k in ('standard','linear','quadratic')]
            assert np.isfinite([a,b,c]).all() and min(c)>=0
            assert all(abs(q-r['tests'][j]['project'][key])<1e-9 for q,r in zip(a,data))
            assert all(0<=r['curved']<=16 for r in rows)
            out[name][key]=dict(original=a.mean(),linear=b.mean(),quadratic=c.mean(),selected=sum(r['curved']>0 for r in rows),
                over_linear=stat(b-c),over_standard=stat(a-c),worst=[int(np.argmin(b-c))+92400,min(b-c)],best=[int(np.argmax(b-c))+92400,max(b-c)])
    return out

if __name__=='__main__':
    print(json.dumps(main(),indent=1,allow_nan=False))
