"""Independent observation, joint causal state, readout and mask audit."""
import numpy as np
from pathlib import Path
from collections import Counter
from .freight_read import terms,path
import sys,json

def certificate_counts():
    hist=Counter()
    for k in range(87110,87142):
        jobs=json.loads(Path('freight',f'{k}.json').read_text())['jobs']
        for kind in ['bridge','return']:
            j=jobs[kind]
            neg=[x for x,y in j['rows']['proof'] if y==0]
            for x,y in j['rows']['proof']:
                if not y or any(x&c==c for c in j['base']):continue
                smaller=[x^(1<<b) for b in range(8) if x>>b&1]
                if all(any(z&v==z for v in neg) for z in smaller):
                    a,b=j['base']
                    hist[((x&~(a|b)).bit_count(),*sorted([(x&a).bit_count(),(x&b).bit_count()]))]+=1
    return hist

def verify(h):
    ps=terms(h)
    ps['bypass']=ps['keep']+[sum(1<<h['order'].index(i) for i in [6,*range(h['j']+1,6)])]
    def labels(p):
        v=np.zeros(256,bool)
        for m in p:v|=np.arange(256)&m==m
        return v
    donor=labels(ps['keep'])
    assert h['base']==ps['keep']
    for name,d in h['jobs'].items():
        y=labels(ps[name])
        changed=y!=donor
        assert sum(changed)==d['changed']
        mask=np.ones(256,bool)
        r=d['rows']
        for k,v in r.items():
            assert v[:8]==r['full'][:8]
            assert len(v)==len(dict(v))<=32
            for x,t in v:
                assert y[x]==(t^(name=='invert'))
                mask[x]=False
        assert mask.sum()==d['den']
        body=json.loads(d['body'])
        ids=np.array([path(x,body) for x in range(256)])
        for key,a in d['scores'].items():
            n=int(key[-2:])
            arm=key[:-2]
            v=r.get(arm,r['full'])[:n]
            obs=list(dict(v))
            pred=labels([x for x,t in v if y[x]])
            assert not np.any(pred&~y)
            if arm=='full' and n==16:
                forbidden=np.zeros(256,bool)
                for x in obs:
                    if not y[x]:forbidden|=(np.arange(256)&x)==np.arange(256)
                assert len(set(ids[forbidden]))==len(set(ids[pred]))==1
                assert len(set(ids))==2+int(sum(~(forbidden|pred)))
            if arm=='cut' and d['patch']:
                row,bit,last=d['patch']
                assert body[-1][row][bit]==last
                pred[[x for x in range(256) if x%2==bit and path(x,body[:-1])==row]]=False
            error=y!=pred
            assert [int(error.sum()),int(error[mask].sum()),int(changed[obs].sum()),int(error[obs].sum())]==a
            if arm!='cut':
                assert not a[-1]
    assert len({tuple(x for x,t in j['rows']['blind']) for j in h['jobs'].values()})==1

def report(hist):
    indices=np.random.default_rng(1228).integers(len(hist),size=(20000,len(hist)))
    def ci(x):
        return [round(float(k)*100,5) for k in [x.mean(),*np.quantile(x[indices].mean(1),[.025,.975])]]
    result={}
    for name in [*hist[0]['jobs'],'primary']:
        names=['chain','weave','bypass'] if name=='primary' else [name]
        groups=[[h['jobs'][k] for k in names] for h in hist]
        jobs=sum(groups,[])
        keys=jobs[0]['scores'].keys()
        total=sum(d['changed'] for d in jobs)
        acc={k:np.array([1.-np.mean([d['scores'][k][0]/256 for d in g]) for g in groups]) for k in keys}
        result[name]=dict(n=len(jobs),changed=total,
          purchased={k:sum(d['scores'][k][2] for d in jobs) for k in keys},
          unseen_correct={k:sum(d['changed']-d['scores'][k][2]-d['scores'][k][0] for d in jobs) for k in keys if not k.startswith('cut') and name!='move'},
          errors={k:sum(d['scores'][k][0] for d in jobs) for k in keys},
          exact={k:sum(d['scores'][k][0]==0 for d in jobs) for k in keys},
          accuracy={k:ci(a)[0] for k,a in acc.items()},
          gap={k:ci(acc['full'+k[-2:]]-a) for k,a in acc.items()},
          common={k:round(float(100*np.mean([1.-d['scores'][k][1]/d['den'] for d in jobs])),5) for k in keys},
          mean_cost={k:np.mean([len(d['rows'][k]) for d in jobs]) for k in jobs[0]['rows']})
    alljobs=[d for h in hist for d in h['jobs'].values()]
    result['total']=dict(vm=sum(d['vm'] for d in alljobs),donor=sum(len(h['donor']) for h in hist),
                         witnesses=sum(bool(d['witnesses']) for d in alljobs),
                         calls=sum(len(d['rows']['full']) for d in alljobs))
    return result

if __name__=='__main__':
    assert certificate_counts()=={(1,1,1):20,(1,1,2):54,(1,2,2):22}
    hist=[]
    for k in range(89501,89533):
        h=json.loads((Path(sys.argv[1])/f'{k}.json').read_text())
        assert h['seed']==k
        verify(h)
        hist.append(h)
    print(json.dumps(report(hist),indent=2,sort_keys=True))
