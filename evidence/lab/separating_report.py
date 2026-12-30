"""Regrade the entire public record and check intervention effects, no substitutions."""
import json,sys
import numpy as np
from pathlib import Path
from .separating_study import ARMS,KINDS,train,run_arm,fork,calibrate,session
from .workflow_verify import device,catalog,count,digest,apply,trace
from .context_report import read
from .stream_session import randoms

def verify(row,h,prior,replay):
    seed,k,d=row['seed'],row['kind'],row['shared']
    b,target,w=device(seed,k,catalog(h)[int(k=='foreign')])
    assert len(d)==14 and [tuple(x) for x,y in d[:8]]==w
    assert [tuple(x) for x,y in row['late']]==randoms(f'wf-late/{seed}',16,12)
    base=calibrate(b,d[:8])
    scores={}
    if replay:
        pool=fork(base,d,prior)
        assert digest(pool)==row['snapshot']
    def recorded(data):
        it=iter(data)
        def reply(word):
            x,y=next(it)
            assert list(word)==x
            return y
        return reply
    if replay:
        original=row['arms']['original']
        check=session(b,d[:8],recorded(d[8:]+original['extra']),prior,seed)
        assert digest(check['events'])==digest(row['initial']+original['events'])
        assert check['graph']==original['graph']
    for arm in ARMS:
        z=row['arms'][arm]
        rows=d+z['extra']+row['late']
        assert [len(x) for x,y in rows]==[6]*8+[10]*8+[12]*16
        assert all(trace(target,x)==y for x,y in rows)
        ev=z['events']
        assert len(ev)==2 and ev[0]['before']==row['snapshot'] and ev[1]['before']==ev[0]['after']
        for i,e in enumerate(ev,14):
            assert e['prior']==digest(rows[:i]) and e['word']==rows[i][0]
        if replay:
            events,(g,_,bill)=run_arm(base,d,pool,prior,seed,arm,recorded(z['extra']))
            assert digest(events)==digest(ev) and g==z['graph']
            assert {k:v for k,v in bill.items() if k!='cpu_ns'}=={k:v for k,v in z['cost'].items() if k!='cpu_ns'}
        def measure(a,g,ns=(16,32)):
            scores[a]={str(n):count(g,rows[:n],target) for n in ns}
        measure(arm,z['graph'])
        measure(arm+'_batch',z['batch'])
        if arm=='rivals':
            m=b
            for token in z['tokens']:m=apply(m,token)
            assert m['graph']==z['graph']
            cut=[r[:] for r in m['graph']]
            if z['edge']:
                i,a,v,u=z['edge']
                assert cut[i][a]==v and b['graph'][i][a]==u
                cut[i][a]=u
            measure('edge_cut',cut)
            for a in ('fresh32','constraint32'):measure(a,z[a][0],(32,))
    assert scores==row['scores']

def report(root,replay=False):
    groups={k:[] for k in KINDS}
    for h in range(10,18):
        header,*records=read(root/f'sep{h}.jsonl',41)
        priors,info=train(h)
        assert header['counts']==info['counts'] and header['history']==h
        for i,r in enumerate(records):
            assert r['seed']==53000000+100*h+i//5 and r['kind']==KINDS[i%5]
            verify(r,h,priors['joint'],replay)
            groups[r['kind']].append(r)
    ix=np.random.default_rng(152).integers(8,size=(20000,8))
    out={}
    for k,rows in groups.items():
        table={}
        for a,points in rows[0]['scores'].items():
            table[a]={}
            for n in points:
                x=np.array([r['scores'][a][n] for r in rows])
                ref='rivals_batch' if a.endswith('_batch') else 'rivals'
                y=np.array([r['scores'][ref][n] for r in rows])
                d=(y-x)[:,:2].reshape(8,8,2).mean(1)
                lo,hi=np.quantile(d[ix].mean(1),[.025,.975],axis=0)
                table[a][n]=dict(accuracy=x[:,0].mean(),exact=int(x[:,1].sum()),fits=int(sum(x[:,2]==0)),
                                 delta=d.mean(0).tolist(),lower=lo.tolist(),upper=hi.tolist())
        fields={}
        for a in ARMS:
            z=[r['arms'][a] for r in rows]
            fields[a]=dict(ambiguous=sum(bool(v.get('ambiguity')) for v in z),
                           changed=sum(r['arms']['original']['extra']!=v['extra'] for r,v in zip(rows,z)),
                           rivals=sum(v['cost'].get('rivals',0) for v in z),
                           validated=sum(v['cost'].get('validated',0) for v in z),
                           cpu_ms_per_fork=sum(v['cost']['cpu_ns'] for v in z)/64e6,
                           batch_ms=sum(v['batch_cost']['cpu_ns'] for v in z)/64e6)
        out[k]=dict(scores=table,details=fields)
    controls=['original','coverage','cut']
    passed=all(min(out['branch']['scores'][a]['16']['lower'])>0 for a in controls)
    passed &= all(out[k]['scores'][a]['16']['delta'][0]>=-.02 for k in ('loop','foreign') for a in controls)
    return dict(groups=out,mechanism_pass=passed,units=['accuracy','exact_fraction'],histories=8)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    print(json.dumps(report(Path(sys.argv[1]),'--replay' in sys.argv),indent=1,allow_nan=False))
