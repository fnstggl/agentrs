"""Secondary calculation from signed impulse recurrence and adjacent-event sums."""
from pathlib import Path
import json,sys
import numpy as np
from .propagation_read import predict
from .contrast_host import KINDS,make
from .propagation_host import goals
from .graph import check
from .contrast import deploy,cut

def audit(t,seed):
    out={}
    ask=make(seed,t['kind'])
    tests=goals(seed)
    truth=list(map(ask,tests))
    rr={}
    for name,v in t['rows'].items():
        r=[(tuple(w),y) for w,y in v]
        rr[name]=r
        check(len(r)==len(set(x for x,y in r))==32)
        check(all(ask(x)==y for x,y in r))
        for n in (16,32):
            out[name+'_moves'+str(n)]=sum(len(x) for x,y in r[:n])
    check(rr['live'][:8]==rr['blind'][:8]==rr['pulses'][:8])
    check([v['word'] for v in t['trace']]==[x for x,y in t['rows']['live'][8:16]])
    out['different']=int(rr['live'][:16]!=rr['blind'][:16])
    out['unique']=t['unique']
    out['active_cpu']=t['live_cpu']
    out['blind_cpu']=t['blind_cpu']
    frozen={}
    for n in ('16','32'):
        z=t['jobs'][n]['scores']
        out['cold_cpu'+n]=t['jobs'][n]['cold_cpu']
        for name,q in z.items():
            a,state=z['live' if name in ('restore','sever') else name]['g']
            h=z['live' if name in ('restore','sever') else name]['h']
            if name!='restart':
                check(frozen.setdefault(name,(a,state))==(a,state))
            expected=predict(a,h[:3*len(a)],tests)
            if state and name!='sever':
                code=[0]+state
                tariff=[0]+h[-3:]
                expected=[v+sum(code[i]*tariff[j] for i,j in zip(x,x[1:])) for v,x in zip(expected,tests)]
            check(sum(x==y for x,y in zip(truth,expected))==q['correct'])
            check(sum(abs(x-y) for x,y in zip(truth,expected))==q['error'])
            out[name+n]=q['correct']/96
            out[name+'_exact'+n]=int(q['correct']==96)
            out['diff_'+name+n]=(z['live']['correct']-q['correct'])/96
        p,head=deploy(z['live']['g'],rr['live'][:int(n)])
        check(head==z['live']['h'])
        alt=cut(p)
        changed=sum(op!=new for op,new in zip(p.ops,alt.ops,strict=True))
        check(changed==int(bool(z['live']['g'][1])))
        out['cut_edges'+n]=changed
        check(z['live']['correct']==z['restore']['correct'])
        # Check graph byte stability after blanking only output coefficients.
        obj=json.loads(p.dump())
        y=obj['out']
        while obj['nodes'][y][0]=='combine':
            _,y,b=obj['nodes'][y]
            check(obj['nodes'][b][0]=='affine')
            obj['nodes'][b][2]=0
        check(frozen.setdefault('compiled',obj)==obj)
    return out

def read(folder):
    groups={k:[] for k in KINDS}
    totals=dict(parent_cpu=0,child_cpu=0,seconds=0)
    for s in range(89401,89417):
        doc=json.loads((Path(folder)/f'{s}.json').read_text())
        check(s==doc['seed'])
        for key in totals:
            totals[key]+=doc[key]
        records=doc['records']
        check([t['kind'] for t in records]==list(KINDS))
        for t in records:
            groups[t['kind']].append(audit(t,s))
    draws=np.random.default_rng(894).integers(16,size=(20000,16))
    def stats(x):
        x=np.array(x)
        return [round(float(v),8) for v in (x.mean(),*np.quantile(x[draws].mean(1),[.025,.975]),x.min())]
    tab={k:{j:stats([p[j] for p in g]) for j in g[0]} for k,g in groups.items()}
    def ok(k,arm,n):
        return tab[k]['diff_'+arm+n][1]>0
    endpoints=('16','32')
    recovery=all(ok(k,arm,n) for k in KINDS[:4] for arm in ('pulses','no_context','sever') for n in endpoints)
    stable=all(tab[k]['diff_pulses'+n][1]>-.02 for k in KINDS[4:10] for n in endpoints)
    better=all(ok(k,'restart',n) for k in KINDS[:4] for n in endpoints)
    return dict(costs=totals,recovery=recovery,stable=stable,beats_cold=better,by_case=tab)

if __name__=='__main__':
    print(json.dumps(read(sys.argv[1]),separators=(',',':')))
