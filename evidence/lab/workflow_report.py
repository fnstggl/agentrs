"""Aggregate all arms, including failures. Run after workflow_audit and workflow_verify."""
from collections import Counter
from pathlib import Path
import sys,json
import numpy as np
from .context_report import summary,read
from .decide import structural
from .workflow_study import KINDS

def report(folder):
    if not __debug__:raise RuntimeError("enable assertions")
    groups={k:[] for k in KINDS}
    setup=[]
    for h in range(8):
        source=read(folder/f'wf{h}.jsonl',41)
        verify=read(folder/f'verified{h}.jsonl',40)
        forks=read(folder/f'audit{h}.jsonl',40)
        setup.append(source[0])
        assert setup[-1]['history']==h
        for i,(r,v,p) in enumerate(zip(source[1:],verify,forks,strict=True)):
            k=KINDS[i%5]
            assert all(q['kind']==k and q['seed']==52000000+100*h+i//5 for q in (r,v,p))
            if k=='loop':
                first=r
            if k in ('branch','foreign','keep'):
                assert r['data'][:8]==first['data'][:8]
                def prior(z):
                    return {a:v for a,v in z['events'][0].items() if a not in ('after','size')}
                assert prior(r)==prior(first)
            s=v['scores']|p['scores']
            assert s['fresh']==s['live']==s['restored']
            groups[k].append((r,s,r['bills']|p['bills']))
    res={'practice':setup,'cases':320,'paired_history_draws':20000,'seed':152,'groups':{}}
    for k,rows in groups.items():
        rs,samples,bills=zip(*rows)
        scores=summary(samples)
        work={a:dict(sum((Counter(z[a]) for z in bills),Counter())) for a in bills[0]}
        res['groups'][k]=dict(scores=scores,work=work,
            trial_cpu_ns=sum(r['cpu_ns'] for r in rs),
            cuts=sum(r['edge'] is not None for r in rs),
            states=Counter(len(r['graphs']['live']) for r in rs),
            reopened=sum(bool(r['bills']['live'].get('reopen')) for r in rs),
            rescues=sum(bool(r['bills']['live'].get('rescue')) for r in rs),
            wrong_but_fit=sum(q['live']['16'][2]==0 and not q['live']['16'][1] for q in samples),
            different_cut_purchases=sum(r['data'][8:16]!=r['other']['buyer_cut']['extra'] for r in rs))
    def lower(k,a,n):
        return res['groups'][k]['scores'][a][n]['live_minus']['ci'][0]
    points=('16','32')
    harm=[-lower(k,'source',n) for k in ('keep','relabel') for n in points]
    verdict={}
    for k in ('loop','branch','foreign'):
        q=res['groups'][k]['scores']
        restart=[min(lower(k,a,n) for a in ('fresh','wide','merge','constraint','random_graph','source')) for n in points]
        late=min(lower(k,a,'32') for a in ('fresh32','wide32','constraint32'))
        edge=all(lower(k,'cut',n)>0 and q['cut'][n]['accuracy']<=q['library'][n]['accuracy'] for n in points)
        gate=structural(restart,[lower(k,'library',n) for n in points],harm,edge)
        verdict[k]=dict(restart_lower=restart,late_lower=late,edge=edge,
            beats_marginals=lower(k,'independent','16')>0,
            beats_uniform=lower(k,'uniform','16')>0,
            acquisition=min(lower(k,a,'16') for a in ('buyer_cut','buyer_random'))>0,
            last_evidence=min(lower(k,a,n) for n in points for a in ('freeze12','repeat'))>0,
            gate=gate and late>0)
    res.update(harm_upper=harm,verdict=verdict,g2=all(z['gate'] for z in verdict.values()))
    return res
if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),indent=1,allow_nan=False))
