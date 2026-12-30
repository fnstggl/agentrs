"""Predeclared comparisons and separate post-hoc support diagnostics."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from .regrade import load
from lab.decide import structural

def key(r):return (r['seed'],r['kind'])
def compare(rows,seed=810222):
    rng=np.random.default_rng(seed)
    boot=rng.integers(0,8,(20000,8))
    kinds=('keep','reverse','reroute','mixed','double','join','delay','nested')
    assert len(set(key(r) for r in rows))==len(rows)==128
    def data(kinds):
        group=[r for r in rows if r['kind'] in kinds]
        assert [r['seed']//100 for r in group]==sorted([r['seed']//100 for r in group])
        def read(f):return np.array([f(r) for r in group]).reshape(8,-1).mean(1)
        return read
    def ci(x):
        a,b=np.percentile(x[boot].mean(1),[2.5,97.5])
        return [float(x.mean()),float(a),float(b)]
    def outcome(k):
        read=data(k)
        def stats(n):
            names=list(rows[0][n])
            def acc(name):return read(lambda r:r[n][name]['correct']/1024)
            return {a:dict(score=float(acc(a).mean()),diff=ci(acc('live')-acc(a)),
                           identical=float(read(lambda r:r[n][a]['output']==r[n]['live']['output']).mean()))
                    for a in names}
        return {'16':stats('16'),'32':stats('32'),
                'later':ci(read(lambda r:(r['32']['live']['correct']-r['16']['live']['correct'])/1024)),
                'changed':float(read(lambda r:r['changed']).mean()),
                'active':{a:float(read(lambda r:r['buy'][a]['active']).mean()) for a in ('live','blind','sever')}}
    Q={k:outcome([k]) for k in kinds}
    Q['primary']=outcome(kinds[-3:])
    rest=[];frozen=[];harm=[]
    for n in ('16','32'):
        a=['restart','ordinary','full','no_growth','blind','sever']
        f=['four','five']
        if n=='32':
            a+=['restart_lock','ordinary_lock','full_lock']
            f+=['five_lock']
        rest.append(min(Q[k][n][arm]['diff'][1] for arm in a for k in kinds[-3:]))
        frozen.append(min(Q[k][n][arm]['diff'][1] for arm in f for k in kinds[-3:]))
        harm.extend(max(-Q[k][n][arm]['diff'][1] for arm in a+f) for k in kinds[:2])
    by=[Q[k] for k in kinds[-3:]]
    # A generic clamp is not evidence of loss of a benefit over every control.
    edge=all(v['changed']==1 and all(v[n]['cut']['diff'][1]>0 and v[n]['restore']['identical']==1
                                    for n in ('16','32')) for v in by)
    gate=dict(restart_lowers=rest,library_lowers=frozen,harm_uppers=harm,all_changed_and_cut=edge,
              distinct_necessary=structural(rest,frozen,harm,edge),
              chronological_lower=[0,0],strict=structural([0,0],frozen,harm,edge))
    return Q,gate

def bill(records,heads):
    def total(f):return sum(f(r) for r in records)
    c=dict(process_seconds=total(lambda r:r['total']),peak_kib=max(r['rss_kib'] for r in records),
           training_seconds=sum(h['cpu'] for h in heads),
           shared_results=len(records),search={},refit_process_seconds=sum(total(lambda r:r['cost']['refit'+n]) for n in ('16','32')))
    for a in ('live','blind','sever','restart16','restart32','ordinary16','ordinary32','no_growth16','no_growth32','full16','full32'):
        w=Counter()
        for r in records:
            sec,b=r['cost'][a]
            w['seconds']+=sec
            if a.startswith('full'):
                w['trees']+=b[-1][0];w['rows']+=b[-1][1];w['inconsistent']+=b[-1][0]-b[-1][2]
            else:w.update(b)
        c['search'][a]=dict(w)
    return c

def diagnostics(rows,logs,repair):
    R={key(r):r for r in rows}
    assert len(logs)==len(R) and set(key(r) for r in logs)==set(R)
    assert len(repair)==80 and {key(r) for r in repair}=={k for k in R if k[1] in ('keep','reverse','join','delay','nested')}
    primary=['join','delay','nested']
    out={}
    for k in ['keep','reverse',*primary,'primary','later_histories','pilot']:
        sel=lambda r: r['kind']==k if k not in ['primary','later_histories','pilot'] else (r['kind'] in primary and (k=='primary' or (r['seed']//100==7110)==(k=='pilot')))
        q=[r for r in logs if sel(r)]
        g=[r for r in repair if sel(r)]
        a=out[k]=dict(n=len(q),covered=sum(bool(r['covered']) for r in q),prefix_covered=sum(r['first']==8 for r in q),
                      exact=sum(r['exact'] for r in q),perfect=sum(bool(r['perfect']) for r in q),
                      repeated=sum(r['repeated'] for r in q),outside=sum(r['miss'] for r in q),
                      unanimous=sum(r['unanimous'] for r in q),repairs=Counter(r['via'] for r in g))
        for n in ['16','32']:
            a[n]=dict(live=sum(R[key(r)][n]['live']['correct'] for r in g)/(1024*len(g)),
                      repaired=sum(r[n]['correct'] for r in g)/(1024*len(g)),
                      cut=sum(r[n]['cut'] for r in g)/(1024*len(g)),
                      exact=sum(r[n]['all']==4096 for r in g))
    out['replayed']=sum(r['checked'] for r in logs)
    out['solver_seconds']=sum(r['cpu'] for r in repair)
    return out
if __name__=='__main__':
    rows=[];heads=[]
    for h in range(7110,7118):
        head,*r=load(f'timing/{h}.xz.b64')
        assert h==head['history']
        heads.append(head);rows.extend(r)
    Q,gate=compare(rows)
    D=diagnostics(rows,load('timing/first_replay.jsonl')+load('timing/repeats.jsonl'),load('timing/repair.jsonl'))
    print(json.dumps(dict(gate=gate,diagnostics=D,work=bill(rows,heads),comparisons=Q),indent=1))
