"""Reconstruct the bills and grade by direct set operations, without graph execution."""
from pathlib import Path
from random import Random
import json,sys
import numpy as np
from .graph import check
from .filter_host import KINDS,device,charset
from .filter_editor import proposals
from .filter_panel import MODES

def true_sets(base,answer):
    y=answer(base)
    return [tuple(x for x in range(8) if answer(base[:i]+(x,)+base[i+1:])==y)
            for i in range(len(base))]

def masks(g,group,base):
    return [tuple(range(8)) if v==0 else (i,) if v==2 else tuple(j for j,e in enumerate(group[i]) if e)
            for i,v in zip(base,g)]

def label(sets,w):
    return int(all(c in allowed for c,allowed in zip(w,sets)))

def exact(sets,head,truth,y):
    # Both true classes occur. Both product sets contain the anchor.
    return int(sets==truth and head==[1-y,y])

def audit(s,t):
    group=s['model']['group']
    seed=s['seed']*101+t['j']
    base,ask,tests=device(charset(s['seed']),seed,t['k'])
    check(list(base)==t['base'])
    offers=[base]+proposals(Random(seed+9133267),base,np.array(group,bool),80)
    files=tests(s['ntest'],offers)
    truth=true_sets(base,ask)
    y=ask(base)
    target=list(map(ask,files))
    check(not set(files)&set(offers))
    result={'unique':t['unique'],'subset':int(all(x in (tuple(range(8)),(v,),tuple(j for j,f in enumerate(group[v]) if f)) for v,x in zip(base,truth)))}
    for a in MODES:
        q=t['traces'][a]
        check(q['paid'][:8]==list(range(8)))
        check(q['paid'][8:16]==[e[0] for e in q['events']])
        check(len(q['paid'])==len(set(q['paid']))==32)
        check(q['replies']==[ask(offers[j]) for j in q['paid']])
        result['cpu_'+a]=q['cpu']
        result['different_'+a]=int(t['traces']['learn']['paid'][:16]!=q['paid'][:16])
        if a in ('learn','field','split','random'):
            result['unique_before16_'+a]=int(any(e[3]==1 for e in q['events']))
    for n,arms in t['rows'].items():
        for a,u in arms.items():
            if a in MODES or a in ('restore','cut'):
                check(u['g']==t['rows']['16'][a]['g'])
            g=u['g']
            rule=masks(g,group,base)
            q=t['traces'][a if a in MODES else 'learn']
            votes=[[0,0],[0,0]]
            for j,b in zip(q['paid'][:int(n)],q['replies']):
                votes[label(rule,offers[j])][b]+=1
            h=[int(v>u) for u,v in votes]
            check(h==u['head'])
            hit=[h[label(rule,w)]==z for w,z in zip(files,target)]
            check(sum(hit)==u['correct'] and sum(hit[:s['ntest']])==u['pos'])
            result[a+n]=sum(hit)/len(files)
            result['exact_'+a+n]=exact(rule,h,truth,y)
            result['delta_'+a+n]=(arms['learn']['correct']-sum(hit))/len(files)
        check(arms['restore']==arms['learn'])
        result['cpu_cold'+n]=t['traces']['learn']['cold_cpu'+n]
    return result

def summarize(hist,seed):
    draws=np.random.default_rng(seed).integers(len(hist),size=(20000,len(hist)))
    def stats(x):
        x=np.array(x)
        return [round(float(y),8) for y in (x.mean(),*np.quantile(x[draws].mean(1),[.025,.975]),x.min())]
    def table(keys):
        groups=[[x for k,x in rows if k in keys] for rows in hist]
        check(all(len(g)==len(groups[0]) for g in groups))
        return {a:stats([np.mean([x[a] for x in g]) for g in groups]) for a in groups[0][0]}
    return {k:table(KINDS[:3] if k=='primary' else [k]) for k in ('primary',*KINDS)}

def read(root):
    groups=[]
    totals=dict(parent=0.,child=0.,elapsed=0.)
    training=queries=unique=0
    for i in range(89501,89517):
        s=json.loads((Path(root)/f'{i}.json').read_text())
        check(i==s['seed'] and [(r['j'],r['k']) for r in s['records']]==[(j,k) for j in range(2) for k in KINDS])
        training+=s['model']['cpu']
        queries+=s['model']['calls']
        unique+=sum(t['unique'] for t in s['records'])
        groups.append([(t['k'],audit(s,t)) for t in s['records']])
        for k in totals:
            totals[k]+=s[k]
    tab=summarize(groups,895)
    def beats(controls):
        return all(tab['primary']['delta_'+a+n][1]>0 for a in controls for n in ('16','32'))
    return dict(cost=totals,training=training,training_calls=queries,programs=unique,investigation=beats(('split','field','blind','batch')),
                representation=beats(('library','literal','cut','restart')),by_case=tab)

if __name__=='__main__':
    print(json.dumps(read(sys.argv[1]),separators=(',',':')))
