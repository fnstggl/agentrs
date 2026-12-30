"""Independent target, counts, deployment, cut and score reconstruction.
Imports original graph validator and the compiler under test. No learner calls.
"""
import hashlib
from pathlib import Path
import random
import json
import numpy as np
from collections import defaultdict
from lab.graph import Program, check
from lab.cofactors import compile_vm
from lab.decide import structural

HERE=Path(__file__).resolve().parent
N=4096
KINDS='parity exchange majority dual keep relabel'.split()

def oracle(seed,k):
    # A Boolean implementation independent of SQL string construction.
    g,a,b,c,d,e,f=random.Random(seed).sample(range(1,12),7)
    def rule(x):
        bit=lambda col:x>>col&1
        if k in ('keep','relabel'):return bit(0)^int(k=='relabel')
        i,j,m,n=map(bit,(0,a,c,f) if bit(g) else (d,e,b,f))
        if k=='parity':return (i^j)|(m^n)
        if k=='exchange':return ((i|j)^(m&n)) if bit(g) else ((i&j)^(m|n))
        if k=='majority':return int(i+j+m>1)^n
        if k=='dual':return (i|j)&(m|n)
        raise KeyError(k)
    return list(map(rule,range(N)))

def records(s,n):
    r=random.Random(s)
    return [r.sample(range(4096),31) for _ in range(n)]

def recover(row):
    s=row['seed']
    x=records(s+533000,8)
    for i,e in enumerate(row['events']):
        j=e['choice']
        check(len(e['scores'])==24 and j==e['scores'].index(max(e['scores'])))
        p=e['pre']
        check(len(p)**2-sum(p.count(u)**2 for u in set(p))==e['scores'][j])
        x.append(records(s+589000+107*i,24)[j])
    x.extend(records(s+623000,16))
    check(len(x)==32 and all(len(set(q))==31 for q in x))
    return x

def audit(row):
    seed,k=row['seed'],row['kind']
    target=oracle(seed,k)
    X=recover(row)
    ans=[sum(target[i] for i in q) for q in X]
    check(row['Y']==ans)
    unseen=set(range(N)).difference(*X)
    check(len(unseen)==row['test'])
    result={}
    basis={}
    codes={}
    for n in (16,32):
        for name,rec in row['arms'][str(n)].items():
            m=row['pooled32'] if name=='pooled32' else row['models'][name]
            b=compile_vm(m,name=='cut',[8,14],row['ops'])
            check(hashlib.sha256(b.encode()).hexdigest()==rec['graph'])
            if b not in basis:
                basis[b]=Program.load(b).run(list(range(N)))
            if name in codes:check(codes[name]==b)
            codes[name]=b
            z=basis[b]
            if name!='cut':
                g,a,u,c,v=m
                def calc(i):
                    cols,t=(c,v) if i&(1<<g) else (a,u)
                    ix=sum(2**j for j,col in enumerate(cols) if i&(1<<col))
                    return (t//(2**ix))%2
                check(list(map(calc,range(N)))==z)
            totals=[sum(z[i] for i in q) for q in X[:n]]
            h=[2,1,0,3]
            costs=[sum((v-a)**2 for v,a in zip(values,ans)) for values in
                   (totals,[31-t for t in totals],[0]*n,[31]*n)]
            check(rec['head']==h[costs.index(min(costs))] and rec['error']==min(costs))
            ok=[int(target[i]==((rec['head']>>z[i])&1)) for i in range(N)]
            check(rec['total']==sum(ok) and rec['test']==sum(ok[i] for i in unseen))
            result[n,name]=rec['test']/len(unseen)
    live,cut=map(lambda name:json.loads(codes[name]),('live','cut'))
    check(live['initial']==cut['initial'] and live['out']==cut['out'])
    check(len(live['nodes'])==len(cut['nodes']))
    changed=[(a,b) for a,b in zip(live['nodes'],cut['nodes']) if a!=b]
    check(len(changed)==1 and sum(u!=v for u,v in zip(*changed[0]))==1)
    check(codes['live']==codes['restored']==codes['cold'])
    # Decode the gates actually in the emitted graph.
    decoded=sorted(set(sum(v<<j for j,v in enumerate(t[2])) for t in live['nodes'] if t[0]=='gather' and len(t[2])==4))
    check(decoded==row['acquired'])
    return result,len(basis),changed[0][0][0]

def report(path):
    data=defaultdict(list)
    attempts=defaultdict(list)
    distinct=0
    wall=0.
    for seed in range(192860,192868):
        seen=[8,14]
        for kind in KINDS:
            row=json.loads((path/f'{seed}_{kind}.json').read_text())
            check(row['seed']==seed+10000*(kind=='exchange') and row['kind']==kind)
            check(row['ops']==(seen if kind=='exchange' else [8,14]))
            res,b,edge=audit(row)
            if kind=='parity':seen=sorted(set(seen+row['acquired']))
            row['edge']=edge
            distinct+=b
            wall+=row['wall']
            data[kind].append(res)
            attempts[kind].append(row)
    idx=np.random.default_rng(152).integers(8,size=(20000,8))
    def interval(v):
        return [round(float(q),7) for q in [np.mean(v),*np.quantile(v[idx].mean(1),[.025,.975])]]
    def v(k,n,a):
        return np.array([x[n,a] for x in data[k]])
    out={'unique_graphs_within_tasks':distinct,'wall':wall,'vm_deployments':48*15}
    for k in KINDS:
        rows=attempts[k]
        out[k]=dict(exact=[sum(r['arms'][str(n)]['live']['total']==N for r in rows) for n in (16,32)],
            coverage=[sum(r['n'][i]>0 for r in rows) for i in range(3)],
            operand_cut=sum(r['edge']=='combine' for r in rows),
            acquired=[r['acquired'] for r in rows],expanded=sum(r['expanded'] for r in rows),
            average_cpu=np.mean([r['cpu'] for r in rows],axis=0).round(5).tolist(),
            changed_questions=sum(e['choice']!=0 for r in rows for e in r['events']),
            extra16_changed=sum(r['arms']['16']['live']['head']!=r['arms']['32']['live']['head'] for r in rows))
        for n in (16,32):
            arms=rows[0]['arms'][str(n)]
            out[k][n]=dict(mean={a:round(v(k,n,a).mean(),7) for a in arms},
                        paired={a:interval(v(k,n,'live')-v(k,n,a)) for a in arms if a!='live'})
    harm=[interval(v(k,n,'cold')-v(k,n,'live'))[2] for k in KINDS[-2:] for n in (16,32)]
    out['control_harm_upper']=harm
    for k in KINDS[:3]:
        e=lambda n,a:out[k][n]['paired'][a]
        edge=all(e(n,'cut')[1]>0 and v(k,n,'cut').mean()<=v(k,n,'old').mean() for n in (16,32))
        out[k]['edge']=bool(edge)
        out[k]['gate']=structural([min(e(n,'cold')[1],e(n,'pooled32')[1]) if n==32 else e(n,'cold')[1] for n in (16,32)],
                                  [min(e(n,'old')[1],e(n,'broad')[1]) for n in (16,32)],harm,bool(edge))
    return out

if __name__=='__main__':
    print(json.dumps(report(HERE/'fresh'),indent=1))
