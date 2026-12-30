"""Independent reader. Compute from the host and raw purchases without the VM."""
from collections import Counter
from random import Random
import sys,json
from pathlib import Path
import numpy as np
from .filter_follow import ALL,world
from .filter_read import true_sets,masks
from .filter_editor import proposals
from .graph import check

def audit(h,group,t):
    j,k=t['j'],t['k']
    base,ask,tests=world(h,j,k)
    offers=[base]+proposals(Random(h*101+j+9133267),base,np.array(group,bool),80)
    rows=[(tuple(w),a) for w,a in t['rows']]
    other=rows[:16]+[(tuple(w),a) for w,a in t['passive']]
    check(list(base)==t['base'])
    check([w for w,y in rows[:16]]==offers[:8]+[offers[e[0]] for e in t['trace']])
    check([w for w,y in other[16:]]==[w for w in offers[8:] if w not in dict(rows[:16])][:16])
    for ds in (rows,other):
        check(len(ds)==len(dict(ds))==32 and all(ask(w)==y for w,y in ds))
    files=tests(32,offers+[w for w,y in rows[16:]])
    check(len(set(files))==64 and not set(files).intersection(dict(rows).keys()|dict(other).keys()))
    labels=list(map(ask,files))
    truth=true_sets(base,ask)
    y=ask(base)
    initial=masks(t['g'],group,base)
    missing={1+8*i+c for i,(a,b) in enumerate(zip(truth,initial)) for c in set(a)-set(b)}
    out=dict(unique=t['unique'],missing=len(missing),reserved=len(missing.intersection(t['slots'])),
             extra=sum(len(set(b)-set(a)) for a,b in zip(truth,initial)))
    for n,arms in t['arms'].items():
        for name,u in arms.items():
            ds=(other if name=='passive' else rows)[:16 if name=='replay' else int(n)]
            rule=masks(u.get('g',t['g']),group,base)
            def diff(w):
                return [8*i+c+1 for i,c in enumerate(w) if c not in rule[i]]
            votes=Counter()
            for w,a in ds:
                ids=diff(w)
                if len(ids)==1:
                    votes[ids[0]]+=1 if a==y else -1
            pos=sorted([i for i,v in votes.items() if v>0],key=lambda i:(-votes[i],i))
            if name=='live':
                out['seen'+n]=len(missing.intersection(pos))
            if name=='four':
                expect=[int(i in pos) for i in t['slots']]
                accepted=set(t['slots']).intersection(pos)
            elif name=='lookup':
                expect=[int(i in pos) for i in range(57)]
                accepted=set(pos)
            elif name=='poly':
                expect=[int(x) for x in np.pad(np.atleast_1d(np.poly(pos[:2])),(2-min(2,len(pos)),0))]
                accepted=set(pos[:2])
            else:
                expect=(pos+[-1]*2)[:2]
                accepted=set() if name=='cut' else set(pos[:2])
            check([y,*expect]==u['head'])
            single=name in ('four','lookup','two','poly')
            def predict(w):
                ids=diff(w)
                return y if set(ids)<=accepted and (not single or len(ids)<=1) else 1-y
            hits=sum(predict(w)==a for w,a in zip(files,labels))
            check(hits==u['correct'])
            out[name+n]=hits/64
            for stat in ('bytes','ops','cells'):
                if n=='32':
                    out[name+'_'+stat]=u[stat]
            if not single:
                effective=[tuple(c for c in range(8) if c in row or 8*i+1+c in accepted)
                           for i,row in enumerate(rule)]
                out['exact_'+name+n]=int(effective==truth)
        check(arms['live']==arms['restore'] and arms['live']['correct']==arms['simple']['correct'])
        if n=='16':
            check(arms['live']['correct']==arms['restart']['correct'])
        for name in arms:
            out['vs_'+name+n]=out['live'+n]-out[name+n]
    return out

def read(folder,start=89601,n=16):
    rng=np.random.default_rng(896)
    draws=rng.integers(n,size=(20000,n))
    costs=Counter()
    hist=[]
    for h in range(start,start+n):
        r=json.loads((Path(folder)/f'{h}.json').read_text())
        check(r['seed']==h and [(row['j'],row['k']) for row in r['records']]==[(j,k) for j in range(2) for k in ALL])
        for col in ('parent','child','elapsed'):
            costs[col]+=r[col]
        for col in ('peak_parent','peak_child'):
            costs[col]=max(costs[col],r[col])
        costs['practice']+=r['model']['cpu']
        costs['practice_calls']+=r['model']['calls']
        costs['distinct_within_jobs']+=sum(t['unique'] for t in r['records'])
        hist.append([(t['k'],audit(h,r['model']['group'],t)) for t in r['records']])
    def table(k):
        x=[[row for z,row in rows if z==k] for rows in hist]
        out={}
        for key in x[0][0]:
            vals=np.array([[row[key] for row in g] for g in x])
            v=vals.mean(1)
            if key.endswith(('ops','bytes','cells')) or key in ('missing','reserved','extra','seen16','seen32','unique'):
                out[key]=float(v.mean())
            else:
                out[key]=[round(float(a),8) for a in (v.mean(),*np.quantile(v[draws].mean(1),[.025,.975]),v.min())]
        return out
    cases={k:table(k) for k in ALL}
    mech=all(cases['exception']['vs_'+a+'32'][1]>0 for a in ('passive','four','cut'))
    gate=all(cases['exception']['vs_'+a+t][1]>0 for a in ('restart','simple') for t in ('16','32'))
    check(not gate)
    return dict(cost=costs,mechanism=mech,clears_controls=gate,cases=cases)

if __name__=='__main__':
    print(json.dumps(read(sys.argv[1]),separators=(',',':')))
