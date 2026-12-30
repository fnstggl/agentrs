"""Retrospective identifiability only. Never imported by a learner.
Give the observer the generator apart from the seeds and the actual family.
"""
import sys,json
from pathlib import Path
from collections import Counter
from itertools import product
import numpy as np
from .signal_world import words,host
from .signal_capacity import reference,check,prove
from .distinguish import separate

def channels():
    return np.array([[[[b,1,0,1-b][a] for a in ops] for b in range(2)]
                     for ops in product(range(4),repeat=4) if 1 in ops and 2 in ops])

def machine(t,u,k):
    g=[[2*int(t[s//2,j])+int(u[s%2,j]) for j in range(4)] for s in range(4)]
    return g,([0,0,1,0] if k=='inhibit' else [0,1,1,0])

def signature(model):
    g,y=model
    v=list(y)
    while True:
        table={}
        new=[]
        for val,row in zip(v,g):
            code=(val,*[v[d] for d in row])
            new.append(table.setdefault(code,len(table)))
        if v==new:break
        v=new
    todo=[0]
    labels={v[0]:0}
    ans=[]
    for i in todo:
        ans.append(y[i])
        for d in g[i]:
            if v[d] not in labels:
                labels[v[d]]=len(labels)
                todo.append(d)
            ans.append(labels[v[d]])
    return tuple(ans)

def consistent(T,files,labels,k):
    mask=np.ones((len(T),len(T)),bool)
    for w,y in zip(files,labels,strict=True):
        b=np.zeros(len(T),int)
        for u in w: b=T[np.arange(len(T)),b,u]
        pred=b[:,None]*(1-b) if k=='inhibit' else b[:,None]!=b
        mask&=pred==y
    return list(zip(*np.where(mask)))

def read(folder):
    T=channels()
    data=[]
    totals={}
    for h in range(89801,89817):
        panel=json.loads((Path(folder)/f'{h}.json').read_text())
        for j in panel['jobs']:
            i,k=j['i'],j['k']
            if k not in ('inhibit','unequal'): continue
            a,b,d,_=words(h,i)
            inputs=[(a+b)[p] for p in j['idx']]
            ref=reference(h,i,k)
            truth=host(h,i,k)
            g=j['log']['16']['live']['g']
            possible=prove(g,ref)[0]
            for n in (16,32):
                files=inputs+d[:n-16]
                y=j['y']+j['late'][:n-16]
                check([truth(w) for w in files]==y)
                pairs=consistent(T,files,y,k)
                freq=Counter()
                models={}
                mass=0
                for r,s in pairs:
                    model=machine(T[r],T[s],k)
                    key=signature(model)
                    freq[key]+=1
                    models[key]=model
                classes=freq.most_common()
                check(signature(ref) in freq)
                best=classes[0][1]/len(pairs)
                witness=None
                if len(classes)>1:
                    x,z=[models[q[0]] for q in classes[:2]]
                    witness=separate(x,z)
                    check(witness is not None and witness not in files)
                for key in models:
                    mass+=freq[key]*prove(g,models[key])[0]
                row=totals.setdefault(str(n),Counter())
                row['jobs']+=1
                row['unique']+=len(freq)==1
                row['insufficient_graph']+=not possible
                row['ambiguous_and_insufficient']+=not possible and len(freq)>1
                row['mean_exact_upper']+=best/64
                row['mean_mass_graph_supports']+=mass/len(pairs)/64
                data.append([h,i,k,n,len(pairs),len(freq),best,mass/len(pairs),possible,witness])
    return dict(channels=len(T),totals=totals,
                columns='h i k n consistent_pairs distinct_behaviors most_likely_mass graph_supported_mass graph_can_express_target shortest_top_two_split'.split(),
                rows=data)
if __name__=='__main__':
    print(json.dumps(read(sys.argv[1]),separators=(',',':')))
