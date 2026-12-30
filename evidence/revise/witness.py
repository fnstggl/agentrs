"""Locate the first paid disproof of any single-comparison view, after the run."""
import json
import numpy as np
from . import tags, traffic, tagreport
from .verify import _votes
from lab.graph import Program

def witness(row):
    x,y,_=traffic.episode(row['kind'],row['seed'])
    a=tags.relational(x)
    ids=row['ids']
    t=row['trees']['weave']
    z=Program.load(tags.compile_tree(tuple_tree(t)))
    early=int(row['trees']['single'])
    limit=0
    for n in range(8,33):
        ix=ids[:n]
        if not any(np.array_equal(_votes(j,a,ix,y[ix])[ix],y[ix]) for j in range(a.shape[1])):
            limit=n
            break
    def explain(code):
        for n,i in enumerate(ids):
            for j in ids[:n]:
                if code[i]==code[j] and y[i]!=y[j]:
                    return dict(purchase=n+1,addresses=[j,i],events=x[[j,i]].tolist(),
                                bit=int(code[i]),labels=y[[j,i]].tolist())
    channel=np.zeros(len(x),np.int8)
    channel[ids]=[z.run(x[i].tolist())[-1] for i in ids]
    return dict(seed=row['seed'],kind=row['kind'],initial_loss_of_fit=limit or None,
        example_pair=[i+1 for i in tags.pairs[early]],early=explain(a[:,early]),
        at16=t,reopening_needed=explain(channel),at32=row['trees']['weave_32'])

def tuple_tree(t):
    return tuple([t[0]]+[tuple_tree(i) for i in t[1:]]) if type(t) is list else t

if __name__=='__main__':
    for r in tagreport.read('v2'):
        if r['kind'] in traffic.GROUPS['structural']:
            print(json.dumps(witness(r),separators=(',',':')))
