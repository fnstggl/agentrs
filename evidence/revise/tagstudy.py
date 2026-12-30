"""Fresh execution, buyer/solver controls and threshold-free development diagnoses."""
from . import traffic, pool, tags, discovery as d
from .reuse import alarm
from .experiment import terminal
from .verify import execute
from .program import value
import numpy as np
import json,sys,time

def mark(v,truth,ids,y,tree):
    outputs=value(tree,v.space.X)
    correct=terminal(v.all,tree,ids,y)==truth
    match=bool(correct[ids].all())
    floor=sum(int(min(np.bincount(truth[v.rep][outputs==b],minlength=2))) for b in (0,1))
    return correct,match,floor

def score(v,words,truth,ids,y,trees):
    excluded=np.ones(len(v.rep),dtype=bool)
    excluded[v.rev[ids]]=False
    raw=np.ones(len(truth),dtype=bool)
    raw[ids]=False
    scores={}
    for arm,t in trees.items():
        graph=tags.compile_tree(t)
        output=execute(graph,words)
        result=[]
        for n in (16,32):
            if arm.endswith('_32') and n==16:
                result.append(None)
                continue
            ix=ids[:n]
            correct,fit,floor=mark(v,truth,ix,y[:n],t)
            votes=np.bincount(output[v.rev[ix]],weights=2.*np.array(y[:n])-1,minlength=2)
            equal=(votes[output]>0)==truth[v.rep]
            if not np.array_equal(equal,correct[v.rep]): raise ValueError("wrong graph")
            result.append([int(equal[excluded].sum()),int(correct[raw].sum()),fit,floor])
        scores[arm]=result
    return scores

def study(seeds,models=None,buy='fixed',extra=None):
    raw=traffic.episode('unchanged',0)[0]
    v=tags.View(raw)
    words=tuple(map(tuple,raw[v.rep].tolist()))
    for seed in seeds:
        for k in traffic.KINDS:
            x,Y,first=traffic.episode(k,seed)
            if not np.array_equal(raw,x):raise ValueError('illegal host variation')
            start=time.process_time()
            if extra:
                ids,y,log=extra(v,first,alarm(Y))
            else:
                ids,y,log=tags.ask(v,first,alarm(Y),models[0] if buy=='learned' else None)
            spent=time.process_time()-start
            trees={}
            rank={}
            for n,suffix in ((16,''),(32,'_32')):
                ix=ids[:n]
                st=tags.build(v.space,v.rev[ix],y[:n])
                ts=[('fixed',None)]+([('live',models[0]),('shuffled',models[1])] if models else [])
                for name,net in ts:
                    j=int(tags.rank(v.space,st,net).argmax())
                    trees[name+suffix]=tags.export(v.space,st,j)
                    c=v.space.cols[st[0][j]]
                    # Reader side, no path back to a decision.
                    x=v.space.sig[st[0][j]]
                    miss=sum(int(min(np.bincount(Y[v.rep][x==z],minlength=2))) for z in set(x))
                    rank[name+suffix]=[c,miss,len(st[0])]
                trees['pool'+suffix]=pool.solve(v.all,ix,y[:n])
                trees['single'+suffix]=int(np.argmin(st[-1][:len(tags.pairs)]))
            fit=time.process_time()-start
            scorecard=score(v,words,Y,ids,y,trees)
            yield dict(seed=seed,kind=k,buy=buy,ids=ids,y=y,log=log,trees=trees,diagnosis=rank,
                       scores=scorecard,units=256,remaining=len(v.rep)-len(set(v.rev[ids])),
                       cpu=[spent,fit,time.process_time()-start])

def table(rows):
    for policy in sorted(set(r['buy'] for r in rows)):
        for k in traffic.KINDS:
            m=[r for r in rows if r['kind']==k and r['buy']==policy]
            print(policy,k,len(m),[(a,round(np.mean([r['scores'][a][-1][0]/r['remaining'] for r in m])*100,1))
                  for a in m[0]['scores']])
if __name__=='__main__':
    pilot='--pilot' in sys.argv
    models=None
    if not pilot:
        models,receipt=tags.train()
        print(json.dumps(receipt),file=sys.stderr)
    for policy in (('fixed',) if pilot else ('learned','fixed')):
        for row in study(range(2) if pilot else range(50,66),models,policy):
            print(json.dumps(row,separators=(',',':')),flush=True)
