"""Exploratory failure audit. The scorer constructs no learner proposals."""
import json,sys
from pathlib import Path
from collections import deque,Counter
from .spool_verify import physical,projection,device,_walk,digest

def different(left,right):
    g,y=left
    t,u=right
    todo=deque([(0,0,())])
    seen=set()
    while todo:
        i,j,w=todo.popleft()
        if (i,j) in seen:continue
        seen.add((i,j))
        if y[i]!=u[j]:return list(w)
        for a in range(4):
            todo.append((g[i][a],t[j][a],w+(a,)))
    return None

def origin(m):
    # Exact shortest distinction by following each possible pair of data
    # sources backward. Negative references are absorbing constants.
    def separate(other):
        seen=set()
        todo=deque([(0,0,())])
        while todo:
            i,j,w=todo.popleft()
            if (i,j) in seen:continue
            seen.add((i,j))
            if max(0,-1-i)!=max(0,-1-j):return list(w[::-1])
            for a in range(4):
                todo.append((m[i][a] if i>=0 else i,other[j][a] if j>=0 else j,w+(a,)))
        return None
    return separate

def audit(r,v):
    seed,k,d=r['seed'],r['kind'],r['data'][:16]
    _,t,_=device(seed,k)
    truth=t['graph'],t['labels']
    z=r['live']
    labels=list(dict.fromkeys(v for x,y in d[:8] for v in y))
    def realized(m):
        g,s=physical(m)
        out=projection(g,s,d)
        assert out==[labels[q[0]] for q in s]
        return g,out
    chosen=realized(z['winner'])
    wrong=different(chosen,truth)
    assert (wrong is None)==v['scores']['live']['16']['shared'][1]
    hit=None
    rival=None
    separate=origin(z['winner'])
    for i,m in enumerate(z['finalists']):
        t1=realized(m)
        if hit is None and different(t1,truth) is None:hit=i
        w=separate(m)
        alt=different(t1,chosen)
        assert (w is None)==(alt is None)
        if w is None:continue
        assert len(w)==len(alt)
        def answer(p):return [p[1][q] for q in _walk(p[0],w)]
        assert answer(t1)!=answer(chosen)
        if rival is None or len(w)<len(rival['w']):
            rival=dict(i=i,w=w,leader=answer(chosen),other=answer(t1),truth=answer(truth))
    seen=set()
    for w,y in d:seen.update(_walk(chosen[0],w))
    before=z['events'][-1]['survivors']
    return dict(seed=seed,kind=k,wrong=wrong,correct_rank=hit,rival=rival,unvisited=len(chosen[0])-len(seen),
                exact_in_carry=any(different(realized(m),truth) is None for m in before),
                exact_flat=v['scores']['live']['16']['flat'][1])

def report(root):
    rows=[]
    totals={}
    for h in range(8):
        _,*data=map(json.loads,(root/f'run{h}.jsonl').read_text().splitlines())
        grades=list(map(json.loads,(root/f'grade{h}.jsonl').read_text().splitlines()))
        assert len(grades)==20
        for r,v in zip(data,grades,strict=True):
            assert (v['seed'],v['kind'])==(r['seed'],r['kind'])
            z=audit(r,v)
            rows.append(z)
            a=totals.setdefault(z['kind'],Counter())
            ok=z['wrong'] is None
            a['solved' if ok else 'ranking' if z['correct_rank'] is not None else 'missing']+=1
            a['exact_in_carry']+=int(z['exact_in_carry'])
            a['unvisited']+=z['unvisited']
            a['lost_flat']+=int(ok and not z['exact_flat'])
            a['multiple']+=int(z['rival'] is not None)
            a['wrong_multiple']+=int(not ok and z['rival'] is not None)
            a['probe_in_budget']+=int(z['rival'] is not None and len(z['rival']['w'])<=10)
    return dict(totals=totals,rows=rows)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    print(json.dumps(report(Path(sys.argv[1])),indent=1))
