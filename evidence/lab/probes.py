"""Descriptive detector. Third flag means disturbed and restored only.\nFor causal necessity separately remove the correction with necessary().\n"""
from .worlds.bench import HOME,READ


def detect(start,rows,decisive,drift=False):
    def state(v,i=-1):
        col=dict(v.items)
        return tuple(col[k][i] for k in range(6))
    # Index 0 denotes any commissioned reading. Only actual samples count later.
    prior=[] if drift else [(0,state(start,i)) for i in range(1,9)]
    prior.sort(key=lambda entry: entry[1]!=state(start))
    path=[state(start)]
    result=[]
    reset=0
    for t,(a,v) in enumerate(rows,1):
        x=state(v)
        path.append(x)
        if a==HOME:
            reset=t
        if a!=READ:
            continue
        for u,old in prior:
            diff={j for j in range(6) if old[j]!=x[j]}
            if len(diff)!=1 or not diff<=decisive:
                continue
            # At least one other setting was disturbed and restored between readings.
            moved=old==path[max(u,reset)] and any(z[j]!=old[j] for z in path[max(u,reset):t]
                      for j in range(6) if j not in diff)
            if not result or result[-1][:2]!=(u,t):
                result.append((u,t,moved))
        prior.append((t,x))
    return result


def necessary(world,actions,index,decisive):
    """Reject detours if *any* subsequence omitting the correction suffices."""
    from .worlds.bench import Console,PRESS
    if not (0<=index<len(actions) and actions[index][0]==PRESS):
        return False
    def comparable(seq):
        b=Console(world)
        v=b.reset()
        rows=[(a,b.step(a)[0]) for a in seq]
        return any(t==len(seq) and u==0 for u,t,_ in detect(v,rows,decisive))
    from itertools import combinations
    others=actions[:index]+actions[index+1:]
    return comparable(actions) and not any(comparable(seq) for n in range(1,len(others)+1)
                                           for seq in combinations(others,n) if seq[-1]==READ)
