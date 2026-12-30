"""Standalone regrade. No learner imports. Check every reachable pair of
VM state and reference state for every tested horizon and reading."""
from pathlib import Path
from collections import Counter,deque
from random import Random
import base64,lzma,json

def unarchive(path):
    return list(map(json.loads,lzma.decompress(base64.b64decode(Path(path).read_bytes())).splitlines()))

def step(g,s,x):
    state=list(s)
    v=[]
    for k,node in enumerate(g['nodes']):
        op,*a=node
        if op=='input':z=x
        elif op=='constant':z=a[0]
        elif op=='read':z=s[a[0]]
        elif op=='write':
            state[a[0]]=v[a[1]]
            z=None
        elif op=='select':z=v[a[1] if v[a[0]] else a[2]]
        elif op=='compare':z=v[a[0]]==v[a[1]]
        elif op=='affine':z=v[a[0]]*a[1]+a[2]
        else:raise ValueError(op)
        v.append(z)
    return tuple(state),v[g['out']]

def regrade(q,r,n):
    original=r[n]
    bill=original['bill']
    assert bill['calls']<=1000000
    assert q[n]['verdict']==original['previous']
    v=q[n]['paid']
    e=q['edges'];o=q['responses']
    assert len(v)==len(set(tuple(w) for w,y in v))==int(n)
    for w,y in v:
        s=0
        for a in w[:-1]:s=e[s][a]
        assert y==o[s][w[-1]]
    tally=Counter()
    for mode,G in [('before',q[n]['graph']),('new',original['graph']),('locked',r['16']['graph'])]:
        if G is None:
            tally['missing']+=1
            continue
        root=tuple(G['initial'])
        counts=[[0,0],[0,0]]
        for w,y in v:
            s=root
            for a in w:s,z=step(G,s,a)
            counts[z][y]+=1
        head=[0,1] if mode=='before' else [int(a<b) for a,b in counts]
        err=sum(counts[i][1-head[i]] for i in [0,1])
        if mode=='new':assert not err
        if mode!='before':assert head==original[mode]['head']
        todo=deque([(0,root,[])])
        seen=set()
        miss=None
        while todo and miss is None:
            s,mem,w=todo.popleft()
            if (s,mem) in seen:continue
            seen.add((s,mem))
            for x in [0,1]:
                M,z=step(G,mem,x)
                if o[s][x]!=head[z]:
                    miss=w+[x]
                    break
                todo.append((e[s][x],M,w+[x]))
        if mode=='before':
            assert miss==q[n]['counterexample']
            assert (err>0)==(q[n]['verdict']=='contradicted')
        else:assert miss==original[mode]['miss']
        tally[mode]+=int(miss is None)
        if mode=='new':
            tally['fit']+=1
            if miss:
                assert bill['states']<=q['n']
                tally['two_consistent_machines']+=1
                tally['wrong_despite_smaller_nominal_size']+=int(bill['states']<q['n'])
            tally['formerly_contradicted']+=int(original['previous']=='contradicted')
            tally['repaired_exactly']+=int(original['previous']=='contradicted' and not miss)
    return tally

def verify():
    A=unarchive('residual_lab/states.xz.b64')
    B=unarchive('residual_lab/completed.xz.b64')
    assert len(A)==len(B)==128
    result={}
    for n in ('16','32'):
        totals=Counter()
        for i,(q,r) in enumerate(zip(A,B)):
            assert (r['n'],r['seed'])==(q['n'],q['seed'])==(3+i//32,39001+i%32)
            rng=Random(100000*q['n']+q['seed'])
            assert q['edges']==[[rng.randrange(q['n']) for _ in range(2)] for _ in range(q['n'])]
            assert q['responses']==[[rng.randrange(2) for _ in range(2)] for _ in range(q['n'])]
            totals.update(regrade(q,r,n))
        result[n]=dict(totals,cpu=sum(r[n]['cpu'] for r in B),calls=sum(r[n]['bill']['calls'] for r in B))
    return result
if __name__=='__main__':print(json.dumps(verify(),indent=2))
