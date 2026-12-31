"""Recover decisions and packed state from cumulative public prefixes."""
import math
from pathlib import Path
from collections import Counter,defaultdict
import argparse
import numpy as np
if __package__:
    from . import palette_read as p
else:
    import palette_read as p

c=p.c
rules=p.inference
check=c.check
LATER=('retain','erase','incremental','fresh','cache')
ALL=LATER+('early','final')
PREPARE={'retain','erase','incremental','final'}
FIELDS=('spec','sha','bytes','charge','cells','nodes','raw')


def packed(sets):
    return {str(m):[int.from_bytes(row,'little') for row in np.packbits(v,axis=1,bitorder='little')]
            for m,v in sets.items()}


def solve(t,e,n,stats):
    if not n:
        return [0,[0]],{},{}
    y=np.asarray(t['y'][:n])^t['y'][0][0]
    vals=e['current'][:n]
    mismatch=(((vals[:,:,None]>>np.arange(8))&1)!=y[:,:,None]).sum((0,1))
    j=int(mismatch.argmin())
    mask=sum(1<<int(v) for v in np.flatnonzero(mismatch==0))
    root=e['owner'][:n]<0
    versions={}
    if np.all((vals[root]&1)==y[root]):
        for m in (1,2):
            possible=c.supports(e,t['y'],n,m)
            if possible.any(1).all():
                versions[m]=possible
    info=dict(count=8)
    state=dict(mask=mask,n=n,choices=packed(versions))
    if n<4 or mask:
        return [0,[j]],dict(info,miss=int(mismatch[j])),dict(retain=state,incremental=state)
    residual={}
    rounds={}
    for m,v in versions.items():
        post,num=rules.hall(v)
        rounds[str(m)]=num
        if post is not None:
            residual[m]=post
    kept=dict(state,choices=packed(residual))
    choice=max(residual,key=lambda m:math.prod(residual[m].sum(1).tolist()))
    options=[np.flatnonzero(line) for line in residual[choice]]
    picks,_=rules.medoids(options,False,stats)
    work=dict(info,local={str(m):v.sum(1).tolist() for m,v in versions.items()},
              rounds=rounds,ids=picks,kept=list(map(len,options)))
    return [choice,[list(c.domain()[0][i]) for i in picks]],work,dict(retain=kept,incremental=state)


def linkage(m,n,last,work,mem,arm,state):
    issue={f:arm[f] for f in FIELDS}
    if m=='early':
        return {},{}
    if m=='cache':
        prev=state.get('issue')
        if prev and not prev['spec'][0] and issue==prev:
            check(issue==prev,'cached single')
            detail=dict(cached=True,new=n-last)
        else:
            detail=dict(cached=issue==prev,work=work)
        return dict(n=n,issue=issue),detail
    if m=='fresh':
        return {},work
    start=last if m in ('retain','incremental') else 0
    return mem.get(m,{}),dict(start=start,visits=8*(n-start))


def run(root):
    records=[c.read(root,k) for k in ('buy-active','service','grade-service','fit-active')]
    stats=Counter()
    table=defaultdict(list)
    trajectories=defaultdict(list)
    for t,z,grade,fit in zip(*records,strict=True):
        g,k=t['g'],t['k']
        check(t['sha']==z['sha']==grade['sha']==fit['sha'],'tape')
        check(set(z['methods'])==set(grade['arms'])==set(ALL) and set(z['load'])==PREPARE,'roster')
        e,spec,h=p.validate_device(t,stats)
        goals,ge=p.testdata(g)
        expected=c.feature(spec,ge)^h
        source={n:solve(t,e,n,stats) for n in (0,1,2,4,8,16,32)}
        memo={}
        for m in ALL:
            steps=[0,1,2] if m=='early' else [32] if m=='final' else [4,8,16,32]
            built=z['methods'][m]
            scored=grade['arms'][m]
            check(set(built)==set(scored)==set(map(str,steps)),'horizons')
            parts=[z['load'][m]] if m in PREPARE else []
            fees=[]
            last=0
            state={}
            good=[]
            for n in steps:
                a=built[str(n)]
                q=scored[str(n)]
                dest,work,memory=source[n]
                check(a['prefix']==c.sha([t['x'][:n],t['y'][:n]]) and a['spec']==dest,'policy')
                check(a['pre']==c.sha(state),'previous memory')
                state,detail=linkage(m,n,last,work,memory,a,state)
                check(a['post']==c.sha(state) and a['storage']==len(c.canonical(state))
                      and a['detail']==detail,('memory',m,g,k,n))
                if n>=4:
                    check(a['raw']==z['methods']['fresh'][str(n)]['raw'],'equivalent bytes')
                    if n>=16:
                        check(a['raw']==fit['arms']['hall'+('-cold' if n==32 else '')]['raw'],
                              'original decision')
                parts.append(a['build'])
                check(a['cost']==c.combine(*parts),'setup and builds')
                charge=c.combine(a['cost'],*fees,q['fee'])
                check(charge==q['cumulative'] and q['moves']==18*n and
                      q['ok']==(c.eligible(charge) and t['ok']),'all charges')
                if a['sha'] not in memo:
                    memo[a['sha']]=a,p.replay(a,t['x'],e,goals,ge,stats)
                other,(paid,f)=memo[a['sha']]
                check(all(other[k]==a[k] for k in FIELDS),'reused bytes')
                roll=dict(a,cost=c.combine(a['cost'],*fees))
                values=p.score(t,roll,q,n,paid,f,expected,ge,stats)
                fees.append(q['fee'])
                good.append(values[6])
                last=n
                table[m,n,k].append((charge['cpu'],a['storage'],values[0],values[6]))
                stats['releases']+=1
            trajectories[m,k].append(good)
    results={}
    for (m,n,k),rows in sorted(table.items()):
        check(len(rows)==8,'groups')
        cpu,size,hits,met=zip(*rows)
        results.setdefault(m,{}).setdefault(str(n),{})[k]=dict(
            cumulative=sum(cpu),groups=cpu,peak_state=max(size),hits=sum(hits),met=sum(met))
    summary={}
    for m in ALL:
        hits=[all(row) for (method,k),all_rows in trajectories.items() if method==m for row in all_rows]
        label='2' if m=='early' else '32'
        summary[m]=dict(all_deadlines=sum(hits),
                        aggregate_cpu=sum(v['cumulative'] for v in results[m][label].values()))
    return dict(counts=stats,summary=summary,requests=results)


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(c.canonical(run(arg.parse_args().root)).decode())
