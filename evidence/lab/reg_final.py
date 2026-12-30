"""Diagnostic on a new test cohort. Distinguish changing the graph from refitting."""
from collections import Counter
from copy import deepcopy
from random import Random
import json,sys,base64,gzip
from pathlib import Path
from .registers import BASE,rank,refit,export
from .roles import learn,investigate,Updated,evolve
from .reg_controls import bank
from .worlds.registers import make
from .relay import signature


def host(k,kind):
    if kind!='compound':
        return make(k,kind)
    # A second toggle plus an event acting on two bits at once.
    r=Random(f'register-installation/{k}')
    slots=r.sample(range(16),16)
    label=list(range(4))*2
    r.shuffle(label)
    def run(w):
        y=[]
        flags=[0]*3
        for x in w:
            i=slots.index(x)
            if i<6:
                flags[i//2]=int(i%2==0)
            elif i==15:
                flags=[0]*3
            elif i in (14,13):
                flags[15-i]^=1
            elif i==12:
                flags[0]=flags[2]=1
            y.append(label[flags[0]+2*flags[1]+4*flags[2]])
        return y
    return run


def history(h):
    raw=Path(__file__).resolve().parent.parent/'register_fixed.jsonl.gz.b64'
    lines=gzip.decompress(base64.b64decode(raw.read_bytes())).splitlines()
    # Fixed contiguous groups. Read only past final structures. No test accuracy filter.
    graphs=[json.loads(x)['restart32']['graph'] for x in lines[16*h:16*h+16]]
    return learn(graphs)


def trial(k,kind):
    h=(k-13000)//4
    mem=history(h)
    answer=host(k,kind)
    def words(where,n,m):
        r=Random(f'{k}/{where}')
        return [[r.randrange(16) for _ in range(m)] for _ in range(n)]
    def measure(W):
        return [[w,answer(w)] for w in W]
    prefix=measure(words('start',8,8))
    p,events,extra,early=investigate(prefix,mem,k,answer)
    extra+=measure(words('passive',8,10)[len(extra):])
    groups=[prefix,extra]
    learner=Updated(p,groups,mem,k)
    learner.refresh(9)
    live=learner.export()[0]
    lock=signature(live)
    arms={'live':live}
    bills={'acquire':early}
    def cold(name,blocks,memory,n):
        bills[name]=Counter()
        arms[name]=evolve((BASE,()),blocks,memory,f'{k}/cold',n,bills[name])[0][0]
    cold('cold',groups,mem,25)
    cold('double',groups,mem,50)
    cold('empty',groups,(),25)
    bills['library']=Counter()
    arms['library']=bank(groups,bills['library'])
    cut=list(live)
    edge=None
    if live and live!=BASE:
        i,j=next((i,j) for i,m in enumerate(live) for j,x in enumerate(m) if x in (1,3))
        edge=i,j,live[i][j]
        v=list(live[i])
        v[j]=0
        cut[i]=tuple(v)
    arms['cut']=tuple(cut)
    if edge:
        v[j]=edge[2]
        cut[i]=tuple(v)
    arms['restored']=tuple(cut)
    assert arms['restored']==live
    # Separate continued branch. The frozen graph cannot be changed below.
    middle=measure(words('middle',8,12))
    learner.listen(middle)
    learner.refresh(5)
    old=learner.export()
    last=measure(words('last',8,12))
    groups.extend([middle,last])
    swapped=[[w,last[(j+1)%8][1]] for j,(w,y) in enumerate(last)]
    bills['through24']=learner.bill
    log={}
    def finish(name,block):
        clone=deepcopy(learner)
        clone.listen(block)
        clone.refresh(5)
        panel=clone.export()
        log[name]=clone.log
        bills[name]=clone.bill
        return panel
    pools=dict(updated=finish('updated',last),crossed=finish('crossed',swapped),
               stale=old,restore32=finish('restore32',last))
    # Give the stale generator five more rounds with repeated evidence too.
    pools['repeat']=finish('repeat',middle)
    assert pools['updated']==pools['restore32']
    for name,pool in pools.items():
        b=bills['rank_'+name]=Counter()
        order,_,_=rank(pool,groups,b)
        arms[name]=pool[order[0]]
    cold('full32',groups,mem,35)
    assert signature(live)==lock
    data=sum(groups,[])
    programs={str(n):export(live,refit(live,data[:n])) for n in (16,32)}
    programs.update({a:export(arms[a],refit(arms[a],data)) for a in pools})
    return dict(k=k,h=h,kind=kind,data=data,events=events,graphs=arms,programs=programs,
                log=log,edge=edge,bank=mem,pools=pools,bill=bills)


if __name__=='__main__':
    k=int(sys.argv[1])
    with open(sys.argv[2],'x') as out:
        for kind in ('counter','compound','keep','relabel'):
            print(json.dumps(trial(k,kind),separators=(',',':')),file=out,flush=True)
