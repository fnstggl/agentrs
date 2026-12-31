"""Independent integer execution and grading of the conditional alias deployments."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from lab.aliases import build

if __package__:
    from . import verify_projection as a
else:
    import verify_projection as a

p,r,check=a.p,a.r,a.check
NAMES=sorted(a.EXPORTED)
EDITS={'cut','sham'}


def trigger(machine):
    # Copy from 0 to 1, set 0, inspect 1. The blank initial data
    # expose the attachment bit directly under both dynamic laws.
    x=np.arange(4096)
    s=np.tile(machine.initial,(len(x),1))
    for op in (64+x%64,128+x//64,12,1,25):
        t=np.broadcast_to(op,x.shape)
        s,result,_=machine.tick(s,t)
    return result


def execute(kind,raw,coef,edit,words):
    vm=r.Machine(raw)
    dynamic=kind in r.KINDS[3:]
    if dynamic:
        w=coef[:13]+[0]*66 if edit=='cut' else coef
        yes=a.DESIGN@w>0
        check(np.array_equal(yes,trigger(vm)),'all-context trigger')
    else:
        yes=np.zeros(4096,bool)
    bits=vm.run(words)
    for z,w in zip(bits,words,strict=True):
        check(z==p.terminal(kind,w,(yes[t[2]] for t in w if len(t)==3)),'quadratic execution')
    skeleton=[(cmd,len(args[1]) if cmd=='gather' else 0) for cmd,args in vm.ops]
    return bits,yes,skeleton,vm.cost


def deploy(given,cap,wordset,target,x,y,lock,fail,totals,peak):
    check(set(cap['raw'])==set(cap['programs'])==a.EXPORTED and
          cap['prefix']==r.sha([x[:lock],y[:lock]]) and cap['rules']==2*p.N*lock and
          cap['writer_calls']==7,'export receipt')
    mode=cap['mode']
    dynamic=mode in r.KINDS[3:]
    failed=p.over(cap['cost']) or fail
    totals.update(fits=1,dynamic=int(dynamic),rules=cap['rules'],writer_calls=cap['writer_calls'])
    cache={}
    for name in NAMES:
        q=cap['coeff'][name if name in a.COEFF else 'live']
        edit=name if name in EDITS else 'intact'
        raw=cap['raw'][name].encode()
        expected=build(mode,weights=q,edit=edit) if dynamic else build(mode)
        check(raw==expected.dump().encode() and cap['programs'][name]==r.sha(raw),'graph commitment')
        if raw not in cache:
            cache[raw]=execute(mode,raw,q,edit,wordset)
            totals.update(reloads=1,context_checks=4096*int(dynamic))
        bits,truth,_,cost=cache[raw]
        if dynamic:
            tested=a.DESIGN@(q if edit!='cut' else q[:13]+[0]*66)>0
            check(np.array_equal(truth,tested),'coalesced predicate')
        for h,v in cost.items():
            peak[h]=max(v,peak[h])
        totals.update(exported_bytes=len(raw))
        for stage,(n,count) in p.LOCK.items():
            if n==lock:
                entry=given[name][stage]
                p.fitted(entry,bits[:count],bits[32:],y[:count],target,r.sha(raw),failed)
                totals.update(deployments=1,refit_bits=count,goals=128,failed=int(failed),
                              ties=int(2*entry['err']==count))
    check(cap['raw']['restore']==cap['raw']['live'],'restore bytes')
    live,sham,cut=(cache[cap['raw'][k].encode()] for k in ('live','sham','cut'))
    check(live[2]==sham[2]==cut[2] and np.array_equal(live[1],sham[1]) and
          live[0]==sham[0],'intervention schedule or sham behavior')
    if dynamic:
        totals.update(pair_terms=sum(c!=0 for c in cap['coeff']['live'][13:]),
                      cut_contexts=int(np.count_nonzero(live[1]!=cut[1])),
                      cut_goals=sum(x!=y for x,y in zip(live[0][32:],cut[0][32:],strict=True)))
    return failed


def episode(tape,models,grade,totals,peak):
    p.tape(tape)
    data=tape['data']
    x,y=data['x'],data['y']
    words=p.v.goals(tape['g'])
    actual=p.v.source(tape['g'],tape['k'])
    target=[r.inspect(actual,w)[1] for w in words]
    arms=grade['arms']
    check(set(arms)==a.EXPORTED and all(set(arms[k])==set(p.LOCK) for k in arms) and
          set(models['caps'])=={'16','32'},'coverage')
    p.over(grade['cost'])
    for n in (16,32):
        deploy(arms,models['caps'][str(n)],x+words,target,x,y,n,p.over(tape['cost']),totals,peak)
    for arm,m in arms.items():
        early,frozen,cold=(m[stage] for stage in p.LOCK)
        check(early['hash']==frozen['hash'] and early['z']==frozen['z']
              and early['paid']==frozen['paid'][:16],'frozen graph')
        totals.update(late_head=int(early['head']!=frozen['head']),
                      cold_change=int(early['hash']!=cold['hash']))
    return {name:[arms[name][d]['hits'] for d in p.LOCK] for name in NAMES}


def run(folder,buyers=p.BUYERS):
    result={}
    for buyer in buyers:
        totals,peak=Counter(),Counter()
        groups={k:[] for k in r.KINDS}
        sources=[p.read(folder,name,buyer) for name in ('tapes','emitted','written')]
        for e,m,z in zip(*sources,strict=True):
            groups[e['k']].append(episode(e,m,z,totals,peak))
        scores={kind:{name:[sum(u[name][j] for u in v) for j in range(3)]
                      for name in NAMES} for kind,v in groups.items()}
        result[buyer]=dict(stats=totals,peak=peak,hit_vectors=r.sha(groups),
                           scores=scores,archives=[r.sha(s) for s in sources])
    return result


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('aliases')
    print(r.canonical(run(folder,sys.argv[2:] or p.BUYERS)).decode())
