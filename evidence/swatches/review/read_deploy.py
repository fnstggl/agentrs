"""Reprice the saved candidates and replay all emitted programs and forecasts."""
from collections import Counter,defaultdict
import argparse
from pathlib import Path
import numpy as np
from lab.graph import Program
from lab.integer_batch import run as batch
if __package__:
    from . import read_math as m,read_orders as o,read_active as a
else:
    import read_math as m,read_orders as o,read_active as a
check=m.check
METHODS=dict(library=(1,2048),random=(1,24576),exchange=(6,4096),forced=(6,4096),local=(6,4096))
ISSUE=('raw','nodes','spec','charge','cells','bytes','sha')


def losses(x,y):
    residual=[int((m.simulate([v,[]],x)!=y).sum()) for v in (0,1)]
    return [min(z,y.size-z) for z in residual]


def cost_at_boundaries(mode,v,y,local):
    # Use known resets, including the initial key. Under the local loss on
    # Consensus only the first two subsequent comparisons are counted.
    misses=np.arange(32)*(1-y)
    root=np.maximum.accumulate(misses,axis=1)
    root=np.roll(root,1,axis=1)
    root[:,0]=0
    if mode==2 or local:
        center=np.take_along_axis(v,root[None],axis=2)
        expected=m.NEAR[center,v]
        expected[:,:,0]=False
        keep=(np.arange(32)-root<=2) if mode==3 else True
        return ((expected!=y)&keep).sum((1,2))
    current=v[:,:,0]
    total=np.zeros(len(v),int)
    for i in range(1,32):
        last,z=v[:,:,i-1],v[:,:,i]
        total+=(m.NEAR[current,z]!=y[:,i]).sum(1)
        current=np.where(y[:,i],(current&last)|(last&z)|(current&z),z)
    return total


def price(work,method,spec,x,y,stats):
    starts,steps=METHODS[method]
    rows=np.array(work['terminal'])
    check(rows.shape==(8*starts,69) and rows.dtype.kind=='i' and
          (np.sort(rows[:,1:65],axis=1)==np.arange(64)).all(),'candidate permutation')
    target=y^y[0,0]
    for mode,portion,orbit in [(2,rows[:starts],1),(3,rows[starts:],7)]:
        check((portion[:,0]==mode).all() and
              (portion[:,68]==np.arange(len(portion))%orbit).all(),'rank order')
        base=portion[::orbit,1:65].astype('u1')
        alternatives=m.FRAMES[[6,0,1,2,3,4,5][:orbit]]
        all_maps=alternatives[:,base].transpose(1,0,2).reshape(-1,64)
        check(np.array_equal(all_maps,portion[:,1:65]),'parity')
        results=m.signals(mode,all_maps[:,x])
        loss=(results!=target).sum((1,2))
        loss=np.minimum(loss,x.size-loss)
        check(np.array_equal(loss,portion[:,65]),'full replay error')
        train=(cost_at_boundaries(mode,base[:,x],target,method=='local')
               if method in ('local','forced') else loss[::orbit])
        check(np.array_equal(np.repeat(train,orbit),portion[:,66]),'native objective')
        visits=portion[::orbit,67]
        check(np.array_equal(portion[:,67],np.repeat(visits,orbit)) and
              ((visits==0).all() if method in ('library','random') else
               ((visits>=1)&(visits<=steps)).all()),'reported accepted')
    j=int(rows[:,65].argmin())
    check(work['reranked']==8*starts and work['proposed']==2*starts*steps
          and work['rank']==j and spec==[int(rows[j,0]),rows[j,1:65].tolist()],'selected')
    stats.update(terminal=len(rows),reported_proposals=work['proposed'],bases=2*starts,
                 parity_changed=int(rows[j,68]!=0),exact_paid=int(rows[j,65]==0))


def verify_fit(t,brief,method,n,active,stats):
    x,y=np.asarray(t['x'][:n]),np.asarray(t['y'][:n])
    check(brief['prefix']==m.sig([x.tolist(),y.tolist()]),'seal')
    info=brief['work']
    pair=brief['spec'],info
    if method=='old':
        check(pair==([0,[]],{}),'old')
    elif method in ('challenge','identity'):
        check(pair==active[n],'active')
    else:
        loss=losses(x,y)
        check(info['errors']==loss,'lag scores')
        if method=='lags' or min(loss)==0:
            check(pair==([int(np.argmin(loss)),[]],dict(errors=loss)),'lag')
        else:
            price(info,method,brief['spec'],x,y,stats)


def valid(brief):
    m.valid(brief['spec'])
    mode,p=brief['spec']
    vm=Program.load(brief['raw'])
    raw=vm.dump().encode()
    check(vm.dump()==brief['raw'] and m.sig(raw)==brief['sha'],'byte integrity')
    tables=[op[2] for op in vm.ops if op[0]=='gather']
    price=len(vm.ops)+sum(map(len,tables))+sum(op[4] for op in vm.ops if op[0]=='repeat')
    check([brief[k] for k in ('cells','charge','nodes','bytes')]==
          [len(vm.initial),price,len(vm.ops),len(raw)],'D01 prices')
    if mode<2:
        check(not tables and vm.initial==(64,)*(mode+1),'lag cells')
    else:
        expect=[tuple((v>>j)&1 for v in p) for j in range(6)]
        check(vm.initial==(0,)*(7+6*(mode-2)) and tables==expect+[(1,1,1,0,0,0,0)],
              'six attribute columns')
    return vm


def lookup(t,brief,goal,cache,stats):
    digest=brief['sha']
    if digest not in cache:
        vm=valid(brief)
        x=t['x']
        probes=np.array([[0,3,3,15]+list(range(52)),[0,3,15,12]+[0]*52])
        words=np.concatenate([np.pad(x,((0,0),(0,24))),probes,goal])
        expected=m.simulate(brief['spec'],words)
        check(np.array_equal(expected,batch(vm,words)),'integer contacts')
        for j in (0,len(x),len(words)-1):
            check(vm.run(words[j].tolist())==expected[j].tolist(),'scalar')
        stats.update(vms=1,scalar=3,tokens=words.size)
        cache[digest]=brief,expected[:len(x),:32],expected[-len(goal):]
    ref,paid,f=cache[digest]
    check(all(ref[k]==brief[k] for k in ISSUE),'alias metadata')
    return paid,f


def grade(t,n,brief,row,paid,f,gold,stats,prior=()):
    count=int(np.count_nonzero(paid[:n]!=t['y'][:n])) if n else 0
    sign=int(2*count>32*n)
    same=(gold==(f^sign))
    packed=np.unpackbits(np.frombuffer(bytes.fromhex(row['mask']),dtype='u1'))
    check(np.array_equal(packed,same.ravel()),'agreement mask')
    floor=sum(min(int(np.count_nonzero((f==a)&(gold==v))) for v in range(2)) for a in range(2))
    bill=m.total(brief['cost'],*prior,row['fee'])
    m.eligible(row['execution'])
    ok=t['ok'] and m.eligible(bill)
    hits=int(same.sum())
    expected=dict(prefix=m.sig([t['x'][:n],t['y'][:n]]),artifact=brief['sha'],head=sign,
          hits=hits,floor=floor,exact=int(same.all(1).sum()),tail=int(same[:,-14:].sum()),
          feature=m.sig(f.tobytes()),prediction=m.sig((f^sign).tobytes()),
          q=hits/14336 if ok else 0.,ok=ok)
    for k,v in expected.items():
        check(m.pack(row[k])==m.pack(v),('grade',k))
    stats.update(grades=1,missed=int(not ok),ties=int(n>0 and 2*count==n*32),
                 head_cpu=row['fee']['cpu'],execution_cpu=row['execution']['cpu'])
    stats['peak_kib']=max(stats['peak_kib'],bill['kib'])
    stats['slowest']=max(stats['slowest'],bill['cpu'])
    return [hits if ok else 0,expected['exact'],expected['tail'],floor,
            min(count,32*n-count),int(ok and hits*20>=19*14336)]


def check_case(t,log,fit,rows,buyer,stats,support):
    dev,h=o.verify(t,stats)
    o.replay(t,log,buyer,dev,h,stats)
    methods={'old','lags',*METHODS}
    active=None
    if buyer=='active':
        active,diagnostic=a.replay(t)
        if diagnostic:
            common=[row[:-1] for row in diagnostic]
            check(support.setdefault('support',common)==common,'active counts')
            stats.update(state_trials=sum(row[-1] for row in diagnostic))
        stats.update(seals=32,comparisons=t['work']['star_tests'])
        methods.update(('challenge','identity'))
    check(fit['sha']==rows['sha']==t['sha'],'links')
    goal=m.goals(t['g'])
    gold=m.simulate(dev,goal)^h
    check(m.sig(goal.astype('<i4').tobytes())==rows['goal'] and m.sig(gold.tobytes())==rows['gold'],
          'goals')
    m.eligible(rows['cost'])
    check(set(fit['arms'])=={k+s for k in methods for s in ('','-cold')} and
          set(rows['extras'])=={'oracle'} and rows['extras']['oracle']['spec']==dev,'roster')
    options=fit['arms']|rows['extras']
    check(set(options)==set(rows['arms']),'grades')
    memo={}
    outcomes={}
    for label,issue in options.items():
        try:
            name=label.removesuffix('-cold')
            cold=name!=label
            if name!='oracle':
                verify_fit(t,issue,name,32 if cold else 16,active,stats)
            if name=='identity':
                other=options[label.replace('identity','challenge')]
                check(all(other[k]==issue[k] for k in ISSUE+('prefix','work')),'identity')
            paid,f=lookup(t,issue,goal,memo,stats)
            shortest=m.witness(dev,issue['spec'])
            if not shortest:
                check(np.array_equal(f^h,gold) and np.array_equal(paid^h,t['y']),'equivalence')
            stats.update(releases=1,fit_cpu=issue['cost']['cpu'])
            choices=rows['arms'][label]
            check(set(choices)==({'32'} if cold else {'16','32'}),'caps')
            for cap,row in choices.items():
                metrics=grade(t,int(cap),issue,row,paid,f,gold,stats)
                desc='fresh' if cold else ('initial' if cap=='16' else 'held')
                outcomes[name,desc]=metrics+[int(issue['spec'][0]==dev[0]),int(not shortest),
                    int(dev==issue['spec']),len(shortest or [])]
        except Exception as exc:
            raise ValueError(label) from exc
    return outcomes


def combine(group):
    check(len(group)==8 and all(a.keys()==group[0].keys() for a in group),'membership')
    out={}
    for method,version in group[0]:
        cells=np.asarray([a[method,version] for a in group])
        out.setdefault(method,{})[version]=cells.sum(0).tolist()
    return out


def run(root,buyers):
    out={}
    for buyer in buyers:
        stats=Counter()
        support={}
        cases=defaultdict(list)
        stages=[m.read(root,s+'-'+buyer) for s in ('buy','check','fit','grade-fit')]
        for t,log,fit,rows in zip(*stages,strict=True):
            try:
                z=check_case(t,log,fit,rows,buyer,stats,support)
                cases[t['k']].append(z)
            except Exception as exc:
                raise ValueError((buyer,t['g'],t['k'])) from exc
        out[buyer]=dict(stats=stats,cells={k:combine(v) for k,v in cases.items()},**support)
    return dict(fields='hits exact tail floor paid_errors met correct_mode equivalent literal shortest'.split(),
                buyers=out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--buyers',nargs='+',default=m.BUYERS)
    args=parser.parse_args()
    print(m.pack(run(args.root,args.buyers)).decode())
