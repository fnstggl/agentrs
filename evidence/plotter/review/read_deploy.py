"""Public tape, hypothesis, D01 and grade reconstruction for tile calibration."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse
import numpy as np
from lab.graph import Program
from lab.integer_batch import run as batch
if __package__:
    from . import read_math as m, read_block as b, read_orders as o
else:
    import read_math as m,read_block as b,read_orders as o

check=m.check
SEARCH=dict(library=(1,2048),random=(1,24576),anneal=(8,3072),rotate=(12,2048))
ISSUE=('spec','raw','bytes','cells','nodes','charge','sha')


def fit(t,brief,buyer,prefix,name,stats,reference):
    spec=brief['spec']
    work=brief['work']
    x,y=t['x'][:prefix],t['y'][:prefix]
    check(brief['prefix']==m.sha([x,y]),'release seal')
    if name=='old':
        check((spec,work)==([0,[]],{}),'reference')
    elif name in ('decode','identity'):
        if buyer=='block' and x[2]!=m.TAIL:
            b.fit(reference[t['g'],t['k']],brief,prefix)
        else:
            check((spec,work)==o.decode(x,y),'public inversion')
    else:
        errors=o.controls(x,y)
        if name=='lags' or min(errors)==0:
            check((spec,work)==([int(np.argmin(errors)),[]],dict(errors=errors)),'lag choice')
            return
        size,reps=SEARCH[name]
        bank=np.array(work['terminal'])
        check(bank.shape==(size*2,51) and bank.dtype.kind=='i' and
              np.all(np.sort(bank[:,1:49])==np.arange(1,49)) and
              np.all((0<=bank[:,50])&(bank[:,50]<=reps)),'proposals')
        target=m.flat(y)
        for j,mode in enumerate((2,3)):
            block=bank[j*size:(j+1)*size]
            check(np.all(block[:,0]==mode),'policy')
            steps=block[:,1:49][:,np.asarray(x[2:])]
            f=m.signals(mode,steps).reshape(size,-1)
            differences=(f!=target[8:]).sum(1)+int(target[:8].sum())
            loss=np.minimum(differences,len(target)-differences)
            check(np.array_equal(loss,block[:,49]),'all reported losses')
        best=int(bank[:,49].argmin())
        check(work['rank']==best and work['trials']==2*size*reps and
              work['cost']==bank[best,49] and spec==[int(bank[best,0]),bank[best,1:49].tolist()],
              'choice')
        stats.update(terminal=2*size,reported_trials=work['trials'])


def program(brief):
    m.valid(brief['spec'])
    mode,p=brief['spec']
    vm=Program.load(brief['raw'])
    check(vm.dump()==brief['raw'] and m.sha(brief['raw'].encode())==brief['sha'],'byte identity')
    tables=[v[2] for v in vm.ops if v[0]=='gather']
    price=len(vm.ops)+sum(map(len,tables))+sum(v[4] for v in vm.ops if v[0]=='repeat')
    check((brief['bytes'],brief['cells'],brief['nodes'],brief['charge'])==
          (len(brief['raw'].encode()),len(vm.initial),len(vm.ops),price),'D01 cost')
    if mode<2:
        check(vm.initial==(48,)*(mode+1) and not tables,'lag')
    else:
        bit=tuple(1<<i for i in range(7))
        mod=tuple(i%7 for i in range(13))
        low=tuple(i%7 for i in p)
        high=tuple(i//7 for i in p)
        read=tuple((v>>j)&1 for j in range(7) for v in range(128))
        check(vm.initial==(0,0,1,0,0,0,0,0,0) and
              Counter(tables)==Counter([low,high,mod,mod,bit,read]),'grid state')
    return vm


def evaluate(brief,x,goal,stats):
    vm=program(brief)
    words=np.zeros((len(x)+2+len(goal),56),int)
    for j,w in enumerate(x):
        words[j,:len(w)]=w
    words[len(x)]=np.arange(56)%48
    words[len(x)+1]=0
    words[-len(goal):]=goal
    f=m.simulate(brief['spec'],words)
    output=batch(vm,words)
    check(np.array_equal(f,output),'D01 visits')
    for j in (0,len(x),len(words)-1):
        check(vm.run(words[j].tolist())==f[j].tolist(),'scalar witness')
    paid=[f[j,:len(w)].tolist() for j,w in enumerate(x)]
    stats.update(vms=1,scalar=3,tokens=words.size)
    return paid,f[-len(goal):]


def lookup(brief,t,goals,cache,stats):
    key=brief['sha']
    if key not in cache:
        cache[key]=(brief,*evaluate(brief,t['x'],goals,stats))
    prior,paid,values=cache[key]
    check(all(prior[k]==brief[k] for k in ISSUE),'memo parity')
    return paid,values


def score(t,brief,row,n,paid,f,actual,stats):
    observations=m.flat(t['y'][:n])
    wrong=int(np.count_nonzero(observations!=m.flat(paid[:n])))
    h=int(2*wrong>observations.size)
    match=(f^h)==actual
    bits=np.unpackbits(np.frombuffer(bytes.fromhex(row['mask']),dtype='u1'))
    check(np.array_equal(bits,match.ravel()),'hit bits')
    floor=sum(min(int(((f==a)&(actual==b)).sum()) for b in range(2)) for a in range(2))
    amount=m.total(brief['cost'],row['fee'])
    ok=t['ok'] and m.eligible(amount)
    m.eligible(row['execution'])
    hits=int(match.sum())
    expected=dict(artifact=brief['sha'],prefix=m.sha([t['x'][:n],t['y'][:n]]),
          head=h,ok=ok,hits=hits,floor=floor,exact=int(match.all(1).sum()),
          tail=int(match[:,-14:].sum()),q=hits/14336 if ok else 0.,
          feature=m.sha(f.tobytes()),prediction=m.sha((f^h).tobytes()))
    for k,v in expected.items():
        check(m.canonical(row[k])==m.canonical(v),('grade',k))
    stats.update(grades=1,head_cpu=row['fee']['cpu'],execution_cpu=row['execution']['cpu'],
                 ties=int(observations.size>0 and 2*wrong==observations.size),missed=int(not ok))
    stats['peak_kib']=max(stats['peak_kib'],amount['kib'])
    stats['max_cpu']=max(stats['max_cpu'],amount['cpu'])
    return [hits if ok else 0,expected['exact'],expected['tail'],floor,
            min(wrong,observations.size-wrong),int(ok and hits*20>=19*14336)]


def read_case(t,log,issues,grades,buyer,stats,info,recovery):
    spec,h=o.validate(t,stats)
    o.replay(t,buyer,log,spec,stats)
    goal=m.goals(t['g'])
    gold=m.simulate(spec,goal)^h
    check(t['sha']==issues['sha']==grades['sha'] and
          m.sha(goal.astype('<i4').tobytes())==grades['goal'] and m.sha(gold.tobytes())==grades['gold'],
          'panel')
    m.eligible(grades['cost'])
    methods={'old','lags',*SEARCH}
    if buyer in ('one','pair','block'):
        methods.update(('decode','identity'))
    check(set(issues['arms'])=={v+s for v in methods for s in ('','-cold')} and
          set(grades['extras'])=={'oracle'} and grades['extras']['oracle']['spec']==spec,'arms')
    programs={**issues['arms'],**grades['extras']}
    check(set(programs)==set(grades['arms']),'linked scores')
    if spec[0]>=2:
        for n in (16,32):
            info[str(n)]=m.ambiguity(spec,t['x'][:n],goal)
    result={}
    cache={}
    for arm,brief in programs.items():
        try:
            cold=arm.endswith('-cold')
            release=32 if cold else 16
            name=arm.removesuffix('-cold')
            if name!='oracle':
                fit(t,brief,buyer,release,name,stats,recovery)
            if name=='identity':
                other=programs[arm.replace('identity','decode')]
                check(all(brief[k]==other[k] for k in ISSUE+('work','prefix')),'repeat cold solve')
            stats.update(releases=1,build_cpu=brief['cost']['cpu'])
            paid,f=lookup(brief,t,goal,cache,stats)
            sep=m.witness(spec,brief['spec'])
            if not sep:
                check(np.array_equal(gold,f^h) and np.array_equal(m.flat(paid)^h,m.flat(t['y'])),
                      'alias')
            values=grades['arms'][arm]
            check(set(values)==({'32'} if cold else {'16','32'}),'measurements')
            for point,row in values.items():
                n=int(point)
                out=score(t,brief,row,n,paid,f,gold,stats)
                title='fresh' if cold else 'initial' if n==16 else 'frozen'
                result[name,title]=out+[int(brief['spec'][0]==spec[0]),int(not sep),
                                          int(brief['spec']==spec),len(sep or [])]
        except Exception as exc:
            raise ValueError(arm) from exc
    return result


def summary(rows):
    check(len(rows)==8 and all(set(v)==set(rows[0]) for v in rows),'grouping')
    result={}
    for name,point in sorted(rows[0]):
        values=np.array([r[name,point] for r in rows])
        result.setdefault(name,{})[point]=dict(totals=values.sum(0).tolist(),hits=values[:,0].tolist(),
                q=int(values[:,0].sum())/(8*14336))
    return result


def run(root,buyers):
    result={}
    for buyer in buyers:
        stats=Counter()
        files=[m.read(root,v+'-'+buyer) for v in ('buy','check','fit','grade')]
        recovery=None
        record={}
        if buyer=='block':
            record['block'],recovery=b.verify(files[0])
        by=defaultdict(list)
        diagnostics={}
        for t,log,issues,grades in zip(*files,strict=True):
            info={}
            try:
                by[t['k']].append(read_case(t,log,issues,grades,buyer,stats,info,recovery))
            except Exception as exc:
                raise ValueError((buyer,t['g'],t['k'])) from exc
            if info:
                diagnostics[f"{t['g']}/{t['k']}"]=info
        record.update(stats=stats,cells={k:summary(v) for k,v in by.items()},ambiguity=diagnostics)
        result[buyer]=record
    return dict(fields='hits exact tail floor paid_errors met correct_mode equivalent literal shortest'.split(),
                buyers=result)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--buyers',nargs='+',default=m.BUYERS)
    args=ap.parse_args()
    print(m.canonical(run(args.root,args.buyers)).decode())
