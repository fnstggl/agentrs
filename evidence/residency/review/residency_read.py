"""Independent readback of session replies, D01 programs and paired scores."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from lab.graph import Program
from lab.integer_batch import run as evaluate
if __package__:
    from . import residency_math as m,residency_center as center
else:
    import residency_math as m,residency_center as center

check=m.check
DISTINGUISH=[0,1,0,2,0,3,0,4]+[0]*8


def validate(t,stats):
    x,y=t['x'],t['y']
    spec,h=m.device(t['g'],t['k'])
    capacity=m.capacities(t['g'])
    check(len(x)==len(y)==32 and x[:2]==m.OPEN and all(
          type(row) is list and len(row)==16 and all(type(v) is int and 0<=v<limit
          for v in row) for data,limit in ((x,20),(y,2)) for row in data),'word syntax')
    check(t['sha']==m.digest([x,y]) and h==y[0][0] and np.array_equal(m.paid(spec,x,h,capacity),y),
          'whole-session paid observations')
    check([t[k] for k in ('moves','orders','requests','replies')]==[576,32,512,512]
          and t['ok']==m.eligible(t['cost']),'tariff')
    stats.update(tapes=1,moves=576,orders=32,requests=512,replies=512,
                 buy_cpu=t['cost']['cpu'],buy_over_cap=int(not t['ok']))
    return spec,h,capacity


def triplets(items):
    return np.array(items).reshape(4,3)[:,[0,1,2,0]].ravel().tolist()


def adaptive(x,y,rng):
    keys=np.array(x[3:]).reshape(-1,4)[:,:3]
    returns=np.array(y[3:]).reshape(-1,4)[:,3]^y[0][0]
    row=np.zeros((len(keys),20),int)
    row[np.arange(len(row))[:,None],keys]=1
    linear=row.T@(1-2*returns)
    estimate=np.linalg.solve(row.T@row+2*np.eye(20),linear)
    menu=rng.random((2048,20)).argsort(axis=1)[:,:12]
    forecast=estimate[menu].reshape(2048,4,3).sum(2)
    count=row.sum(0)
    criterion=np.abs(forecast).sum(1)+.22*count[menu].sum(1)
    j=int(criterion.argmin())
    return triplets(menu[j]),dict(center=estimate.tolist(),candidate=j,forecast=forecast[j].tolist(),
                                  coverage=count.astype(float).tolist(),utility=-float(criterion[j]))


def audit_choices(t,buyer,stats):
    if buyer=='active':
        return
    seed=270551+t['g']-m.FIRST if buyer=='browse' else 81814
    check(t['seed']==seed and len(t['events'])==32,'choices')
    rng=m.generator(seed)
    if buyer=='browse':
        browse=m.sessions(seed,(30,16)).tolist()
    total=0
    for n,record in enumerate(t['events']):
        x,y=t['x'][:n],t['y'][:n]
        fields={}
        if n<2:
            word=m.OPEN[n]
        elif buyer=='browse':
            word=browse[n-2]
        elif n==2:
            word=DISTINGUISH
        elif n==3 or buyer=='cycle':
            word=triplets(rng.permutation(20)[:12])
        else:
            word,fields=adaptive(x,y,rng)
            total+=2048
        check(word==t['x'][n] and record==dict(before=m.digest([x,y,word]),proposal=fields),
              ('pre-reply proposal',n))
    check(t['work']==dict(candidates=total),'acquisition accounting')
    stats.update(chronology=32,candidate_orders=total)


def charge(arm):
    m.valid(arm['spec'])
    raw=arm['raw']
    vm=Program.load(raw)
    check(vm.dump()==raw and arm['sha']==m.digest(raw.encode()),'canonical graph')
    tables=[a[2] for a in vm.ops if a[0]=='gather']
    work=len(vm.ops)+sum(map(len,tables))+sum(a[4] for a in vm.ops if a[0]=='repeat')
    check((arm['nodes'],arm['cells'],arm['bytes'],arm['charge'])==
          (len(vm.ops),len(vm.initial),len(raw.encode()),work),'D01 bill')
    mode,w=arm['spec']
    if mode<2:
        check(vm.initial==(20,)*(mode+1) and not tables,'lag')
    else:
        lookup=tuple(w)+(0,)
        cuts={tuple(int(z<=cap) for z in range(33)) for cap in (16,17,18)}
        check(vm.initial==(20,)*12 and set(tables)==cuts|{lookup},'parallel capacities')
    return vm


def fixtures():
    rows=[DISTINGUISH,*m.OPEN,list(range(16))]
    for j in range(20):
        rows.append([(j+k)%20 for k in [0,1,2,0,2,3,0,4,3,1,2,3,1,3,2,0]])
    return rows


def replay(arm,x,goal,stats):
    vm=charge(arm)
    words=np.concatenate((np.pad(x+fixtures(),((0,0),(0,16))),goal))
    trace=evaluate(vm,words)
    for i in (0,len(x),len(words)-1):
        check(vm.run(words[i].tolist())==trace[i].tolist(),'scalar agreement')
    f=m.forecast(arm['spec'],words)
    check(np.array_equal(trace,f),'suffix-distance probability')
    stats.update(vm_replays=1,tokens=words.size,scalar_checks=3)
    return f[:len(x),:16],f[-len(goal):]


def floor(signal,actual):
    # Median absolute error per feature value, including empty bins.
    table=np.bincount((4*signal+actual).ravel(),minlength=16).reshape(4,4)
    left=table.cumsum(axis=1)[:,:3]
    return int(np.minimum(left,table.sum(axis=1)[:,None]-left).sum())


def align(f,y):
    distance=int(np.abs(f-3*np.asarray(y,dtype=np.int8)).sum()) if len(y) else 0
    cap=3*f.size
    return int(2*distance>cap),min(distance,cap-distance),int(cap>0 and 2*distance==cap)


def score(t,arm,row,n,paid,f,gold,stats):
    flip,paid_loss,tie=align(paid[:n],t['y'][:n])
    prediction=(3-f) if flip else f
    error=np.abs(prediction-gold)
    packed=np.frombuffer(bytes.fromhex(row['mask']),dtype=np.uint8)
    unpacked=((packed[:,None]>>np.array([6,4,2,0]))&3).reshape(error.shape)
    check(np.array_equal(unpacked,error),'absolute errors')
    loss=int(error.sum())
    gap=floor(f,gold)
    check(gap<=loss,'head floor')
    price=m.total(arm['cost'],row['fee'])
    ok=t['ok'] and m.eligible(price)
    m.eligible(row['execution'])
    core=dict(artifact=arm['sha'],prefix=m.digest([t['x'][:n],t['y'][:n]]),head=flip,
              ok=ok,loss=loss,floor=gap,exact=int(np.count_nonzero(~error.any(1))),
              tail=int(error[:,-8:].sum()),q=1.-loss/(3*error.size) if ok else 0.,
              feature=m.digest(f.tobytes()),prediction=m.digest(prediction.tobytes()))
    for key,value in core.items():
        check(m.canonical(row[key])==m.canonical(value),('score',key))
    stats.update(grades=1,refit_cpu=row['fee']['cpu'],exec_cpu=row['execution']['cpu'],
                 ties=tie,misses=int(not ok))
    stats['max_cpu']=max(stats['max_cpu'],price['cpu'])
    stats['max_kib']=max(stats['max_kib'],price['kib'])
    return [loss if ok else 3*error.size,core['tail'],core['exact'],gap,paid_loss,
            int(ok and loss*20<=3*error.size)]


def equivalent(p,q):
    if p[0]!=q[0]:
        return False
    if p==q:
        return True
    for indices in m.subsets():
        rows=m.possible_count(np.array([p[1],q[1]]),indices)
        if np.any(rows[0]!=rows[1]):
            return False
    return True


def consistency(model,x,y,h):
    match=m.traces(model,x)==(np.array(y)^h)
    counts=match.all(axis=2).sum(axis=0)
    return counts.tolist(),int(np.prod(counts,dtype=np.int64))


def inspect(t,build,grades,buyer,stage,stats,diagnostic):
    spec,h,capacity=validate(t,stats)
    g=t['g']
    x,y=t['x'],t['y']
    goals=m.goals(g)
    gold=m.forecast(spec,goals,h)
    if stage=='fit':
        audit_choices(t,buyer,stats)
        if spec[0]>=2:
            for n in (16,32):
                diagnostic[str(n)]=m.evidence(spec,x[:n],y[:n],h,capacity[:n],goals)
    check(t['sha']==build['sha']==grades['sha'] and grades['goal']==m.digest(goals.astype('<i4').tobytes())
          and grades['gold']==m.digest(gold.tobytes()),'goal join')
    expected={'oracle'} if stage=='fit' else set()
    extras=grades['extras']
    check(set(extras)==expected and not expected.intersection(build['arms']),'extras')
    if extras:
        check(extras['oracle']['spec']==spec,'true hypothesis')
    programs={**build['arms'],**extras}
    if stage in ('fit','rivals'):
        methods=('old','both','library','random','joint','separate','center','six') if stage=='fit' else ('rival',)
        check(set(build['arms'])=={v+s for v in methods for s in ('','-cold')},'roster')
    check(set(programs)==set(grades['arms']),'program coverage')
    cache={}
    scores={}
    for name,arm in programs.items():
        try:
            cold=name.endswith('-cold')
            horizon=32 if cold else 16
            reports=grades['arms'][name]
            check(set(reports)==({'32'} if cold else {'16','32'}),'caps')
            if name!='oracle':
                check(arm['prefix']==m.digest([x[:horizon],y[:horizon]]) and
                      (not cold or name[:-5] in programs),'release prefix')
            if stage=='fit' and name!='oracle':
                center.audit_fit(x[:horizon],y[:horizon],arm,name.removesuffix('-cold'),stats,
                                 full=buyer in ('adapt','active') and cold)
            stats.update(programs=1,build_cpu=arm['cost']['cpu'])
            key=arm['sha']
            if key not in cache:
                cache[key]=arm,replay(arm,x,goals,stats)
            reference,(paid,forecast)=cache[key]
            check(all(arm[k]==reference[k] for k in ('raw','spec','bytes','nodes','cells','charge')),
                  'byte-identical reuse')
            model=arm['spec']
            same=equivalent(spec,model)
            spans,weight=consistency(model,x[:horizon],y[:horizon],h)
            if same:
                check(weight and np.array_equal((3-forecast if h else forecast),gold),'equivalence')
            literal=int(model==spec)
            matched=sum(a==b for a,b in zip(spec[1],model[1]))
            for stamp,row in reports.items():
                n=int(stamp)
                values=score(t,arm,row,n,paid,forecast,gold,stats)
                title='fresh' if cold else 'initial' if n==16 else 'frozen'
                scores[name.removesuffix('-cold'),title]=values+[
                    int(model[0]==spec[0]),matched,literal,int(same),int(weight>0)]
        except Exception as exc:
            raise ValueError(name) from exc
    return scores


def summarize(rows):
    check(len(rows)==8 and all(set(row)==set(rows[0]) for row in rows),'pairing')
    out={}
    for method,cap in sorted(rows[0]):
        table=np.array([z[method,cap] for z in rows])
        out.setdefault(method,{})[cap]=dict(total=table.sum(0).tolist(),
             loss=table[:,0].tolist(),q=1.-int(table[:,0].sum())/(8*3*8192))
    return out


def run(root,buyers,stage):
    results={}
    for b in buyers:
        rows=defaultdict(list)
        stats=Counter()
        certificates={}
        archives=[m.read(root,name+'-'+b) for name in ('buy',stage,'grade-'+stage)]
        for t,fit,grade in zip(*archives,strict=True):
            key=f"{t['g']}/{t['k']}"
            info={}
            try:
                rows[t['k']].append(inspect(t,fit,grade,b,stage,stats,info))
            except Exception as exc:
                raise ValueError((b,key)) from exc
            if info:
                certificates[key]=info
        results[b]=dict(counts=stats,cells={k:summarize(v) for k,v in rows.items()},
                        ambiguity=certificates)
    return dict(stage=stage,buyers=results,fields='loss tail exact floor paid_loss met correct_mode matching_sizes literal equivalent compatible'.split())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--buyers',nargs='+',default=m.BUYERS)
    parser.add_argument('--stage',default='fit')
    args=parser.parse_args()
    print(m.canonical(run(args.root,args.buyers,args.stage)).decode())
