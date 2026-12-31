"""Verify released D01 bytes against pre-response trajectories and independently grade."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from lab.graph import Program
from lab.integer_batch import run as batch
if __package__:
    from . import read_math as m,read_orders as o
else:
    import read_math as m,read_orders as o

check=m.check
BRIEF=('spec','sha','raw','nodes','cells','bytes','charge')
BASE='old keys zero library random ridge climb'.split()


def load(brief):
    spec=brief['spec']
    m.valid(spec)
    key,loads,writes,read=spec
    vm=Program.load(brief['raw'])
    data=vm.dump().encode()
    check(data==brief['raw'].encode() and m.sig(data)==brief['sha'],'byte identity')
    arrays=[op[2] for op in vm.ops if op[0]=='gather']
    charge=len(vm.ops)+sum(map(len,arrays))+sum(op[4] for op in vm.ops if op[0]=='repeat')
    check([brief[k] for k in ('charge','bytes','nodes','cells')]==
          [charge,len(data),len(vm.ops),len(vm.initial)],'bytecode price')
    request=tuple((1 if i%2 else -1)*(loads[i//2] if loads else
                      (-5 if key and i//2==key else 5)) for i in range(28))
    tables=[request+(0,0)]
    if loads:
        tables.append((0,1)*15)
    check(vm.initial==((0,)*4 if loads else ()) and arrays==tables,'tables')
    return vm


def exercise(t,goal):
    x,y,z=goal
    n,d=x.shape
    # For each possible cut shift all future observations on one trajectory.
    alt=y[:d].copy()
    alt[np.triu_indices(d)]*=-1
    def join(p,f,a):
        return np.concatenate([np.tile(np.array(p),(1,2)),f,a])
    u=join(t['x'],x,x[:d])
    v=join(t['y'],y,alt)
    stream=np.empty((len(u),2*d),dtype=int)
    stream[:,::2]=u
    stream[:,1::2]=np.where(v>0,29,28)
    return u,v,stream,n,d


def evaluate(brief,block,memo,stats):
    digest=brief['sha']
    if digest not in memo:
        vm=load(brief)
        u,v,stream,n,d=block
        f=m.trajectory(brief['spec'],u,v)
        e=batch(vm,stream)[:,::2]
        check(np.array_equal(f,e),'integer recurrence')
        check(np.array_equal(np.tril(e[-d:]),np.tril(e[-n-d:-n])),'lookahead')
        for j in (0,-d-1):
            check(vm.run(stream[j].tolist())[::2]==e[j].tolist() and
                  m.scalar(brief['spec'],u[j].tolist(),v[j].tolist())==e[j].tolist(),
                  'scalar')
        stats.update(executed=1,scalar=2,suffix_clones=d,tokens=stream.size)
        memo[digest]=brief,e[:-n-d,:12],e[-n-d:-d]
    old,paid,features=memo[digest]
    check(all(old[k]==brief[k] for k in BRIEF),'metadata')
    return paid,features


def summary(f,h,z):
    p=f*h
    d=np.abs(p-z)
    cells=np.bincount(((f+8)*17+z+8).ravel(),minlength=289).reshape(17,17)
    loss=np.abs(np.arange(17)[:,None]-np.arange(17))
    relaxed=int((cells@loss).min(axis=1).sum())
    floor=min(int(d.sum()),int(np.abs(z+p).sum()))
    score=int(d.sum())
    check(0<=relaxed<=floor<=score and d.max()<=16,'floor')
    return dict(floor=floor,relaxed=relaxed,exact=int((d==0).all(1).sum()),
             hits=int((d==0).sum()),ae=score,
             tail=int(d[:,-6:].sum()),error=d.astype('u1').tobytes().hex(),
             feature=m.sig(f.astype('i1').tobytes()),prediction=m.sig(p.astype('i1').tobytes()))


def grade(t,brief,n,paid,f,z,stored,stats,extra=()):
    y=np.asarray(t['y'][:n],dtype=int).reshape(n,12)
    e=paid[:n]
    cost=m.total(brief['cost'],*extra,stored['fee'])
    m.eligible(stored['execution'])
    pos,neg=m.products(e,y)
    h=1 if pos>=neg else -1
    ok=m.eligible(cost) and t['ok']
    r=summary(f,h,z)
    r.update(ok=ok,artifact=brief['sha'],prefix=m.sig([t['x'][:n],t['y'][:n]]),
             head=h,q=1-r['ae']/(16*z.size) if ok else 0.)
    for k,v in r.items():
        check(m.pack(v)==m.pack(stored[k]),('grade',k))
    stats.update(grades=1,head_cpu=stored['fee']['cpu'],execution_cpu=stored['execution']['cpu'],
                 ties=int(pos==neg),missed=int(not ok))
    stats['max_kib']=max(stats['max_kib'],cost['kib'])
    stats['max_cpu']=max(stats['max_cpu'],cost['cpu'])
    return [r['ae'] if ok else z.size*16,r['floor'],r['relaxed'],r['tail'],r['hits'],
            r['exact'],int(r['q']>=.95),int(h<0),int(pos==neg),
            int(h!=(1 if np.sum(e*y)>=0 else -1))]


def unit(t,fit,rows,stage,stats):
    spec,h=o.verify(t)
    goal=m.goals(t['g'],t['k'])
    block=exercise(t,goal)
    check(t['sha']==fit['sha']==rows['sha'] and rows['goals']==[
          m.sig(arr.astype('i1').tobytes()) for arr in goal],'goals')
    m.eligible(rows['cost'])
    extra=rows['extras']
    if stage=='base':
        names=BASE
        check(set(extra)=={'oracle'} and extra['oracle']['spec']==spec,'privileged')
    else:
        check(not extra,'unexpected comparator')
        names={'challenge':['rival','identity'],'scale':['level','prior','refined']}.get(stage)
    options=fit['arms']|extra
    check(set(options)==set(rows['arms']) and (names is None or
          set(fit['arms'])=={k+s for k in names for s in ('','-cold')}),'roster')
    out={}
    memo={}
    for label,brief in options.items():
        try:
            method=label.removesuffix('-cold')
            cold=method!=label
            suffix='-cold' if cold else ''
            if method!='oracle':
                n=32 if cold else 16
                check(brief['prefix']==m.sig([t['x'][:n],t['y'][:n]]),'selection seal')
            if method=='identity' and stage=='challenge':
                repeat=options['rival'+suffix]
                check(all(brief[k]==repeat[k] for k in BRIEF+('prefix','work')),'replay')
            paid,f=evaluate(brief,block,memo,stats)
            stats.update(releases=1,fit_cpu=brief['cost']['cpu'])
            fields=rows['arms'][label]
            check(set(fields)==({'32'} if cold else {'16','32'}),'deadlines')
            for point,stored in fields.items():
                n=int(point)
                q=grade(t,brief,n,paid,f,goal[-1],stored,stats)
                if method=='oracle':
                    check(np.array_equal(h*f,goal[-1]),'reference')
                desc='fresh' if cold else ('initial' if n==16 else 'held')
                match=sum(x==y for x,y in zip(m.signature(spec,h),m.signature(brief['spec'],stored['head'])))
                check(match<14 or stored['ae']==0,'canonical prediction')
                out[method,desc]=q+[match,int(match==14)]
        except Exception as e:
            raise ValueError(label) from e
    return out


def aggregate(rows):
    check(len(rows)==8 and all(r.keys()==rows[0].keys() for r in rows),'coupling')
    totals={}
    for m0,n in rows[0]:
        totals.setdefault(m0,{})[n]=np.asarray([u[m0,n] for u in rows]).sum(0).tolist()
    return totals


def run(root,buyers,stages):
    report={}
    for b in buyers:
        t=m.read(root,'buy-'+b)
        for stage in stages:
            data=m.read(root,stage+'-'+b)
            scores=m.read(root,'grade-'+stage+'-'+b)
            stats=Counter()
            cells=defaultdict(list)
            for tape,fit,rows in zip(t,data,scores,strict=True):
                try:
                    outcome=unit(tape,fit,rows,stage,stats)
                except Exception as error:
                    raise ValueError((b,stage,tape['g'],tape['k'])) from error
                cells[tape['k']].append(outcome)
            report[stage+'-'+b]=dict(stats=stats,totals={k:aggregate(v) for k,v in cells.items()})
    return dict(fields='ae floor relaxed tail hits exact met reversed tie dot_differs match program'.split(),records=report)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--buyers',nargs='+',default=m.BUYERS)
    ap.add_argument('--stages',nargs='+',default=['base','scale','challenge'])
    args=ap.parse_args()
    print(m.pack(run(args.root,args.buyers,args.stages)).decode())
