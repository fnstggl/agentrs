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
BASE='old keys neutral library random peak pool local reverse'.split()


def load(brief):
    spec=brief['spec']
    m.valid(spec)
    key,rows=spec
    vm=Program.load(brief['raw'])
    data=vm.dump().encode()
    check(data==brief['raw'].encode() and m.sig(data)==brief['sha'],'byte identity')
    arrays=[op[2] for op in vm.ops if op[0]=='gather']
    charge=len(vm.ops)+sum(map(len,arrays))+sum(op[4] for op in vm.ops if op[0]=='repeat')
    check([brief[k] for k in ('charge','bytes','nodes','cells')]==
          [charge,len(data),len(vm.ops),len(vm.initial)],'bytecode price')
    tables=[]
    if rows:
        tables.extend([tuple(i//2 for i in range(22)),(0,)*20+(-1,1)])
        tables.extend(dict.fromkeys(tuple(int(j not in (a,b)) for j in range(11)) for a,b,c in rows))
        first=[tuple(r[j] for r in rows)+(0,) for j in (0,1)]
        tables.extend(first)
        tables.append((1,0,-1,0,0,0,-1,0,1))
        mode=tuple(abs(r[2]) for r in rows)+(0,)
        if mode not in first:
            tables.append(mode)
    flips=[int(r[2]<0) for r in rows] if rows else [int(i==key) for i in range(10)]
    tables.append(tuple((i+flips[i//2])%2 for i in range(20))+(1,1))
    check(vm.initial==((10,)+(0,)*20 if rows else ()) and arrays==tables,'tables')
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
    stream[:,1::2]=np.where(v>0,21,20)
    return u,v,stream,n,d


def evaluate(brief,block,memo,stats):
    digest=brief['sha']
    if digest not in memo:
        vm=load(brief)
        u,v,stream,n,d=block
        _,f=m.trajectory(brief['spec'],u,y=v)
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
    cells=np.bincount(((f+1)*3+z+1).ravel(),minlength=9).reshape(3,3)
    loss=(np.arange(3)[:,None]-np.arange(3))**2
    relaxed=int((cells@loss).min(axis=1).sum())
    floor=int((z*z+f*f).sum()-2*abs((z*f).sum()))
    score=int((d*d).sum())
    check(0<=relaxed<=floor<=score,'floor')
    return dict(floor=floor,relaxed=relaxed,exact=int((d==0).all(1).sum()),
             hits=int((d==0).sum()),neutral=int((f==0).sum()),sse=score,
             tail=int((d[:,-6:]**2).sum()),error=np.packbits(np.r_[d==1,d==2]).tobytes().hex(),
             feature=m.sig(f.astype('i1').tobytes()),prediction=m.sig(p.astype('i1').tobytes()))


def grade(t,brief,n,paid,f,z,stored,stats,extra=()):
    y=np.asarray(t['y'][:n],dtype=int).reshape(n,12)
    e=paid[:n]
    cost=m.total(brief['cost'],*extra,stored['fee'])
    m.eligible(stored['execution'])
    pos,neg=(int(((y-q*e)**2).sum()) for q in (1,-1))
    h=1 if pos<=neg else -1
    ok=m.eligible(cost) and t['ok']
    r=summary(f,h,z)
    r.update(ok=ok,artifact=brief['sha'],prefix=m.sig([t['x'][:n],t['y'][:n]]),
             head=h,q=1-r['sse']/(4*z.size) if ok else 0.)
    for k,v in r.items():
        check(m.pack(v)==m.pack(stored[k]),('grade',k))
    stats.update(grades=1,head_cpu=stored['fee']['cpu'],execution_cpu=stored['execution']['cpu'],
                 ties=int(pos==neg),missed=int(not ok))
    stats['max_kib']=max(stats['max_kib'],cost['kib'])
    stats['max_cpu']=max(stats['max_cpu'],cost['cpu'])
    return [r['sse'] if ok else z.size*4,r['floor'],r['relaxed'],r['tail'],r['hits'],
            r['exact'],r['neutral'],int(r['q']>=.95),int(h<0),int(pos==neg)]


def behavior(spec,h):
    """Canonical local prediction, absorbing the shared sign and ignoring unused inputs."""
    key,rows=spec
    if not rows:
        return tuple(('constant',-h if i==key else h) for i in range(10))
    def norm(a,b,c):
        if c==0:
            return ('neutral',)
        if abs(c)>=3:
            return ('single',a if abs(c)==3 else b,h if c>0 else -h)
        return (abs(c),min(a,b),max(a,b),h if c>0 else -h)
    return tuple(norm(*row) for row in rows)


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
        names=['rival','identity'] if stage=='challenge' else None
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
            if method=='reverse' or (method=='identity' and stage=='challenge'):
                repeat=options[('pool' if method=='reverse' else 'rival')+suffix]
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
                match=sum(x==y for x,y in zip(behavior(spec,h),behavior(brief['spec'],stored['head'])))
                check(match<10 or stored['sse']==0,'canonical prediction')
                out[method,desc]=q+[match,int(match==10)]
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
    return dict(fields='sse floor relaxed tail hits exact neutral met reversed tie match program'.split(),records=report)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--buyers',nargs='+',default=m.BUYERS)
    ap.add_argument('--stages',nargs='+',default=['base','challenge'])
    args=ap.parse_args()
    print(m.pack(run(args.root,args.buyers,args.stages)).decode())
