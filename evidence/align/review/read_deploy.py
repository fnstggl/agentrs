"""Verify hypotheses from charged observations and score integer programs afresh."""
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
SEARCH={'library':(1,2048),'random':(6,4096),'smooth':(6,4096),'support':(6,4096)}
BRIEF=('spec','sha','raw','nodes','cells','bytes','charge')


def signed_error(raw,y):
    y=np.asarray(y,dtype=np.int32)
    difference=np.abs(raw[:,None]*np.array([1,-1])[:,None,None]-y)
    sq=(difference**2).sum((2,3))
    sign=sq.argmin(1)
    error=difference[np.arange(len(raw)),sign]
    return np.column_stack([sq.min(1),(error>1).sum((1,2)),
                            np.clip(error-1,0,None).sum((1,2))])


def terminal(method,brief,x,y,true,stats):
    work=brief['work']
    indicators=(x[None,:,:]==np.arange(10)[:,None,None]).astype('i2')
    losses=signed_error(indicators,y).tolist()
    check(work['keys']==losses,'indicator losses')
    winner=min(range(10),key=lambda j:(losses[j][1]!=0,losses[j][0],j))
    if method=='keys' or losses[winner][1]==0:
        check(brief['spec']==[winner,[]] and set(work)=={'keys'},'indicator fallback')
        return
    starts,steps=SEARCH[method]
    z=np.array(work['terminal'])
    check(z.shape==(starts*2,14) and z.dtype.kind=='i' and
          np.array_equal(z[:,0],np.arange(2).repeat(starts)) and
          np.all((0<=z[:,1:9])&(z[:,1:9]<45)),'terminal shapes')
    check(np.all((0<=z[:,13])&(z[:,13]<steps))
          and (np.all(z[:,12]==0) if method in ('library','random') else
              np.all((z[:,13]<z[:,12])&(z[:,12]<=steps))),'reported counters')
    forecasts=m.batch(z[:,0,None],z[:,1:9],x)
    errors=signed_error(forecasts,y)
    check(np.array_equal(errors,z[:,9:12]),'terminal loss')
    ranking=[(int(b>0),s+12*e,i) if method=='support' else (0,s,i)
             for i,(s,b,e) in enumerate(errors)]
    index=min(ranking)[2]
    check(work['chosen']==index and work['proposed']==steps*starts*2 and
          brief['spec']==[[int(z[index,0])]*8,z[index,1:9].tolist()],'chosen')
    truth=np.array([true[0][0],*true[1]]) if true[1] else np.full(9,-1)
    found=(z[:,:9]==truth).all(1)
    legal=errors[:,1]==0
    stats.update(terminals=len(z),reported_trials=steps*starts*2,flat=int(z[:,13].sum()),
                 accepted=int(z[:,12].sum()),banks=1,truth_available=int(found.any()),
                 legal_available=int(legal.any()),legal_selected=int(legal[index]),
                 truth_selected=int(found[index]))


def verify_fit(brief,t,method,n,true,stats):
    xs,ys=t['x'][:n],t['y'][:n]
    check(brief['prefix']==m.sig([xs,ys]),'selection seal')
    spec,work=brief['spec'],brief['work']
    if method=='old':
        check(spec==[0,[]] and work=={},'old graph')
    elif method in ('keys',*SEARCH):
        terminal(method,brief,np.array(xs),np.array(ys),true,stats)


def load(brief):
    m.valid(brief['spec'])
    costs,p=brief['spec']
    vm=Program.load(brief['raw'])
    data=vm.dump().encode()
    check(data==brief['raw'].encode() and m.sig(data)==brief['sha'],'byte identity')
    arrays=[op[2] for op in vm.ops if op[0]=='gather']
    charge=len(vm.ops)+sum(map(len,arrays))+sum(op[4] for op in vm.ops if op[0]=='repeat')
    check([brief[k] for k in ('charge','bytes','nodes','cells')]==
          [charge,len(data),len(vm.ops),len(vm.initial)],'bytecode price')
    head=tuple(max(j,0) for j in range(-9,10))
    tables=[table for j,q in enumerate(p) for table in ((head,head) if q in p[:j] else (tuple(m.MATCH[q]),head,head))]
    check(vm.initial==(0,)*len(p) and arrays==tables,'position definitions')
    return vm


def evaluate(t,brief,goal,memo,stats):
    digest=brief['sha']
    if digest not in memo:
        vm=load(brief)
        n=len(t['x'])
        extra=np.tile(np.arange(10)[:,None],(1,goal.shape[1]))
        words=np.concatenate((np.pad(t['x'],((0,0),(0,goal.shape[1]-12))),extra,goal))
        f=m.simulate(brief['spec'],words)
        check(np.array_equal(f,batch(vm,words)),'integer recurrence')
        for j in (0,n+2,len(words)-1):
            check(vm.run(words[j].tolist())==f[j].tolist(),'scalar')
        stats.update(executed=1,scalar=3,ticks=words.size)
        memo[digest]=brief,f[:n,:12],f[-len(goal):]
    old,paid,features=memo[digest]
    check(all(old[k]==brief[k] for k in BRIEF),'metadata')
    return paid,features


def summary(f,head,gold):
    pred=f*head
    hit=pred==gold
    z=np.bincount((17*f.astype(int)+gold+8).ravel(),minlength=9*17).reshape(9,17)
    return dict(floor=int(f.size-z.max(1).sum()),exact=int(hit.all(1).sum()),hits=int(hit.sum()),
        tail=int(hit[:,-6:].sum()),mask=np.packbits(hit).tobytes().hex(),
        feature=m.sig(f.astype('<i2').tobytes()),prediction=m.sig(pred.astype('<i2').tobytes()))


def grade(t,brief,n,paid,f,gold,stored,stats,extra=()):
    y=np.array(t['y'][:n],dtype=np.int32).reshape(n,12)
    e=np.array(paid[:n],dtype=np.int32)
    cost=m.total(brief['cost'],*extra,stored['fee'])
    m.eligible(stored['execution'])
    positive=int(((e-y)**2).sum())
    negative=int(((e+y)**2).sum())
    h=1 if positive<=negative else -1
    residual=np.abs(h*e-y)
    ok=m.eligible(cost) and t['ok']
    rebuilt=summary(f,h,gold)
    rebuilt.update(ok=ok,artifact=brief['sha'],prefix=m.sig([t['x'][:n],t['y'][:n]]),
                   head=h,q=rebuilt['hits']/gold.size if ok else 0.)
    for k,v in rebuilt.items():
        check(m.pack(v)==m.pack(stored[k]),('grade',k))
    stats.update(grades=1,head_cpu=stored['fee']['cpu'],execution_cpu=stored['execution']['cpu'],
                 ties=int(positive==negative),missed=int(not ok))
    stats['max_kib']=max(stats['max_kib'],cost['kib'])
    stats['max_cpu']=max(stats['max_cpu'],cost['cpu'])
    return [rebuilt['hits'] if ok else 0,rebuilt['exact'],rebuilt['tail'],rebuilt['floor'],
            int((residual>1).sum()),min(positive,negative),int(rebuilt['q']>=.95),int(h<0)]


def unit(t,fit,rows,stage,stats,bank):
    spec,h=o.verify(t)
    goals=m.goals(t['g'])
    gold=m.simulate(spec,goals)*h
    check(t['sha']==fit['sha']==rows['sha'] and rows['gold']==m.sig(gold.astype('<i2').tobytes())
          and rows['goal']==m.sig(goals.astype('<i4').tobytes()),'link')
    m.eligible(rows['cost'])
    extra=rows['extras']
    if stage=='base':
        names={'old','keys',*SEARCH}
        check(set(extra)=={'oracle'} and extra['oracle']['spec']==spec,'privileged')
    else:
        check(not extra,'unexpected comparator')
        names={'rival','identity'} if stage=='challenge' else None
    options=fit['arms']|extra
    check(set(options)==set(rows['arms']) and (names is None or
          set(fit['arms'])=={k+s for k in names for s in ('','-cold')}),'roster')
    out={}
    memo={}
    for label,brief in options.items():
        try:
            method=label.removesuffix('-cold')
            cold=method!=label
            if method!='oracle':
                verify_fit(brief,t,method,32 if cold else 16,spec,bank[label])
            if method=='identity':
                repeat=options[label.replace('identity','rival')]
                check(all(brief[k]==repeat[k] for k in BRIEF+('prefix','work')),'replay')
            paid,f=evaluate(t,brief,goals,memo,stats)
            stats.update(releases=1,fit_cpu=brief['cost']['cpu'])
            fields=rows['arms'][label]
            check(set(fields)==({'32'} if cold else {'16','32'}),'deadlines')
            fixed=(brief['spec']==spec)
            if not fixed and (not brief['spec'][1] or len(set(brief['spec'][0]))==1):
                m.separator(spec,brief['spec'])
                stats.update(witnesses=1)
            for point,stored in fields.items():
                n=int(point)
                z=grade(t,brief,n,paid,f,gold,stored,stats)
                clean=np.asarray(t['y'][:n])-m.noise(t['g'])[:n]
                wrong=int((paid[:n]*stored['head']!=clean).sum())
                if fixed and stored['head']==h:
                    check(wrong==0 and stored['hits']==gold.size,'reference')
                desc='fresh' if cold else ('initial' if n==16 else 'held')
                out[method,desc]=z+[int(fixed),wrong,int(z[4]==0)]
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
            bank=defaultdict(Counter)
            for tape,fit,rows in zip(t,data,scores,strict=True):
                try:
                    outcome=unit(tape,fit,rows,stage,stats,bank)
                except Exception as error:
                    raise ValueError((b,stage,tape['g'],tape['k'])) from error
                cells[tape['k']].append(outcome)
            report[stage+'-'+b]=dict(stats=stats,banks={k:v for k,v in bank.items() if v},
                    totals={k:aggregate(v) for k,v in cells.items()})
    return dict(fields='hits exact tail floor support_errors sse met reversed reference clean_paid_errors legal'.split(),
                records=report)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--buyers',nargs='+',default=m.BUYERS)
    ap.add_argument('--stages',nargs='+',default=['base','challenge'])
    args=ap.parse_args()
    print(m.pack(run(args.root,args.buyers,args.stages)).decode())
