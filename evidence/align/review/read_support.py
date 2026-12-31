"""Independent scalar support traversal, exact reweighting and decision replay."""
import argparse
from collections import Counter
import ctypes as ct
from functools import lru_cache
import itertools
import math
from pathlib import Path
import random
import numpy as np
if __package__:
    from . import read_math as m,read_orders as o
else:
    import read_math as m,read_orders as o
check=m.check


def catalog(x,y,h):
    # Necessary score bounds and independent constant-prefix observations.
    a=np.asarray(x)
    z=h*np.asarray(y)
    valid=(z>=-1).all() and (z<=1+np.minimum(8,np.arange(1,13))).all()
    counts=np.zeros((10,9),dtype=int)
    calibration=0
    for w,v in zip(a,z,strict=True):
        for t,u in enumerate(w):
            if u!=w[0]:
                break
            error=np.abs(np.minimum(np.arange(9),t+1)-v[t])
            counts[u]+=np.where(error>1,1000,error)
            calibration+=9
    choices=[np.flatnonzero(row<1000).tolist() for row in counts]
    if not valid or not all(choices):
        return [],0,calibration
    low=[min(q) for q in choices]
    high=[max(q) for q in choices]
    if not sum(low)<=16<=sum(high):
        return [],0,calibration
    out=[]
    visits=0
    # The prior only orders trial count vectors. Enumeration uses hard bounds.
    def dfs(prefix,total,priority):
        nonlocal visits
        i=len(prefix)
        if len(out)==33:
            return
        visits+=1
        if i==10:
            if total==16:
                out.append((priority,prefix))
        elif total+sum(low[i:])<=16<=total+sum(high[i:]):
            for v in choices[i]:
                if total+v<=16:
                    dfs(prefix+[v],total+v,priority-math.lgamma(v+1)-math.log(2)*counts[i,v])
    dfs([],0,0.)
    cases=[v for _,v in sorted(out,key=lambda t:-t[0])] if len(out)<33 else [high]
    return cases,visits,calibration


class Solver:
    def __init__(self,library):
        self.fn=ct.CDLL(str(Path(library).resolve())).audit_support
        p=ct.c_void_p
        n=ct.c_int
        self.fn.argtypes=[n,p,p,p,n,n,p,n,p,ct.c_uint64]
        self.fn.restype=n
        self.cost=Counter()
        self.out=np.empty((150000,8),dtype=np.int32)

    def collect(self,words,answers,cap=1500000):
        x=np.ascontiguousarray(words,dtype=np.int32)
        y=np.ascontiguousarray(answers,dtype=np.int32)
        check(x.shape==y.shape==(len(x),12) and 2<=len(x)<=32 and x.min()>=0 and
              x.max()<10 and np.abs(y).max()<=9,'support inputs')
        rows=[]
        for key,h in itertools.product(range(10),(1,-1)):
            pred=(x==key)*h
            if np.max(np.abs(y-pred))<=1:
                rows.append((2,h,*[key]*8))
        for sign in (1,-1):
            cases,_,_=catalog(x,y,sign)
            for policy in (0,1):
                for available in cases:
                    lim=np.asarray(available,dtype=np.int32)
                    stats=np.zeros(3,dtype=np.uint64)
                    n=self.fn(len(x),x.ctypes.data,y.ctypes.data,lim.ctypes.data,sign,policy,
                              self.out.ctypes.data,len(self.out),stats.ctypes.data,cap)
                    self.cost.update(trees=1,nodes=int(stats[0]),words=int(stats[1]),stages=int(stats[2]))
                    if n<0:
                        self.cost.update(censored=1)
                        return None
                    rows.extend((policy,sign,*v) for v in self.out[:n].tolist())
        check(len(rows)==len(set(rows)) and len(rows)>0,'support')
        return np.array(rows,dtype=np.int16)


def predict(refs,x):
    x=np.asarray(x)
    f=np.empty((len(refs),*x.shape),dtype='i2')
    bank=np.flatnonzero(refs[:,0]!=2)
    for sub in np.array_split(bank,max(1,math.ceil(len(bank)/128))):
        if len(sub):
            f[sub]=m.batch(refs[sub,0,None],refs[sub,2:],x)
    indicator=refs[:,0]==2
    f[indicator]=x==refs[indicator,2,None,None]
    return f*refs[:,1,None,None]


def spec(row):
    i,h,*p=map(int,row)
    return [p[0],[]] if i==2 else [[i]*8,p]


def score(rows,x,y):
    f=predict(rows,x)
    diffs=np.abs(f-y)
    check(diffs.max()<=1,'invalid traversal leaf')
    losses=(diffs==1).sum((1,2))
    prior=np.where(rows[:,0]==2,np.where(rows[:,2]==0,1.,1/18),1/(2*45**8))
    mass=np.ldexp(prior,-losses.astype('i4'))
    return f,losses,mass


class Stream:
    def __init__(self,seed):
        self.state=seed

    def take(self):
        s=self.state
        s^=s>>12
        s^=(s<<25)&((1<<64)-1)
        s^=s>>27
        self.state=s
        return ((s*0x2545F4914F6CDD1D)>>32)&0xffffffff

    def pick(self,n):
        return (self.take()*n)>>32

    def sample(self,w):
        q=(self.take()+.5)/4294967296
        for k,v in enumerate(w):
            q-=v
            if q<0:
                return k
        return len(w)-1


def reduced(rows,weight,size):
    cumulative=weight.cumsum()
    if len(rows)<=size:
        return rows,weight/float(cumulative[-1])
    indices=np.searchsorted(cumulative,cumulative[-1]*(np.arange(size)+.5)/size,side='right')
    ix,count=np.unique(indices,return_counts=True)
    return rows[ix],count.astype(float)/size


def design(rows,w,n):
    stream=Stream(17985723+37*n)
    trials=1 if len(rows)==1 else 176
    i,j=np.tril_indices(len(rows),-1)
    weights=2*w[i]*w[j]
    best=-1.
    top=None
    mutations=0
    for attempt in range(trials):
        if attempt<84:
            order=[stream.pick(10) for _ in range(12)]
            model=rows[stream.sample(w)]
            if attempt%3 and model[0]!=2:
                start=stream.pick(5)
                order[start:start+8]=[m.PAIRS[p][1-stream.pick(2)] for p in model[2:]]
        else:
            order=top[:]
            changes=1+stream.pick(3)
            mutations+=changes
            for _ in range(changes):
                value=stream.pick(10)
                order[stream.pick(12)]=value
        f=predict(rows,[order])[:,0]
        if len(rows)==1:
            gap=0.
        else:
            diff=f[i]-f[j]
            overlap=np.exp2(-.5*(diff*diff).sum(1))
            overlap[(np.abs(diff)>2).any(1)]=0
            gap=float((weights*(1-overlap)).cumsum()[-1])
        if gap>best+1e-14:
            best=gap
            top=order
            flags=f
    counts=np.zeros((12,17),dtype=np.int64)
    for p,t in zip(flags,w):
        counts[np.arange(12),p+8]+=int(1e9*t+.5)
    return top,best,m.sig(counts.ravel().tolist()),mutations


@lru_cache(maxsize=1)
def synthetic():
    r=Stream(4951057)
    words=[]
    for _ in range(96):
        w=[]
        for i in range(22):
            w.append(w[-1] if i and r.pick(5)==0 else r.pick(10))
        words.append(w)
    return np.asarray(words)


def project(peak,rows,w,x,y):
    if len(rows)==1:
        return peak,None
    options=np.vstack((peak,rows))
    paid=predict(options,x)*options[:,1,None,None]
    h=np.where((paid*y).sum((1,2))<0,-1,1)
    f=predict(options,synthetic()).reshape(len(options),-1)
    vote=np.zeros((f.shape[1],17))
    columns=np.arange(f.shape[1])
    for values,v in zip(f[1:],w):
        vote[columns,values+8]+=v
    loss=[]
    for a,b,w0 in zip(f,h,options[:,1]):
        v=vote[columns,a*b*w0+8]
        loss.append(float(v.cumsum()[-1]/len(v)))
    chosen=0
    for k,v in enumerate(loss):
        if v>loss[chosen]+1e-12:
            chosen=k
    return options[chosen],[loss[0],loss[chosen]]


def verify_model(model,x,y,hard):
    spec0=model['spec']
    f=m.simulate(spec0,x)*model['sign']
    diff=np.abs(f-y)
    excess=int(np.clip(diff-1,0,None).sum())
    check((not hard or not excess) and excess==model['excess'] and
          int((diff>0).sum())+12*excess==model['loss'],'candidate support')


def probability(entry):
    mode,p=entry['spec']
    prior=1/(2*45**8) if p else 1. if mode==0 else 1/18
    return math.ldexp(prior,-entry['loss'])


def near(a,b):
    return math.isclose(a,b,rel_tol=2e-10,abs_tol=0.)


def signs(info,x,y):
    fields=info['work']
    cnt=len(x)
    checks=0
    for k in range(10):
        pred=x==k
        for h in (1,-1):
            checks+=int((np.abs(y-h*pred)<=1).all())
    trials=cal=count=0
    for tag,h in (('+',1),('-',-1)):
        cases,steps,k=catalog(x,y,h)
        nb=33 if len(cases)==1 and sum(cases[0])>16 else len(cases)
        trials+=steps
        cal+=k
        count+=nb
        log=info['signed'][tag]
        check(log['count_cases_seen']==nb and log['relaxed']==(nb==33),'counts')
    check(checks==info['keys'] and fields['control_ticks']==240*cnt and
          fields['observations']==24*cnt and fields['calibration_ticks']==cal
          and fields['count_vectors']==count and fields['count_trials']==trials,'counters')
    check(info['complete']==(not any(any(t['cuts']) for t in info['signed'].values())),'cuts')
    check(fields['exact_leaves']==sum(t['skip']+t['edit'] for t in info['signed'].values()),
          'leaves')
    if info['complete']:
        check(info['candidates']==fields['exact_leaves']+checks,'complete support')


def audited(info,x,y,choice):
    signs(info,x,y)
    work=info['work']
    check(info['hard'] and info['candidates']>=1 and not work['walk_ticks']%x.size,
          'feasible claims')
    verify_model(info['peak'],x,y,True)
    check(near(probability(info['peak']),info['mass']*info['top_weight']),'peak mass')
    nr=info['representatives']
    query=choice is not None
    size=96 if query else 256
    check(1<=nr<=min(size,info['candidates']),'size')
    if query:
        count=1 if nr==1 else 176
        check(work['probes']==count and work['predictions']==(count+1)*nr and
              work['forward_ticks']==12*(count+1)*nr and
              work['comparisons']==nr*(nr-1)//2*count,'forecast costs')
    else:
        verify_model(info['selected'],x,y,True)
        estimates=nr+1 if nr>1 else 0
        predictions=96*nr if nr>1 else 0
        check(work['projections']==estimates and work['predictions']==predictions
              and work['forward_ticks']==22*(predictions+96*estimates)
              and work['aux_ticks']==x.size*estimates,'projection costs')


def model(row,loss):
    return dict(spec=spec(row),sign=int(row[1]),loss=int(loss),excess=0)


def full_check(rows,info,x,y,choice,stats,census=None):
    query=choice is not None
    if len(rows)>1:
        # The support shrinks monotonically. Discovery order can change
        # because new words also update the leading-run count scores.
        ordering={}
        for h in (1,-1):
            cases,_,_=catalog(x,y,h)
            ordering[h]={tuple(z):k for k,z in enumerate(cases)}
        def key(j):
            law,h,*p=map(int,rows[j])
            if law==2:
                return 0,p[0],-h
            index=ordering[h].get(tuple(m.MATCH[p].sum(0)),0)
            return 1,-h,law,index,*p[::-1]
        rows=rows[sorted(range(len(rows)),key=key)]
    _,loss,weight=score(rows,x,y)
    total=math.fsum(weight)
    best=weight.argmax()
    hist={k:Counter() for k in ['skip+','edit+','skip-','edit-','zero','other']}
    for (law,h,key,*_),l in zip(rows,loss):
        k=(('skip','edit')[law]+('+' if h>0 else '-')) if law<2 else ('other' if key else 'zero')
        hist[k][str(int(l))]+=1
    if census:
        check(census['complete'] and census['by_loss']==hist and
              census['candidates']==len(rows) and near(census['mass'],total)
              and near(census['top_weight'],max(weight)/total),'census')
        stats.update(censuses=1)
    if not info['complete']:
        check(info['candidates']<=len(rows) and info['mass']<=total*(1+1e-10),'subsample')
        stats.update(truncated=1,missing=len(rows)-info['candidates'])
        return
    check(len(rows)==info['candidates'] and near(info['mass'],total)
          and near(info['top_weight'],max(weight)/total),'posterior mass')
    check(info['peak']==model(rows[best],loss[best]),'peak nomination')
    for (h,tag) in ((1,'+'),(-1,'-')):
        for law,k in enumerate(('skip','edit')):
            check(np.count_nonzero((rows[:,0]==law)&(rows[:,1]==h))==info['signed'][tag][k],'law counts')
    reps,weights=reduced(rows,weight,96 if query else 256)
    check(len(reps)==info['representatives'],'reduced')
    if query:
        word,sep,sig,mutations=design(reps,weights,len(x))
        check(word==choice and sig==info['forecast'] and near(sep,info['separation']) and
              mutations==info['work']['mutations'],'acquisition')
        stats.update(forecasts=1,multi=int(len(reps)>1))
    else:
        win,risks=project(rows[best],reps,weights,x,y)
        check(spec(win)==info['selected']['spec'] and int(win[1])==info['selected']['sign']
             and ((risks is None and info['estimated'] is None) or
                  np.allclose(risks,info['estimated'],atol=2e-12,rtol=1e-12)),'agreement')
        stats.update(projected=1,multi_projected=int(len(reps)>1),
                     moved=int(info['peak']!=info['selected']))


def active(t,rows,summary):
    totals=Counter()
    x=np.asarray(t['x'])
    y=np.asarray(t['y'])
    candidates={}
    sizes=[]
    for n,event in enumerate(t['events']):
        stream=random.Random(482003+n)
        w=t['x'][n]
        check(event['purchase']==n+1 and event['before']==t['seals'][n],'active lock')
        if n<13:
            if n<2:
                word=[n]*12
                label='opening'
            elif n<10:
                word=[n]*8+stream.sample([u for u in range(10) if u!=n],4)
                label='count'
            else:
                word=stream.sample(range(10),10)+stream.choices(range(10),k=2)
                label='spread'
            check(event['method']==label and w==word,'schedule')
            summary.update(simple=1)
            continue
        info=event['inference']
        check(info['limit']==(1500000 if n<16 else 4000000) and event['method']=='separation','policy')
        totals.update(info['work'])
        if n==16:
            candidates[n]=rows
        try:
            audited(info,x[:n],y[:n],w)
            full_check(rows,info,x[:n],y[:n],w,summary)
        except Exception as err:
            raise ValueError(('purchase',n+1)) from err
        sizes.append(len(rows))
        good=(np.abs(predict(rows,x[n:n+1])-y[n])<=1).all((1,2))
        rows=rows[good]
    sizes.append(len(rows))
    candidates[32]=rows
    totals.update(requests=32,moves=448,responses=384)
    check(dict(totals)==t['work'],'buy bill')
    return candidates,sizes


def run(root,solver):
    counts=Counter()
    profile={}
    for buyer in m.BUYERS:
        cases={}
        purchases=m.read(root,'buy-'+buyer)
        issues=m.read(root,'challenge-'+buyer)
        censuses=m.read(root,'census-'+buyer)
        for j,(t,fit,census) in enumerate(zip(purchases,issues,censuses,strict=True)):
            key=f"{t['g']}/{t['k']}"
            o.verify(t)
            check(t['sha']==fit['sha']==census['sha'],'census link')
            x=np.array(t['x'])
            y=np.array(t['y'])
            begin=13 if buyer=='active' else 32
            rows=solver.collect(x[:begin],y[:begin])
            check(rows is not None,'checker exceeded cap')
            try:
                if buyer=='active':
                    available,sizes=active(t,rows,counts)
                else:
                    available={32:rows}
                    sizes=[len(rows)]
                for n,arm in ((16,'rival'),(32,'rival-cold')):
                    output=fit['arms'][arm]
                    info=output['work']
                    stats=census['caps'][str(n)]
                    check(output['spec']==info['selected']['spec'] and info['limit']==20000000
                          and stats['prefix']==output['prefix'],'selection')
                    m.eligible(stats['cost'])
                    signs(stats,x[:n],y[:n])
                    audited(info,x[:n],y[:n],None)
                    counts.update(fits=1)
                    if n in available:
                        full_check(available[n],info,x[:n],y[:n],None,counts,stats)
                if t['k'] in m.LAWS[3:]:
                    cases[key]=sizes
            except Exception as e:
                raise ValueError((buyer,key)) from e
        profile[buyer]=cases
    return dict(summary=counts,traversal=solver.cost,compatible=profile)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('library',type=Path)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=p.parse_args()
    print(m.pack(run(args.root,Solver(args.library))).decode())
