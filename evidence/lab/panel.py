"""C11. Development curves. Use identical practice branches and common fresh queries."""
from dataclasses import replace,asdict
import json
import numpy as np
from .schema import require,Decision
from .worlds.pairs import twins
from .worlds.bench import press,READ,STOP
from .oracle import support
from .deploy import Challenge,matched
from .run import episode,digest
from .policy import features,Margins
from .rollout import Agent,Trace
from .reader import Reader
from .cost import Meter
from .value_audit import weights
from .simulate import Model
from .core import zero,update,backward
from .heads import act,actor_backward
from .adapter import batch
from .train import Adam
from .judge import grade
from .baselines import suite,association,scripts

CAPS=(0,1,2,4,8,16)
STAGES=(0,100,1000,10000)


def fast(table,cases):
    return grade(table,cases),0


def boards(seed,n):
    rng=np.random.default_rng(seed)
    for j in range(n):
        pair=twins(seed+j,hidden=bool(j%2))
        yield pair,int(rng.integers(2))


def archive(seed,n,meter):
    """Every press gets a read and stop fork. Both fit from the same prefix."""
    from .forks import clone
    rows=[]
    for pair,k in boards(620000000+seed*10000,n):
        b=Challenge(pair[k],support(pair),2)
        start=b.reset()
        for j in range(6):
            a=clone(b)
            post,_=a.step(press(j))
            answers=[]
            for command in (STOP,READ):
                c=clone(a)
                last,_=c.step(command)
                r=Reader()
                r.begin(start)
                r.extend(last,slice(-1,None))
                t=r.export(last)
                c.commit(t)
                answers.append((t,dict(c.cases())))
            common=answers[1][1]
            q0,q1=[grade(t,list(common.items())) for t,d in answers]
            rows.append((start,j,post,last,q0,q1))
    meter.add('training',steps=n*18,readings=n*6,fees=n*210,fits=n*12,calls=n*12)
    return rows


def tensors(rows):
    n=len(rows)
    def frame(i):
        a=np.eye(9,dtype=np.float32)[[j if i==0 else 6 for _,j,*_ in rows]]
        views=[r[2*i] for r in rows]
        v=batch(views)
        def label(r):
            start,j,post,last,q0,q1=r
            lamp=dict(last.items)[start.goal.handle][-1]
            return [1-i,0 if i==0 else lamp,(1+q1-.03-.005*(1-i))/2,q0]
        target=np.array(list(map(label,rows)),np.float32)
        return (v,None,a,None,np.ones(n,bool),None,target)
    return Trace([frame(0),frame(1)],np.array([r[5] for r in rows]),None,[],n,[],[])


def paired_update(w,rows,trace,meter,epochs=2):
    # Exact gradient at a prefix of the expected return for a press then
    # READ vs STOP. Other logits masked for this paired practice objective.
    opt=Adam(w)
    deltas=np.array([r[5]-r[4] for r in rows],np.float32)
    for _ in range(epochs):
        for offset in range(0,len(rows),96):
            ix=slice(offset,offset+96)
            n=len(deltas[ix])
            h=zero(n)
            rec=[]
            prev=None
            for i in range(2):
                frame=trace.frames[i]
                inp=tuple(x[ix] for x in frame[0])
                h,z,cache=update(w,h,inp,prev)
                mask=inp[-1].copy()
                mask[:,6 if i==0 else 0:8 if i==0 else 6]=False
                mask[:,7]=False
                p,_,ac=act(w,h,z,mask)
                rec.append((p,ac,cache))
                prev=frame[2][ix]
            p0,p1=rec[0][0],rec[1][0]
            pp=p0[::6,:6]
            take=p1[:,6]
            net=deltas[ix]-.03
            u=(take*net-.005).reshape(-1,6)
            v=(pp*u).sum(1)
            # Six identical starts per board, one copy carries the root term.
            s0,s1=np.zeros_like(p0),np.zeros_like(p1)
            s0[::6,:6]=pp*(v[:,None]-u)
            s0[::6,8]=p0[::6,8]*v
            s1[:,6]=-pp.ravel()*take*(1-take)*net
            s1[:,8]=-s1[:,6]
            g={k:np.zeros_like(z) for k,z in w.items()}
            dh=zero(n)
            for (_,ac,cache),ds in zip(reversed(rec),(s1,s0)):
                a,b=actor_backward(w,g,ac,ds/(n//6),np.zeros(n,np.float32))
                dh=backward(w,g,cache,a+dh,b)
            opt.apply(w,g)
            meter.add('training',calls=n*2,updates=1)


class Rolling(Agent):
    """Two-command training applied in a receding window."""
    def __init__(self,w,est):
        super().__init__(w)
        self.est=est

    def begin(self,v):
        super().begin(v)
        self.start=v
        self.used=set()
        self.measured=False

    def choose(self,v):
        d,p=super().choose(v)
        cost=dict(zip(v.legal,v.prices))
        scores={STOP:0.}
        if not self.measured:
            gross=self.est.value(features(self.start,replace(v,remaining=1),READ))
            scores[READ]=gross-cost[READ]/1000
            if v.remaining>=2:
                for j in range(6):
                    if j not in self.used:
                        a=press(j)
                        pred=self.est.value(features(self.start,replace(v,remaining=2),a))
                        scores[a]=pred-(cost[a]+cost[READ])/1000
        a=max(scores,key=lambda a:(scores[a],a==STOP,p[v.legal.index(a)]))
        self.last=np.eye(9,dtype=np.float32)[[v.legal.index(a)]]
        return Decision(a,d.forecasts),[float(x==a) for x in v.legal]

    def update(self,row):
        super().update(row)
        a=row.decision.command
        if a[0]==0:
            self.used.add(a[1][0])
        self.measured|=a==READ


def prepared(folder,seed,k,limit=512):
    w=weights(folder,seed,k)
    m=Meter()
    n=min(k,limit)
    rows=archive(seed,n,m)
    m.tick('training')
    bills={'archive':asdict(m.bill())}
    m=Meter()
    model=Model(w)
    rec={k:v.copy() for k,v in w.items()}
    if rows:
        data=tensors(rows)
        model.fit(data,m,epochs=4)
    else:
        model.counts[:]=1
    m.tick('training')
    bills['model']=asdict(m.bill())
    m=Meter()
    if rows:
        paired_update(rec,rows,data,m)
    m.tick('training')
    bills['recurrent']=asdict(m.bill())
    m=Meter()
    bank=scripts([(association(rows[i][0]),[t[5]-t[4] for t in rows[i:i+6]])
                  for i in range(0,len(rows),6)])
    m.add('training',updates=int(n>0))
    m.tick('training')
    bills['scripts']=asdict(m.bill())
    m=Meter()
    est=Margins()
    if n:
        x=[]
        for start,j,post,last,q0,q1 in rows:
            x.append((features(start,start,press(j)),q1-q0))
            x.append((features(start,post,READ),q1-q0))
        est.fit(x)
        m.add('training',updates=1)
    m.tick('training')
    bills['value']=asdict(m.bill())
    controls=suite(bank,model,Meter(),seed)
    return dict(**controls,original=Agent(w),recurrent=Agent(rec),value=Rolling(w,est)),dict(practice=n,bills=bills)


def compare(seed,k,arms,info,n=16,caps=CAPS):
    cases=[]
    totals={a:Meter() for a in arms}
    for i,(pair,side) in enumerate(boards(720000000+seed*1000,n)):
        records={}
        for cap in caps:
            for name,agent in arms.items():
                if name=='random':
                    agent.seed=seed*1000+i
                m=totals[name]
                m.start=Meter().start
                if hasattr(agent,'meter'):
                    agent.meter=m
                records[cap,name]=episode(Challenge(pair[side],support(pair),cap),agent,m,scorer=fast)
        values=dict(zip(records,matched(list(records.values()))))
        common=set.intersection(*(set(dict(r['grading'])) for r in records.values()))
        for cap in caps:
            result={}
            for name in arms:
                r=records[cap,name]
                seq=''.join(str(json.loads(s)['payload']['pre']['legal'].index(
                    json.loads(s)['payload']['decision']['command'])) for s in r['steps'])
                result[name]=[values[cap,name],r['cost'],seq,r['state'][:16]]
            cases.append(dict(i=i,hidden=bool(i%2),cap=cap,common=len(common),scores=result))
    return dict(seed=seed,k=k,structural='untested',**info,cases=cases,
                work={k:asdict(v.bill()) for k,v in totals.items()})


if __name__=='__main__':
    import sys
    for seed in range(int(sys.argv[2]),int(sys.argv[3])):
        for k in STAGES:
            print(json.dumps(compare(seed,k,*prepared(sys.argv[1],seed,k)),separators=(',',':')),flush=True)
