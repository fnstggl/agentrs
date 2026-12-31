"""Independent anonymous-prefix enumeration and integer observation checks."""
from collections import Counter
from math import factorial
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import meter as m,read_stages as batch
else:
    import meter as m,read_stages as batch

check=m.check
FAC=np.array([factorial(i) for i in range(7)],np.int64)
SLOTS=np.arange(6,dtype=np.uint8)
LIMITS=(4,8,16,32)
FIELDS=('initial','mutants','null_mutants','duplicate_elite','reranked','word_predictions','pair_tests')


def fit_line(raw,y):
    # Preserve floating-point order for byte commitments and separately
    # compare both coefficients with exact normal equations.
    u=np.array(raw,float)
    v=np.array(y,float)
    z=u-u.mean()
    slope=(z@(v-v.mean())+(1 if v[0]>0 else -1))/(1+z@z)
    head=[float(v.mean()-slope*u.mean()),float(slope)]
    a,b,d=m.rational(raw,list(y))
    check(abs(head[0]-a/d)<1e-10 and abs(head[1]-b/d)<1e-10,'calibration')
    return head


def constrained(raw,y):
    # Evaluate the interior and each edge of the feasible rectangle.
    x=np.asarray(raw,float)
    n=len(x)
    a,b,c,d=x.sum(),y.sum(),x@x,x@y
    slope=(n*d-a*b)/(n*c-a*a)
    cost=[]
    def offer(f,h):
        f=max(24,min(40,f))
        h=max(.9,min(1.1,h))
        cost.append(float(np.sum((y-f-h*x)**2)))
    offer((b-slope*a)/n,slope)
    for f in (24,40):
        offer(f,(d-a*f)/c)
    for h in (.9,1.1):
        offer((b-a*h)/n,h)
    return min(cost)


def select(x,y,first=False):
    s=1 if y[0]>0 else -1
    u=np.array(y)*s
    mode='Raw' if s>0 else 'Reverse'
    profiles=[(constrained([m.bit_count(w,'Level',m.NORMAL,j) for w in x],u),
               'Level' if j else mode,j) for j in range(16)]
    if first:
        check(x==m.FOUR[:3],'anchors')
        v=min(profiles)[0]
        a,b=[constrained([0,9,h],u) for h in (90,108)]
        check(abs(min(a,b)-v)>=.18 and (abs(a-b)>=.18 or min(a,b)>=v),
              'sample requires separate guard')
        profiles.extend([(a,'Delta',0),(b,'Trend',0)])
    return min(profiles)[1:]


def support_masses(free,width):
    # One factor for each remaining class capacity. A permutation of
    # completely fresh classes is unobservable.
    den=FAC[free].prod(1)*FAC[(free==6).sum(1)]
    check(width>=10 and den.min()>0,'enumeration size')
    q=float(factorial(36-width))/den
    return q/q.sum()


def total_completions(free,width):
    den=FAC[free].prod(1)*FAC[(free==6).sum(1)]
    d,mass=np.unique(den,return_counts=True)
    return sum(int(n)*(factorial(36-width)//int(j)) for j,n in zip(d,mass))


class Frontier:
    def __init__(self,lib,law,y):
        self.lib=lib
        self.law=law
        self.tab=np.zeros((1,36),np.uint8)
        self.free=np.full((1,6),6,np.uint8)
        self.width=0
        self.high=1
        self.stats=Counter()
        self.decoded=[0,9,90 if law=='Delta' else 108]
        self.head=fit_line(self.decoded,y)

    def grow(self):
        self.blocked=Counter()
        while self.width<36:
            # Each partial row can add a channel to any occupied
            # non-full class or the next unused name.
            open_count=6-(self.free==6).sum(1)
            choices=(SLOTS<=open_count[:,None])&(self.free>0)
            n=int(choices.sum())
            self.stats.update(examined_arcs=choices.size)
            if n>120000:
                self.stats.update(deferred_arcs=n)
                self.blocked=Counter(examined_arcs=choices.size,deferred_arcs=n)
                break
            i,j=np.where(choices)
            self.tab=self.tab[i]
            self.tab[:,self.width]=j
            self.free=self.free[i]
            self.free[np.arange(n),j]-=1
            self.width+=1
            self.high=max(self.high,n)
            self.stats.update(introductions=1,materialized_arcs=n)
        self.weights=support_masses(self.free,self.width)

    def record(self):
        return dict(peak=self.high,channels=self.width,retained=len(self.tab),
                    worlds=total_completions(self.free,self.width),conditional=1,
                    tables=len(self.tab)*42)

    def state(self):
        info=[self.law,self.width,self.decoded,self.head]
        raw=self.tab.tobytes()+self.free.tobytes()+self.weights.tobytes()
        return dict(channels=self.width,retained=len(self.tab),
               stored=len(raw)+len(m.canonical(info+[self.high])),state=m.sha(raw+m.canonical(info)))

    def observe(self,word,y,event):
        check(all((t>>4)<self.width for t in word),'unseen assignment')
        z=batch.table(self.lib,self.tab,[word],self.law)[0]
        mass=np.bincount(z,weights=self.weights)
        support=np.flatnonzero(mass>0)
        cost=np.abs(self.head[0]+self.head[1]*support-y[-1])
        i=int(cost.argmin())
        chosen=int(support[i])
        keep=z==chosen
        self.tab=self.tab[keep]
        self.free=self.free[keep]
        self.decoded.append(chosen)
        self.head=fit_line(self.decoded,y)
        self.stats.update(filtered=len(z),discarded=len(z)-len(self.tab),refits=1,
                          filter_margins=int(cost[i]>.8))
        entropy=-sum(p*np.log2(p) for p in mass if p>0)
        check((event['channels'],event['assigned'],event['before'],event['after'],event['levels'])
              ==(self.width,chosen,len(z),len(self.tab),len(support)),'support')
        check(abs(event['entropy']-entropy)<1e-8 and abs(event['mass']-mass[chosen])<1e-8
              and abs(event['deviation']-cost[i])<1e-8 and self.head==event['meter'],'observation')

    def proposal(self,x):
        # One exposure of each posterior state for small full supports,
        # otherwise draws with replacement. Only public surrogate words.
        charge=Counter()
        if self.width==36 and len(self.tab)==1:
            return self.tab[0].tolist(),charge
        rng=np.random.default_rng(770338)
        if self.width==36 and len(self.tab)<=1024:
            choices=self.tab
        else:
            draw=rng.choice(len(self.tab),1024,p=self.weights)
            choices=self.tab[draw]
            for j,p in enumerate(self.free[draw]):
                label=np.repeat(SLOTS,p)
                choices[j,self.width:]=rng.permutation(label)
        raw=rng.integers(576,size=(256,24),dtype=np.int32)
        sizes=rng.integers(18,25,size=256,dtype=np.int32)
        words=[w[:n].tolist() for w,n in zip(raw,sizes)]
        check(np.all(batch.table(self.lib,choices,x,self.law)==np.array(self.decoded)[:,None]),
              'sampled support')
        pred=batch.table(self.lib,choices,words,self.law)
        counts=np.array([np.bincount(ids,minlength=265) for ids in pred])
        def scores(z):
            return counts[np.arange(256)[:,None],z].sum(0)
        pay=scores(pred)
        best=choices[pay.argmax()].copy()
        first=value=int(pay.max())
        charged=Counter(samples=len(choices),design_words=len(words),
                unique_draws=len(set(map(bytes,choices))),medoid_matches=value,accepted=0,
                considered=len(choices),swaps=0,constraint_calls=0,incompatible=0)
        for j in range(8):
            a,b=np.tril_indices(36,-1)
            mask=best[a]!=best[b]
            a,b=a[mask],b[mask]
            trial=np.tile(best,(len(a),1))
            idx=np.arange(len(a))
            trial[idx,a],trial[idx,b]=best[b],best[a]
            reply=batch.table(self.lib,trial,x,self.law)
            valid=reply==np.array(self.decoded)[:,None]
            keep=valid.all(0)
            calls=np.sum(np.vstack([np.ones((1,len(a)),int),valid[:-1].cumprod(0)]))
            charged.update(swaps=len(a),constraint_calls=int(calls),incompatible=int(sum(~keep)),
                           considered=int(sum(keep)))
            if not np.any(keep):
                break
            good=trial[keep]
            rank=scores(batch.table(self.lib,good,words,self.law))
            if rank.max()<=value:
                break
            best=good[rank.argmax()]
            value=int(rank.max())
            charged.update(accepted=1)
        charged.update(polished_matches=value,
                       synthetic_predictions=(charged['considered']+len(choices))*len(words))
        return best.tolist(),charged


def design(event,width,rows,n):
    if rows==1:
        check(event['role']=='calibrate' and event['word']==([15,0]*5 if n%2 else []),
              'calibration')
        return Counter()
    check(event['role']=='query' and len(event['word'])==10,'adaptive')
    sample=rows if width==36 and rows<=512 else 512
    starts,steps=(512,512) if sample<32 else (1536,2048)
    u,v,null,dups,reranked,work,tests=event['work']
    check(event['sample']==sample and (u,v)==(starts,steps) and 0<=null<=steps and
          0<=dups<=starts+steps and 1<=reranked<=16 and work==(u+v)*sample+reranked*rows and
          tests==width*(width-1)//2*sample,'proposal bill')
    return Counter(dict(zip(FIELDS,event['work'])),sampled_for_design=sample)


def challenge(lib,row,fit):
    x,y=m.evidence(row,'challenge')
    q=row['data']
    events=q['events']
    kind,_=select(x[:3],y[:3],True)
    check(kind==q['work']['commissioned'] and len(events)==32 and
          [(e['prior'],e['word']) for e in events]==list(enumerate(x)) and
          all(e['role']=='commission' for e in events[:3]),'opening')
    costs=m.tariff(x)
    bill=dict(guard=0,meter_profiles=18)
    paid=dict(**bill,commissioned=kind,actions=costs['actions'],readings=32,settings=costs['fields'])
    calls={}
    if kind not in m.LAWS[3:]:
        check(q['work']==paid and all(e['role']=='constant' and e['word']==[j%16]*10
              for j,e in enumerate(events[3:])),'static sequence')
        for n in LIMITS:
            label,level=select(x[:n],y[:n])
            spec=dict(kind=label,level=level,v=list(range(6))*6)
            state=dict(stored=len(kind),state=m.sha(kind.encode()),channels=0,retained=0)
            calls[n]=dict(spec=spec,state=state,full=Counter(guard=0,meter_profiles=34),
                          reuse=Counter(meter_profiles=16) if n>4 else Counter(guard=0,meter_profiles=34))
    else:
        u=[abs(z) if i==0 else z*(1 if y[0]>0 else -1) for i,z in enumerate(y)]
        f=Frontier(lib,kind,u[:3])
        buying=Counter()
        old=Counter()
        for n in range(3,33):
            if n==32:
                check(f.width==36,'finished')
            f.grow()
            if n in LIMITS:
                v,choice=f.proposal(x[:n])
                full=Counter(f.stats)
                full.update(choice)
                full.update(bill)
                if n==4:
                    carried=full.copy()
                else:
                    carried=f.stats.copy()
                    carried.subtract(old)
                    carried.update(choice)
                old=f.stats.copy()
                old.subtract(f.blocked)
                spec=dict(kind=kind,v=v,level=0)
                calls[n]=dict(spec=spec,state=f.state(),full=full,reuse=carried,worlds=f.record()['worlds'])
                if n>=16:
                    check(f.width==36 and len(f.tab)==f.record()['worlds'],'complete')
                    calls[n].update(support=f.tab.copy(),decoded=f.decoded.copy())
                    check(dict(**full,**f.record(),decoded=f.decoded)==fit['caps'][str(n)]['bill'],
                          'fit counts')
            if n<32:
                buying.update(design(events[n],f.width,len(f.tab),n))
                f.observe(x[n],u[:n+1],events[n])
        check(dict(**paid,**buying,**f.stats,**f.record())==q['work'],'paid counters')
    for n in (16,32):
        models=fit['caps'][str(n)]
        actual=models['models']['challenge']
        check(all(actual[a]==b for a,b in calls[n]['spec'].items()),'deployment choice')
        if kind not in m.LAWS[3:]:
            check(calls[n]['full']==Counter(models['bill']),'constant counters')
    return calls
