"""Independent stabilizer enumeration and public-evidence deployment reconstruction."""
from collections import Counter
from functools import lru_cache
from itertools import permutations,combinations
from math import factorial,comb,perm
import numpy as np
from bitcost.review.frontier import fit_line
if __package__:
    from . import calendar_read as m,stages
else:
    import calendar_read as m,stages

check=m.check
LIMITS=(4,8,16,32)
ORDER=sorted(range(24),key=lambda i:(i.bit_count()>1,i))
FIELDS=('random','mutations','null_mutations','duplicate_elite','reranked',
        'schedule_predictions','relation_tests')
RANK=np.array([8*(i%8)+(i//8) for i in range(64)],np.uint8)
BITS=np.array([(1<<(i%8))|(1<<(i//8)) for i in range(64)],np.uint16)


def symbolic(w):
    return [ORDER.index(i>>3)*8+(i&7) for i in w]


def decode(v):
    return [[int(v[ORDER.index(i)]&7),int(v[ORDER.index(i)]>>3)] for i in range(24)]


@lru_cache(None)
def cycles(free):
    result=Counter()
    for p in permutations(range(free)):
        fixed=sum(i==j for i,j in enumerate(p))
        pairs=sum(i<j and p[j]==i for i,j in enumerate(p))
        result[fixed,pairs]+=1
    return result


@lru_cache(None)
def suffix(directed,used,twins,n):
    # Burnside over the pointwise stabilizer of the indexed prefix.
    # The only allowed permutations on used vertices swap unresolved
    # twins (identical incident job sets). Others permute unused vertices.
    answer=0
    for j in range(twins+1):
        for (fixed,cycles2),mult in cycles(8-used).items():
            f=used-2*j+fixed
            pairs=f*(f-1) if directed else comb(f,2)+cycles2+j
            answer+=mult*comb(twins,j)*pairs**n
    q,r=divmod(answer,(2**twins)*factorial(8-used))
    check(not r,'suffix orbit count')
    return q


@lru_cache(None)
def branches(directed,used,mask):
    # Work through all labelled edges, quotienting by the stabilizer
    # before assigning a canonical child. The stage ordering is lexicographic.
    options=Counter()
    visible=[j for j in range(used) if mask>>j&1]
    for i,j in (permutations if directed else combinations)(range(8),2):
        arc=[i,j]
        mark=mask
        for b in visible:
            if ((b in arc) != (b-1 in arc)):
                mark^=1<<b
                if b in arc:
                    arc[arc.index(b)]=b-1
        unseen=[v for v in arc if v>=used]
        arc=[v if v<used else used+unseen.index(v) for v in arc]
        if not directed and len(unseen)==2:
            mark|=1<<(used+1)
        options[(*arc,used+len(unseen),mark)]+=1
    a=perm(8,used)//(1<<mask.bit_count())
    rows=[]
    for (i,j,h,q),num in sorted(options.items()):
        check(a*num==perm(8,h)//(1<<q.bit_count()),'edge mass')
        rows.append((i+8*j,h,q))
    return rows


@lru_cache(None)
def table(directed):
    number=np.zeros(2304,int)
    lookup=np.zeros((2304,56,3),np.uint8)
    multiplicity=np.zeros(2304,np.int64)
    pending=[(0,0)]
    while pending:
        u,t=pending.pop()
        code=u*256+t
        if number[code]:
            continue
        rows=branches(directed,u,t)
        number[code]=len(rows)
        lookup[code,:len(rows)]=rows
        multiplicity[code]=perm(8,u)//(1<<t.bit_count())
        pending.extend((h,q) for _,h,q in rows)
    return number,lookup,multiplicity


def signatures(v):
    a,b=np.triu_indices(24,1)
    masks=BITS[v]
    sig=(masks[:,a]&masks[:,b])!=0
    return len(set(map(bytes,np.packbits(sig,axis=1))))


class Frontier:
    def __init__(self,lib,y):
        self.lib=lib
        self.directed=y[2]-y[0]<135
        self.kind='Handoff' if self.directed else 'Coupled'
        self.controls=[] if self.directed else [('Lane',i) for i in range(5)]+[('Serial',0)]
        self.labels=np.zeros((1,24),np.uint8)
        self.info=np.zeros((1,2),np.uint8)
        self.width=0
        self.high=1
        self.stats=Counter()
        self.decoded=[0,16,88 if self.directed else 160]
        self.head=fit_line(self.decoded,y)

    def evaluate(self,labels,words):
        return stages.table(self.lib,RANK[labels],words,self.kind)

    def grow(self):
        number,lookup,mult=table(self.directed)
        self.blocked=Counter()
        while True:
            code=self.info[:,0].astype(int)*256+self.info[:,1]
            if self.width==24:
                break
            sizes=number[code]
            count=int(sizes.sum())
            self.stats.update(expansion_profiles=len(code))
            if count>200000:
                self.stats.update(deferred_arcs=count)
                self.blocked.update(expansion_profiles=len(code),deferred_arcs=count)
                break
            # Each child gets a contiguous interval in parent order.
            ends=np.cumsum(sizes)
            ids=np.arange(count)
            p=ends.searchsorted(ids,side='right')
            local=ids-(ends-sizes)[p]
            child=lookup[code[p],local]
            self.labels=self.labels[p]
            self.labels[:,self.width]=child[:,0]
            self.info=child[:,1:].copy()
            self.width+=1
            self.high=max(self.high,count)
            self.stats.update(introductions=1,materialized_arcs=count)
        self.mult=mult[code]
        self.prob=self.mult/self.mult.sum()

    def summary(self):
        n=24-self.width
        keys,mults=np.unique(self.info[:,0].astype(int)*256+self.info[:,1],return_counts=True)
        canonical=sum(int(num)*suffix(self.directed,int(u)//256,(int(u)&255).bit_count(),n)
                      for u,num in zip(keys,mults))
        labelled=int(self.mult.sum())*56**n*(1 if self.directed else 2**self.width)
        behavior=canonical if self.directed else None
        count=0
        if not self.directed and n==0 and len(self.labels)<=8192:
            behavior=signatures(self.labels)
            count=276*len(self.labels)
        return dict(peak=self.high,introduced=self.width,survivors=len(self.labels),canonical=canonical,
                    behaviors=behavior,analysis_comparisons=count,labeled_worlds=labelled,
                    conditional=True,retained=26*len(self.labels),controls=len(self.controls))

    def state(self):
        data=m.canonical([self.kind,self.width,self.decoded,self.head,self.controls,self.high])
        state=self.labels.tobytes()+self.info.tobytes()+self.prob.tobytes()+data
        return dict(channels=self.width,retained=len(self.labels),stored=len(state),state=m.sha(state))

    def design(self,event,n):
        bill=Counter()
        if not self.directed and n==3:
            check(event['role']=='profile' and event['word']==[5,8,17,34,67,132],'lane')
            return bill
        rows=len(self.labels)
        same=rows==1
        if not self.directed and self.width==24 and 1<rows<=1024:
            same=signatures(self.labels)==1
            bill.update(signature_comparisons=276*rows)
        if same or (self.controls and n>=9):
            check(event['role']=='calibrate' and event['word']==([7]*10 if n%2 else []),'calibration')
            return bill
        check(event['role']=='adaptive' and len(event['word'])==10,'adaptive')
        ns=rows if rows<=640 and self.width==24 and self.mult.min()==self.mult.max() else 640
        u,v,null,dups,reranked,work,tests=event['work']
        check((u,v)==((512,512) if ns<32 else (1280,1920)) and event['sample']==ns
              and 0<=null<=v and 0<=dups<=u+v and 1<=reranked<=12 and work==(u+v)*ns+rows*reranked
              and tests==comb(self.width,2)*ns,'proposal budget')
        bill.update(dict(zip(FIELDS,event['work'])))
        bill.update(design_samples=ns)
        return bill

    def observe(self,w,y,event):
        check(all((z>>3)<self.width for z in w),'available assignment')
        z=self.evaluate(self.labels,[w])[0]
        mass=np.bincount(z,weights=self.prob)
        support=np.flatnonzero(mass>0)
        err=abs(y[-1]-(self.head[0]+self.head[1]*support))
        j=err.argmin()
        chosen=int(support[j])
        self.stats.update(profile_predictions=len(self.controls))
        self.controls=[(k,u) for k,u in self.controls if
                       m.total(event['word'],k,m.NORMAL,u)==chosen]
        keep=z==chosen
        self.labels=self.labels[keep]
        self.info=self.info[keep]
        self.decoded.append(chosen)
        self.head=fit_line(self.decoded,y)
        self.stats.update(filter_predictions=len(z),discarded=len(z)-len(self.labels),refits=1,
                          warning=int(err[j]>.42))
        entropy=-sum(p*np.log2(p) for p in mass if p>0)
        check((event['introduced'],event['assigned'],event['before'],event['after'],event['outcomes'])
              ==(self.width,chosen,len(z),len(self.labels),len(support)),'support')
        check(abs(event['entropy']-entropy)<1e-8 and abs(event['mass']-mass[chosen])<1e-8
              and abs(event['deviation']-err[j])<1e-8 and self.head==event['head']
              and event['controls']==len(self.controls),'observation')

    def proposal(self,x):
        if self.controls:
            law,bit=self.controls[0]
            return dict(kind=law,bit=bit,v=m.NORMAL),Counter()
        if self.width==24 and len(self.labels)==1:
            return dict(kind=self.kind,bit=0,v=decode(self.labels[0])),Counter()
        rng=np.random.default_rng(392019)
        choices=self.labels[rng.choice(len(self.labels),1024,p=self.prob)]
        if self.width<24:
            a,b=divmod(rng.integers(56,size=(1024,24-self.width)),7)
            b=b+(b>=a)
            if not self.directed:
                a,b=np.minimum(a,b),np.maximum(a,b)
            choices[:,self.width:]=a+8*b
        raw=rng.integers(192,size=(320,24),dtype=np.int32)
        sizes=rng.integers(14,21,size=320,dtype=np.int32)
        proxy=[w[:n].tolist() for w,n in zip(raw,sizes)]
        check(np.all(self.evaluate(choices,x)==np.array(self.decoded)[:,None]),'sampled constraints')
        p=self.evaluate(choices,proxy)
        hist=np.array([np.bincount(labels,minlength=321) for labels in p])
        def utility(values):
            return hist[np.arange(320)[:,None],values].sum(0)
        ranking=utility(p)
        best=choices[ranking.argmax()]
        value=int(ranking.max())
        work=Counter(samples=1024,synthetic_words=320,unique_draws=len(set(map(bytes,choices))),
             medoid_matches=value,accepted=0,considered=1024,edits=0,constraint_calls=0,incompatible=0)
        edges=np.array([a+8*b for a,b in (permutations if self.directed else combinations)(range(8),2)])
        for _ in range(8):
            i,j=np.where(best[:,None]!=edges[None,:])
            trial=np.tile(best,(len(i),1))
            trial[np.arange(len(i)),i]=edges[j]
            valid=self.evaluate(trial,x)==np.array(self.decoded)[:,None]
            good=valid.all(0)
            calls=len(i)+int(valid[:-1].cumprod(0).sum())
            work.update(edits=len(i),constraint_calls=calls,incompatible=int((~good).sum()),
                        considered=int(good.sum()))
            if not good.any():
                break
            allowed=trial[good]
            rank=utility(self.evaluate(allowed,proxy))
            if rank.max()<=value:
                break
            value=int(rank.max())
            best=allowed[rank.argmax()]
            work.update(accepted=1)
        work.update(polished_matches=value,synthetic_predictions=(work['considered']+len(choices))*320)
        return dict(kind=self.kind,bit=0,v=decode(best)),work


def challenge(lib,row,fit):
    x,y=m.evidence(row,'challenge')
    events=row['data']['events']
    check(x[:3]==m.THREE and [e['role'] for e in events[:3]]==['commission']*3 and
          [(e['prior'],e['word']) for e in events]==list(enumerate(x)),'purchase roles')
    obs=[z*(1 if y[0]>0 else -1) for z in y]
    words=list(map(symbolic,x))
    f=Frontier(lib,obs[:3])
    if y[0]<0 and not f.directed:
        f.controls[-1]=('Invert',0)
    costs=m.tariff(x)
    paid=dict(selected_family=f.kind,actions=costs['actions'],readings=32,settings=costs['fields'],
              duration=costs['duration'],jobs=costs['jobs'])
    calls={}
    buyer=Counter()
    for n in range(3,33):
        if n==32:
            check(dict(**paid,**buyer,**f.stats,**f.summary())==row['data']['work'],'buyer totals')
        f.grow()
        if n in LIMITS:
            spec,extra=f.proposal(words[:n])
            full=f.stats.copy()
            full.update(extra)
            if n==4:
                reuse=full.copy()
            else:
                reuse=f.stats.copy()
                reuse.subtract(old)
                reuse.update(extra)
            old=f.stats.copy()
            old.subtract(f.blocked)
            calls[n]=dict(spec=spec,state=f.state(),full=full,reuse=reuse)
            if n>=16:
                ledger=f.summary()
                rec=fit['caps'][str(n)]
                check(dict(**full,**ledger,decoded=f.decoded)==rec['bill'],'fit bill')
                check(all(spec[k]==rec['models']['challenge'][k] for k in spec),'selection')
                calls[n].update(worlds=ledger['labeled_worlds'],canonical=ledger['canonical'],
                      decoded=f.decoded.copy())
        if n<32:
            buyer.update(f.design(events[n],n))
            f.observe(words[n],obs[:n+1],events[n])
    return calls
