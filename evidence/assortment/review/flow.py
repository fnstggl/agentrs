"""Adaptive Static prefix-flow purchase and posterior ranking completion."""
from functools import lru_cache
from math import comb, fsum
from random import Random
import numpy as np

FULL=255
WIDTH=tuple(i.bit_count() for i in range(256))
OPEN=([1]*3,[2]*3)
CHECK=([1,FULL,FULL],[2,FULL,FULL])
WEIGHTS=tuple([0.]+[.5/255+(.5/3/comb(8,n) if n in (2,3,4) else 0.)
                       for n in WIDTH[1:]])


def bits(mask):
    while mask:
        b=mask&-mask
        yield b.bit_length()-1
        mask^=b


def lower(mask):
    v=mask
    while v:
        yield v
        v=(v-1)&mask


def active(path):
    return FULL^sum(1<<i for i in path)


def one(path,menu):
    return next((k for k in path if (1<<k)&menu),None)


def tally(paths,menu):
    hist=[0]*8
    for row in paths:
        k=one(row,menu)
        if k is not None:
            hist[k]+=1
    return hist


def decode(y,c):
    return [int(y[(i+c)%8]) for i in range(8)]


def eligible(paths):
    available={active(p) for p in paths}-{0}
    return sorted((s for s in available if not any(s!=t and s&t==s for t in available)),
                  key=lambda s:(-WIDTH[s],s))


def extend(paths,s,hist):
    assigned=tally(paths,s)
    missing=[j for j,p in enumerate(paths) if active(p)==s]
    if any(h<a or (h and not (1<<i)&s) for i,(h,a) in enumerate(zip(hist,assigned))):
        raise ValueError('inconsistent Static count')
    names=[i for i,(h,a) in enumerate(zip(hist,assigned)) for _ in range(h-a)]
    if len(names)!=len(missing) or not missing or s not in eligible(paths):
        raise ValueError('unresolved earlier edge')
    for j,i in zip(missing,names):
        paths[j].append(i)
        if len(paths[j])==7:
            paths[j].extend(bits(active(paths[j])))


@lru_cache(None)
def loss(m,r,k):
    return fsum(abs(h-k)*comb(r,h)*(m-1)**(r-h) for h in range(r+1))/m**r


@lru_cache(None)
def floor_loss(m,r):
    d,e=divmod(r,m)
    return e*loss(m,r,d+1)+(m-e)*loss(m,r,d)


@lru_cache(None)
def value(m,r,n,g):
    # h of the g newly revealed winners are present in this size-m goal.
    after=fsum(floor_loss(m,r-h)*comb(g,h)*m**h*(n-m)**(g-h)
               for h in range(g+1))/n**g
    return floor_loss(m,r)-after


def next_offer(paths):
    masks=[active(p) for p in paths]
    scores=[]
    for s in eligible(paths):
        group=masks.count(s)
        gain=fsum(WEIGHTS[q]*value(WIDTH[q],sum(q&m==q for m in masks),WIDTH[s],group)
                  for q in lower(s))/12
        scores.append((s,group,gain))
    if not scores:
        return None,[]
    choice=max(scores,key=lambda v:(round(v[2],14),WIDTH[v[0]],v[1],-v[0]))
    return choice[0],scores


def buyer(ask):
    x,y,events=[],[],[]
    paths=[[] for _ in range(6)]
    random=Random(113928136)
    sticky=False
    probe=0
    c=None
    for t in range(32):
        log={'t':t}
        menu=None
        if t<2:
            order=OPEN[t][:]
            log['kind']='opening'
        elif t==2 or (t==3 and probe==1):
            order=CHECK[t-2][:]
            log['kind']='separate'
        elif sticky:
            order=[]
            proposals=0
            while len(order)<3:
                s=sum(1<<i for i in random.sample(range(8),random.randrange(2,6)))
                proposals+=1
                if not order or (s not in order and 0<(s&order[-1])<min(s,order[-1])):
                    order.append(s)
            log['tested_masks']=proposals
            log['kind']='varied'
        else:
            menu,ranking=next_offer(paths)
            if menu is None:
                s=random.randrange(1,256)
                order=[s]*3
                log['kind']='complete'
            else:
                order=[menu]*3
                log.update(kind='flow',offers=ranking)
                forecast=tally(paths,menu)
                r=6-sum(forecast)
                log['forecast']=[forecast[i]+(r/WIDTH[menu] if menu>>i&1 else 0.)
                                 for i in range(8)]
        x.append(order[:])
        events.append(log)
        raw=list(map(int,ask(order[:])))
        if len(raw)!=8 or min(raw)<0 or sum(raw)!=6:
            raise ValueError('reply')
        y.append(raw)
        if t==0:
            c=raw.index(6)
        h=decode(raw,c)
        if t==2:
            extend(paths,FULL,h)
            probe=int(h[0]==6)
        elif t==3 and probe==1:
            sticky=(h[1]==6)
        elif menu is not None:
            extend(paths,menu,h)
    work=dict(orders=len(x),moves=5*len(x),settings=24*len(x),bins=8*len(x),
              scores=sum(len(e.get('offers',())) for e in events),sticky=sticky,
              complete=not sticky and not any(active(p) for p in paths))
    return dict(x=x,y=y,events=events,work=work)


def posterior(paths):
    # Only the portion of the histogram due to undecided voters is random.
    # Its counts have identical binomial marginals on each available item.
    allowed=[active(p) for p in paths]
    missing=[sum(s&m==s for m in allowed) for s in range(256)]
    table=np.zeros((256,7))
    for s in range(1,256):
        table[s]=[WEIGHTS[s]*loss(WIDTH[s],missing[s],n)/12 for n in range(7)]
    best=1-fsum(WEIGHTS[s]*floor_loss(WIDTH[s],missing[s]) for s in range(1,256))/12
    return table,best


def optimise(paths,work):
    if not any(active(p) for p in paths):
        work.update(bayes_bound=1.,expected=1.)
        return paths
    rng=Random(15379046)
    table,bound=posterior(paths)
    delta=np.diff(table,axis=1)
    menus=[np.array(sorted(lower(active(p))),dtype=int) for p in paths]
    live=[j for j in range(6) if len(menus[j])]
    remaining=[list(bits(active(p))) for p in paths]
    def choices(j,seq):
        return np.fromiter((one(seq,s) for s in menus[j].tolist()),int)
    incumbent=-1.
    answer=None
    for start in range(12):
        order=[]
        votes=np.zeros((256,8),int)
        for j in range(6):
            seq=remaining[j][:]
            if start:
                rng.shuffle(seq)
            order.append(seq)
            if j in live:
                votes[menus[j],choices(j,seq)]+=1
        work['starts']+=1
        for _ in range(5):
            changed=False
            visits=live[:]
            if start:
                rng.shuffle(visits)
            for j in visits:
                # Exact single-position conditional optimization on the subset lattice.
                q=menus[j]
                votes[q,choices(j,order[j])]-=1
                agg=np.zeros((256,8))
                agg[q]=delta[q[:,None],votes[q]]*((q[:,None]>>np.arange(8))&1)
                for i in range(8):
                    view=agg.reshape(-1,2,1<<i,8)
                    view[:,1]+=view[:,0]
                dp=[0.]*256
                first=[0]*256
                for a in q.tolist():
                    dp[a],first[a]=min((dp[a^(1<<i)]+agg[a,i],i) for i in bits(a))
                key=active(paths[j])
                seq=[]
                while key:
                    v=first[key]
                    seq.append(v)
                    key^=1<<v
                changed|=seq!=order[j]
                order[j]=seq
                votes[q,choices(j,seq)]+=1
                work['subsets']+=len(q)
                work['updates']+=1
            if not changed:
                break
        quality=1.-fsum(float(table[s,n]) for s in range(1,256)
                        for i,n in enumerate(votes[s]) if s>>i&1)
        if quality>incumbent:
            answer=[p+s for p,s in zip(paths,order)]
            incumbent=quality
        if bound-incumbent<1.e-13:
            break
    work.update(bayes_bound=bound,expected=incumbent)
    return answer


def solve(x,y):
    work=dict(orders=len(x),edges=0,starts=0,updates=0,subsets=0)
    if len(x)!=len(y) or len(x)<2:
        raise ValueError('history')
    c=list(y[0]).index(6)
    evidence={}
    for w,h in zip(x,y):
        s=int(w[-1])
        v=decode(h,c)
        if s in evidence and evidence[s]!=v:
            work['stop']='incompatible final masks'
            return None,work
        evidence[s]=v
    paths=[[] for _ in range(6)]
    try:
        while True:
            s=next((m for m in eligible(paths) if m in evidence),None)
            if s is None:
                break
            extend(paths,s,evidence[s])
            work['edges']+=1
    except ValueError:
        work['stop']='inconsistent flow'
        return None,work
    known={s for s in evidence if sum(tally(paths,s))==6}
    if any(tally(paths,s)!=evidence[s] for s in known):
        work['stop']='inconsistent terminal'
        return None,work
    work['positions']=[len(p) for p in paths]
    answer=optimise(paths,work)
    if any(tally(answer,s)!=v for s,v in evidence.items()):
        work['stop']='unincorporated constraints'
        return None,work
    work['complete']=not any(active(p) for p in paths)
    work['posterior']=len(known)==len(evidence) or all(
        s.bit_count()==1 or s in known for s in evidence)
    return [0,answer],work
