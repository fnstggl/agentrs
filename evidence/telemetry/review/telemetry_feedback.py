"""Check pre-answer forecasts from regenerated graph multiplicities."""
from functools import lru_cache
from fractions import Fraction
from math import comb,log
from collections import Counter
from pathlib import Path
import gzip
import json
import sys
import numpy as np
if __package__:
    from . import telemetry_weights as stats,telemetry_orders as orders
else:
    import telemetry_weights as stats,telemetry_orders as orders
s,require=stats.s,stats.require


def mt64(seed):
    """MT19937-64 reference recurrence for the fixed integration sample."""
    cap=(1<<64)-1
    state=[seed]
    for i in range(1,312):
        prev=state[-1]
        state.append((6364136223846793005*(prev^(prev>>62))+i)&cap)
    i=0
    low=(1<<31)-1
    while True:
        joined=(state[i]&~low)|(state[(i+1)%312]&low)
        v=state[(i+156)%312]^(joined>>1)
        if joined&1:
            v^=0xB5026F5AA96619E9
        state[i]=v
        i=(i+1)%312
        v^=(v>>29)&0x5555555555555555
        v^=(v<<17)&0x71D67FFFEDA60000
        v^=(v<<37)&0xFFF7EEE000000000
        yield v^(v>>43)


@lru_cache(None)
def quadrature():
    r=mt64(2904731001)
    def draw(n):
        return (n*next(r))>>64
    words=[]
    for j in range(256):
        value=0
        word=[]
        for _ in range(24):
            n=2+draw(4)
            change=0
            while change.bit_count()<n:
                change|=1<<draw(16)
            value=change^(value if not j%2 else 0)
            word.append(value)
        words.append(word)
    return words


@lru_cache(512)
def rate(posted,edges):
    return sum(s.flatten(s.clean(quadrature(),edges,posted)))/6144


@lru_cache(1)
def outcomes():
    # A matrix per positive quota. Columns are possible future success
    # count pairs. Every row sums to one for its nuisance hypothesis.
    likelihood=[]
    for k in range(9):
        choices=[]
        for u,v in s.HEADS:
            vals=[comb(k,h)*comb(8-k,l)*v**h*(100-v)**(k-h)*u**l*(100-u)**(8-k-l)
                  for h in range(k+1) for l in range(9-k)]
            require(sum(vals)==100**8,'quota support')
            choices.append(vals)
        likelihood.append(np.array(choices,dtype=float)/100**8)
    return likelihood


@lru_cache(65536)
def amounts(counts):
    a,b,c,d=counts
    mass=[(100-u)**a*u**b*(100-v)**c*v**d for u,v in s.HEADS]
    den=sum(mass)
    u=sum(i*w for w,(i,j) in zip(mass,s.HEADS))/(100*den)
    v=sum(j*w for w,(i,j) in zip(mass,s.HEADS))/(100*den)
    return den,u,v


def allocation(w,x,y,posted,edges):
    positive=w['max_mass']>=.9
    k=w['positive_quota']
    require(positive==(k!=-1),'quota trigger')
    if not positive:
        require(w['goal_rate']==w['quota_exclusions']==0,'quota disabled')
        return 0.
    require(0<=k<=8 and type(k) is int,'quota')
    require(sum(s.clean([w['word']],edges,posted)[0])==k,'quota realization')
    p=rate(posted,tuple(edges))
    require(w['goal_rate']==p,'integration rate')
    a,b,c,d=s.bins(s.flatten(s.clean(x,edges,posted)),s.flatten(y))
    prior=np.array([(100-u)**a*u**b*(100-v)**c*v**d for u,v in s.HEADS],dtype=object)
    prior=np.array([v/sum(prior) for v in prior])
    prices=np.array(s.HEADS)/100.
    losses=[]
    for likelihood in outcomes():
        m=prior[:,None]*likelihood
        mean=(prices.T@m)/m.sum(axis=0)
        residual=prices[:,:,None]-mean[None,:,:]
        error=((residual**2)*m[:,None,:]).sum(axis=(0,2))
        losses.append(float(error@[1-p,p]))
    gap=losses[k]-min(losses)
    require(gap<1e-13,'posterior risk')
    return gap


@lru_cache(1)
def incidence():
    # Two uint64 planes for the 120 pairs. All 16-bit changes fit.
    indices=np.arange(65536)
    out=np.zeros((2,65536),dtype=np.uint64)
    for j,m in enumerate(s.PAIRS):
        out[j//64,(indices&m)==m]|=np.uint64(1<<(j%64))
    return out


def paths(rows,graphs):
    encoded=[sum(stats.PAIR_BITS[m] for m in edges) for _,edges,_ in graphs]
    a=np.array([m%2**64 for m in encoded],np.uint64)[:,None]
    b=np.array([m>>64 for m in encoded],np.uint64)[:,None]
    posted=np.array([t[0] for t in graphs])[:,None]
    refs=np.zeros((len(graphs),len(rows)),np.uint16)
    result=[]
    low,high=incidence()
    for samples in np.asarray(rows,dtype=np.uint16).T:
        change=samples^refs
        z=((low[change]&a)|(high[change]&b))!=0
        result.append(z)
        refs=np.where(posted&~z,refs,samples)
    return np.stack(result,axis=2)


@lru_cache(8)
def kernel(width):
    # Probability of each observed prefix given each ideal bit pattern.
    patterns=np.arange(1<<width)
    hamming=np.array([v.bit_count() for v in range(1<<width)])
    d=hamming[patterns[:,None]^patterns[None,:]]
    return .06**d*.94**(width-d)


def predict(x,y,w,graphs):
    require(w['bank']==sum(m for _,_,m in graphs)==448,'multiplicity')
    z=paths(x+[w['word']],graphs)
    observed=np.asarray(y,dtype=bool)
    events=z[:,:-1]
    h=(events&observed).sum(axis=(1,2))
    u=events.sum(axis=(1,2))
    hits=int(observed.sum())
    coeff=[]
    weights=[]
    max_joint=float('-inf')
    for (mode,edges,m),count,both in zip(graphs,u.tolist(),h.tolist(),strict=True):
        require(type(m) is int and m>0,'particle')
        odds,off,on=amounts((8*len(y)-hits-count+both,hits-both,count-both,both))
        ll=log(odds)+log(stats.prior(mode,edges)/18)-8*len(x)*log(100)
        max_joint=max(max_joint,ll)
        coeff.append((off,on))
        weights.append(m/448)
    require(max_joint<=w['max_log_joint']+1e-10,'missed sampled graph')
    a,b=np.array(coeff).T
    p=np.array(weights)@np.where(z[:,-1],b[:,None],a[:,None])
    sign=(a>b)
    ideal=z[:,-1]^sign[:,None]
    codes=ideal@(1<<np.arange(8))
    entropy=[]
    for i in range(1,9):
        n=1<<i
        a0=np.bincount(codes%n,weights=weights,minlength=n)@kernel(i)
        entropy.append(float(-a0@np.log(a0)))
    return p,entropy,int(sum(a==b))


def audit(folder,banks):
    tapes=s.read(folder,'tapes-rival')
    reports=Counter()
    charged=Counter()
    worst=Counter()
    used={}
    counts=Counter()
    for key,row in tapes.items():
        words,labels=orders.verify(row)
        require(len(row['log'])==30,'orders')
        for n,item in enumerate(row['log'],2):
            w=item['work']
            x,y=words[:n],labels[:n]
            require(w['word']==words[n] and s.sha([x,y,words[n],w])==item['before'],'chronology')
            digest=s.sha([x,y])
            require(used.setdefault(digest,item['before'])==item['before'],'repeat')
            charged.update(stats.work(w,'buy'))
            errors=stats.posterior(x,y,w,True)
            errors['quota_gap']=allocation(w,x,y,*w['highest_mass'])
            p,h,ties=predict(x,y,w,banks[digest])
            errors['forecast']=max(abs(p-w['p']))
            errors['entropy']=max(abs(np.asarray(h)-w['joint_entropy']))
            require(errors['forecast']<1e-10,('forecast',key,n,errors))
            require(errors['entropy']<1e-10,('entropy',key,n,ties,errors))
            for field,gap in errors.items():
                worst[field]=max(worst[field],gap)
            reports.update(dict(words=1,frames=8,particles=448,tied_heads=ties,
                          quota=int(w['positive_quota']>=0),confirmation_tests=w['confirmation_tests']))
            counts[str(w['positive_quota'])]+=1
    require(set(banks)==set(used),'matching banks')
    return dict(tapes=s.sha(list(tapes.values())),banks=s.sha(banks),unique=len(banks),
                work=charged,summary=reports,quota=counts,max_error=worst,
                cost=s.timing(v['cost'] for v in tapes.values()))


if __name__=='__main__':
    bank,*rest=sys.argv[1:]
    folder=Path(rest[0]) if rest else Path('telemetry')
    print(s.canonical(audit(folder,json.loads(gzip.decompress(Path(bank).read_bytes())))).decode())
