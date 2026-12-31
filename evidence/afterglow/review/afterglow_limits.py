"""Analytical checks and development-independent synthetic experiments."""
import math
from fractions import Fraction
from itertools import product,permutations
import json,time,resource
import numpy as np

NOISE = .8
OPEN = [[31]*6,[31]*5+[1023]]
GRID=np.array(list(product(range(1,4),repeat=5)),np.int16)
PERMS=np.array(list(permutations(range(5))),np.int16)
RALL=np.array(list(product(*[[i for i in range(5) if i!=j] for j in range(5)])),np.int16)
B=np.array([[(i>>j)&1 for j in range(5)] for i in range(32)],np.int16)


def scaled_inverses(d):
    """Sum of 120 / orbit size over five labelled columns in a d-symbol alphabet."""
    total=0
    for blocks in ((5,),(4,1),(3,2),(3,1,1),(2,2,1),(2,1,1,1),(1,)*5):
        ways=math.perm(d,len(blocks))//math.prod(math.factorial(blocks.count(j)) for j in set(blocks))
        orbit=math.prod(math.factorial(b) for b in blocks)
        total+=ways*(120//orbit)**2
    return total


def allowance(n):
    """Exact expected number of orbit-ambiguous rows and recovery limits."""
    # n free ticks. Conditional on N visits, each of five input column codes
    # is an independent uniform N-bit word. Calls in OPEN distinguish none.
    def numer(k):
        d=2**k
        return math.prod(range(d-4,d+1)) if d>=5 else 0
    # Count assignments by adding one preset at a time.
    def count(f):
        factors=[f(i) for i in range(n+1)]
        v=[1]+[0]*n
        for m in range(8):
            v=[sum(math.comb(k,i)*v[k-i]*factors[i] for i in range(k+1)) for k in range(n+1)]
        return v[-1]
    cardinal=256**n
    alias=1-Fraction(count(numer),cardinal)
    recovery=Fraction(count(lambda v: scaled_inverses(2**v)),cardinal*120**8)
    expected=8*(1-Fraction(sum(math.comb(n,k)*numer(k)*224**(n-k) for k in range(n+1)),cardinal))
    first=sum(1-Fraction(15,16)**L for L in (12,16))
    loss=expected*Fraction(11,72)*first/28
    return dict(alias=float(alias),recover_at_most=float(recovery),
                affected_presets=float(expected),expected_q_at_most=float(1-loss))


def witness():
    # Second black tick always isolates the mechanism. Third can distinguish
    # every alternative older site in any fixed assignment of the five speeds.
    def decay(a,h):
        return ((4-a)*h+2)//4
    assert [decay(a,2*a) for a in (1,2,3)]==[2]*3
    assert [decay(a,a) for a in (1,2,3)]==[1]*3
    sep=[[decay(a,int(a==3)+b)-decay(a,int(a==3)) for b in range(1,4)] for a in range(1,4)]
    assert min(sum(sep,[]))==1
    # Thresholds for the absolute difference of the second tick and black mean.
    sd=NOISE*math.sqrt(1+1/11)
    tail=lambda x: math.erfc(x/(sd*math.sqrt(2)))/2
    # 11 black readings. Limits worst over allowed gain. Raw levels 0,5,10.
    lo,hi=2.125,7.125
    worst=[2*tail(lo),tail(4.25-lo)+tail(hi-5.75),tail(8.50-hi)]
    return dict(residuals=[0,5,10],third_gap=sep,thresholds=[lo,hi],
                conservative_one_test_error=worst)


def synthetic(i):
    r=np.random.default_rng([0x43484b,0x474c4f57,i])
    P=np.array([r.permutation(5) for _ in range(8)])
    A=r.integers(1,4,(8,5))
    R=RALL[int(r.integers(1024))]
    g=float(r.choice([-1.,1.])*r.uniform(.85,1.15))
    c=float(r.uniform(-2,2))
    noise=r.normal(0,NOISE,(32,6))
    orders=np.vstack((OPEN,r.integers(8192,size=(30,6))))
    coded=orders.copy()
    coded[2,0:2]=[1023,31]
    # All five columns have distinct code strings under each preset.
    # Distribute the six code planes over consecutive cycling orders.
    for t in range(8):
        for j,d in enumerate([10,12,16,21,19,15]):
            coded[3+t,j]=1024*((t+j)%8)+32*d+int(orders[3+t,j]%32)
    test=[r.integers(8192,size=(64,L)) for L in (12,16)]
    return (P,A,R),g,c,noise,dict(iid=orders,coded=coded),test


def model(spec,x,mode,nodes=None,p=None):
    """Parallel worlds over one unknown row or one unknown older board map."""
    P,A,R=spec
    n=len(nodes) if nodes is not None else 1
    if p is None:
        links=R[None,:] if nodes is None else RALL[nodes]
    else:
        src=PERMS[nodes//243]
        speed=GRID[nodes%243]
        links=R[None,:]
    lk=links[:,None,:]
    now=np.zeros((n,len(x),5),np.int16)
    old=np.zeros_like(now)
    y=np.empty((n,*x.shape),np.int16)
    for j,w in enumerate(x.T):
        presets=w//1024
        drive=(w//32)%32
        routed=B[drive[:,None],P[presets]]
        gain=A[presets]
        if p is not None:
            hit=presets==p
            routed=np.broadcast_to(routed,now.shape).copy()
            gain=np.broadcast_to(gain,now.shape).copy()
            routed[:,hit]=B[drive[hit,None],src[:,None,:]]
            gain[:,hit]=speed[:,None,:]
        h=now if mode=='Fade' else (now+np.take_along_axis(old,lk,axis=2)+1)//2
        now,old=((4-gain)*h+8*gain*routed+2)//4,now
        y[:,:,j]=(B[w%32]*now).sum(2)
    return y


def cdf(x):
    return math.erfc(-x/math.sqrt(2))/2


def quality(mu,sd):
    """Expected clipped triangular reward for normal errors."""
    a,b,c=(-8-mu)/sd,-mu/sd,(8-mu)/sd
    pa,pb,pc=cdf(a),cdf(b),cdf(c)
    def phi(t):
        return math.exp(-.5*t*t)/math.sqrt(2*math.pi)
    return pc-pa-(mu*(pc+pa-2*pb)+sd*(2*phi(b)-phi(c)-phi(a)))/8


def refit(paid,truth,test,desired,g):
    """Exact Gaussian expectation for any *fixed* structure and schedule."""
    u=paid.astype(float).ravel()
    v=truth.astype(float).ravel()
    x=u-u.mean()
    den=x@x
    assert den>0
    slope=(x@v)/den
    mu=g*(v.mean()+slope*(test-u.mean())-desired)
    sd=NOISE*np.sqrt(1./len(u)+(test-u.mean())**2/den)
    pairs,mult=np.unique(np.stack([mu,sd],1),axis=0,return_counts=True)
    return sum(k*quality(a,b) for (a,b),k in zip(pairs,mult))/len(test)


def project(spec,mode,x,y,test,g,c,p=None):
    """Conditional finite action bound, revealing all but one parameter block."""
    n=1024 if p is None else 120*243
    keep=np.ones(len(x),bool) if p is None else (x//1024==p).any(1)
    labels=(y[keep]-c).ravel()
    vals=[]
    for ids in np.array_split(np.arange(n), (n+511)//512):
        if keep.any():
            predictions=model(spec,x[keep],mode,ids,p).reshape(len(ids),-1)
            vals.append(-.5*np.square((g*predictions-labels)/NOISE).sum(1))
        else:
            vals.append(np.zeros(len(ids)))
    log=np.concatenate(vals)
    mass=np.exp(log-log.max())
    mass/=mass.sum()
    ids=np.nonzero(mass>1.e-12)[0]
    dropped=max(0.,1.-mass[ids].sum())
    rewards=np.maximum(0.,1-np.abs(g)*np.abs(np.arange(41)[:,None]-np.arange(41)[None,:])/8)
    total=0.
    for words in test:
        bins=np.zeros((words.size,41),float)
        for block in np.array_split(ids,(len(ids)+127)//128):
            target=model(spec,words,mode,block,p).reshape(len(block),-1)
            # Histogram by held tick. The action can be a different real number each time.
            for j,values in zip(block,target):
                bins[np.arange(words.size),values]+=mass[j]
        total+=(bins@rewards).max(1).sum()
    return dict(q=float(min(1.,total/1792+dropped)),discarded=float(dropped),
                maximum=float(mass.max()),retained=len(ids))


def stats(trials=8):
    t=time.process_time()
    algebra=dict(legal=witness(),fixed={str(n):allowance(6*(n-2)) for n in (16,32)})
    panels={}
    for i in range(trials):
        spec,g,c,e,designs,test=synthetic(i)
        P,A,R=spec
        for law in ('Fade','Trail'):
            target=np.concatenate([model(spec,row,law)[0].ravel() for row in test])
            # Rotate each source to the next possible source excluding self.
            links=[]
            for j,r in enumerate(R):
                choices=[v for v in range(5) if v!=j]
                links.append(choices[(choices.index(r)+1)%4])
            shifted=(P,A,np.array(links))
            assert (shifted[2]!=R).all()
            models={'oracle':(spec,law)}
            if law=='Trail':
                models.update(wrong_older=(shifted,'Trail'),absent_older=(spec,'Fade'))
            else:
                models.update(wrong_dynamics=(spec,'Trail'))
            preds={name:np.concatenate([model(v,x,m)[0].ravel() for x in test]) for name,(v,m) in models.items()}
            for buyer,x in designs.items():
                truth=model(spec,x,law)[0]
                y=g*truth+c+e
                for cap in (16,32):
                    u=x[:cap]
                    info=panels.setdefault(f'{buyer}/{law}/{cap}',[])
                    freq=np.bincount((u[2:]//1024).ravel(),minlength=8)
                    if cap==16:
                        p=int(freq.argmin())
                    fit={name:float(refit(model(v,u,m)[0],truth[:cap],preds[name],target,g))
                         for name,(v,m) in models.items()}
                    fit.update(row=p,visits=int(freq[p]),
                               row_bound=project(spec,law,u,y[:cap],test,g,c,p))
                    if law=='Trail':
                        fit['older_bound']=project(spec,law,u,y[:cap],test,g,c)
                    info.append(fit)
    results={}
    for key,v in panels.items():
        out={}
        for label in v[0]:
            if 'bound' in label:
                out[label]=dict(mean_q=math.fsum(a[label]['q'] for a in v)/trials,
                                mean_max=math.fsum(a[label]['maximum'] for a in v)/trials,
                                max_drop=max(a[label]['discarded'] for a in v),
                                max_retained=max(a[label]['retained'] for a in v),
                                min_q=min(a[label]['q'] for a in v))
            elif label!='row':
                out[label]=math.fsum(a[label] for a in v)/trials
        out['groups']=[dict(p=a['row'],n=a['visits'],oracle=a['oracle'],row=a['row_bound']['q'],
                            links=a['older_bound']['q'] if 'older_bound' in a else None) for a in v]
        results[key]=out
    return dict(trials=trials,analytical=algebra,illustration=results,
                cpu_seconds=time.process_time()-t,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    print(json.dumps(stats(),indent=2,sort_keys=True))
