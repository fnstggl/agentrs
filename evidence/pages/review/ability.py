"""Finite, synthetic-only study of observable page comparisons."""
from collections import Counter,defaultdict
from itertools import combinations, permutations, product
from math import comb, factorial, log2
import json,resource,time
import numpy as np

COUNT=factorial(28)//(factorial(7)**4*factorial(4))
MODES=('Neighbor','Header')
ALTERNATE=(1,8,1,8,1,8)
SHAPES=((1,8,1,1,8,1),(1,8,1,8,1,1),(2,7,2,1,2,7),(7,2,1,2,7,2),(1,8,1,1,1,8))


def reports(heights):
    """State pairs consist of used lines and report prefix."""
    states={(heights[0],0)}
    for h in heights[1:]:
        states={(new_u if new_u<=12 else h,2*z+int(new_u>12))
                for u,z in states for new_u in (u+h,u+4+h)}
    return sorted({a for _,a in states})


def enumerate_shapes():
    # Multiple height prefixes yield the same possible states.
    counts=Counter({frozenset({(h,0)}):1 for h in range(1,9)})
    for _ in range(5):
        next_counts=Counter()
        for states,n in counts.items():
            for h in range(1,9):
                moved=set()
                for u,z in states:
                    if u+h<=12:
                        moved.add((u+h,z*2))
                    if u+h<=8:
                        moved.add((u+h+4,z*2))
                    else:
                        moved.add((h,z*2+1))
                next_counts[frozenset(moved)]+=n
        counts=next_counts
    alphabets=Counter()
    for states,n in counts.items():
        alphabets[tuple(sorted({z for k,z in states}))]+=n
    return alphabets


def mask_orbits():
    maps=[]
    for p in permutations(range(5)):
        perm=[sum((((z>>i)&1)<<p[i]) for i in range(5)) for z in range(32)]
        maps.extend([[z^mask for z in perm]for mask in range(32)])
    bit=np.uint32(1)<<np.asarray(maps,dtype='u4')
    return [np.unique(np.bitwise_or.reduce(bit[:,reports(h)],axis=1))for h in SHAPES]


def shape_certificate():
    alphabets=enumerate_shapes()
    orbits=mask_orbits()
    assigned=Counter()
    for s,c in alphabets.items():
        val=sum(1<<v for v in s)
        j=next(i for i,a in enumerate(orbits)if np.any((a&val)==val))
        assigned[j]+=c
    assert sum(assigned.values())==8**6
    return dict(height_words=sum(assigned.values()),different_sets=len(alphabets),
                largest=max(map(len,alphabets)),covers=[(h,len(reports(h)),len(a),assigned[i])
                    for i,(h,a) in enumerate(zip(SHAPES,orbits,strict=True))])


def noise_words(h):
    return np.array([[19**(5-(x^z).bit_count())for z in range(32)]
                     for x in reports(h)],dtype='i8')


def mixture(p):
    """Round a fitted null distribution to integer mixture weights."""
    channel=p/20**5
    weights=np.full(len(p),1./len(p))
    entropy=(channel*np.log(channel)).sum(axis=1)
    for _ in range(64):
        difference=entropy-channel@np.log(weights@channel)
        weights*=np.exp(difference)
        weights/=weights.sum()
    return np.rint(1000000*weights).astype('i8')+1


def ceil_log(u,v,r):
    """ceil(r log2(u/v)) using integer comparisons alone."""
    a,b=int(u)**r,int(v)**r
    d=a.bit_length()-b.bit_length()
    return d+int((a<<max(0,-d))>(b<<max(0,d)))


def terminal(s,r,scale):
    """Upper integer grid for (1-2**(-s/r))_+."""
    if s<=0:
        return 0
    lo,hi=0,scale+1
    bound=(scale**r)>>s
    while hi>lo+1:
        v=(lo+hi)//2
        if v**r<=bound:
            lo=v
        else:
            hi=v
    return scale-lo


def envelope(turns,r=64,scale=10**9):
    """Conditional moment-free converse allowing feedback between purchases."""
    channels=[]
    cap=[]
    p0=20**5
    for h in SHAPES:
        p=noise_words(h)
        weights=mixture(p)
        levels=weights@p
        denom=int(weights.sum())
        assert np.all(p.sum(1)==p0) and sum(levels)==denom*p0
        cap.append(float(((p/p0)*np.log2(p*denom/levels)).sum(1).max()))
        for row in p.tolist():
            bins=Counter()
            for mass,null in zip(row,levels,strict=True):
                bins[ceil_log(mass*denom,int(null),r)]+=mass
            channels.append(tuple(sorted(bins.items())))
    left=min(-turns*max(max(group)[0]for group in channels),-50*r)
    right=12*r
    v=np.array([terminal(s,r,scale)for s in range(left,right+1)],dtype='i8')
    n=len(v)
    pad=max(abs(k)for group in channels for k,_ in group)
    assert p0*scale+p0 <2**63
    for _ in range(turns):
        z=np.pad(v,pad,constant_values=(0,scale))
        best=np.zeros_like(v)
        for group in set(channels):
            weighted=sum(w*z[pad+k:pad+k+n]for k,w in group)
            np.maximum(best,weighted,out=best)
        v=(best+p0-1)//p0
    result={}
    for m,names in ((COUNT,'known_rule'),(2*COUNT,'unknown_rule')):
        # Bound is E_P[(1-tau/L)+] + tau/m, tau a power of two.
        numerator,b=min((int(v[-left-i*r])*m+(1<<i)*scale,i)for i in range(46))
        result[names]=dict(upper=numerator/(scale*m),numerator=numerator,
                           denominator=scale*m,threshold_exponent=b)
    return dict(per_order_KL=cap,grid=r,turns=turns,**result)


def step(u,ref,style,h,header):
    z=u+h+4*int(u>0 and ref!=style)
    return (h if z>12 else z,style if not header or u==0 or z>12 else ref,int(z>12))


def paired_accuracy(modes,swap,persistent):
    """Exact count using the pair of page states. Style category maps to two group IDs."""
    pairs=[(i//7,((7-i)if swap and i in (0,7)else i)//7)for i in range(28)]
    table=Counter(pairs)
    denom=1120 if persistent else 224
    states=Counter()
    for z,c in table.items():
        for h in range(1,9):
            states[h,z[0],h,z[1],z]+=c*(5 if persistent else 1)
    transitions={}
    lost=0
    for _ in range(23):
        nexts=defaultdict(int)
        lost*=denom
        for key,value in states.items():
            if key not in transitions:
                i,a,j,b,last=key
                moves=Counter()
                disagreed=0
                for z,count in table.items():
                    use=count if not persistent else count*2+84*(z==last)
                    for h in range(1,9):
                        i2,a2,p=step(i,a,z[0],h,modes[0])
                        j2,b2,q=step(j,b,z[1],h,modes[1])
                        moves[i2,a2,j2,b2,z]+=use
                        disagreed+=use*(p!=q)
                assert sum(moves.values())==denom
                transitions[key]=moves,disagreed
            moves,disagreed=transitions[key]
            for k,m in moves.items():
                nexts[k]+=value*m
            lost+=value*disagreed
        states=nexts
    assert sum(states.values())==denom**24
    return 1-lost/(23*denom**24)


def gap_bound(known_upper):
    threshold=sum(8<a+b<=12 for a,b in product(range(1,9),repeat=2))
    reset=sum(a+b>12 and 8<b+c<=12 for a,b,c in product(range(1,9),repeat=3))
    delta=(1+.4)/2*(48/784)*(threshold/64+22*reset/512)/23
    return dict(initial=threshold,reset=reset,distance=delta,
                minimum_loss=.5*delta*(1-known_upper))


def two_style():
    """Search over all 2-style inputs, retaining attainable distances per state."""
    bank={(0,0,0,0,0,0,0,0):()}
    for i in range(6):
        new={}
        for (u,a,v,b,r,d,e,f),w in bank.items():
            for q,h in product(range(2 if i else 1),range(1,9)):
                x,s,j=step(u,a,q,h,False)
                y,t,k=step(v,b,q,h,True)
                z,_,l=step(r,0,0,h,False)
                key=(x,s,y,t,z,d+(j!=l),e+(k!=l),f+(j!=k))
                if key not in new:
                    new[key]=w+((q,h),)
        bank=new
    result={}
    for key,w in bank.items():
        result.setdefault(key[-3:],w)
    best=max(result,key=lambda z:(min(z),z[-1],sum(z)))
    highest=max(result,key=lambda z:(z[-1],min(z),sum(z)))
    return dict(balanced=(best,result[best]),mode=(highest,result[highest]),triples=len(result))


def sphere(turns,m):
    """Feedback-safe binary test with independent uniform auxiliary bits."""
    n=5*turns
    used=0
    mass=0
    for i in range(n+1):
        room=2**n-used*m
        if comb(n,i)*m>=room:
            mass+=room*19**(n-i)
            break
        used+=comb(n,i)
        mass+=m*comb(n,i)*19**(n-i)
    total=m*20**n
    return dict(radius=i,error_at_least=(total-mass)/total)


def partitions(n=12,w=3):
    def split(ids):
        if not ids:
            yield ()
        else:
            for others in combinations(ids[1:],w-1):
                rest=tuple(v for v in ids[1:]if v not in others)
                for suffix in split(rest):
                    yield ((ids[0],*others),)+suffix
    rows=[]
    for grouping in split(tuple(range(n))):
        row=[0]*n
        for k,block in enumerate(grouping):
            for j in block:
                row[j]=k
        rows.append(row)
    return np.array(rows,dtype='u1')


def label(x,maps):
    """[rule, layout, order, tick] clean breaks."""
    n=len(x)
    used=np.zeros((2,len(maps),n),dtype='i2')
    tag=np.zeros_like(used)
    out=np.zeros((*used.shape,x.shape[1]),dtype='u1')
    for t,w in enumerate(x.T):
        h=w%8+1
        current=maps[:,w//8]
        after=used+h+4*((used>0)&(current!=tag))
        broken=after>12
        tag[0]=current
        tag[1]=np.where((used[1]==0)|broken[1],current,tag[1])
        used=np.where(broken,h,after)
        out[:,:,:,t]=broken
    return out


def findings(values,actual,pol,answer,goals):
    count=values.shape[1]
    true=values[actual[0],actual[1]]
    results={}
    for orders in (16,32):
        # Exact likelihood multipliers, all directions counted independently.
        miss=np.count_nonzero(values[:,:,:orders]!=answer[None,None,:orders],axis=(2,3))
        costs=np.stack((miss,6*orders-miss))
        best=np.unravel_index(costs.argmin(),costs.shape)
        low=int(costs[best])
        hist=np.bincount(costs.ravel())
        total=sum(int(n)*19**(6*orders-j)for j,n in enumerate(hist))
        w=19**(6*orders-int(costs[pol,actual[0],actual[1]]))
        aliases=int(np.count_nonzero(np.all(values[:,:,:orders]==true[:orders],axis=(2,3))))
        chosen=label(goals[0],goals[1][[best[2]]])[best[1],0,:,1:]^best[0]
        truth=label(goals[0],goals[1][[actual[1]]])[actual[0],0,:,1:]^pol
        strata=(chosen==truth).reshape(2,-1).sum(1).tolist()
        results[str(orders)]=[aliases,low,int((costs==low).sum()),w/total,
                              int(int(best[2])==actual[1]),int(best[1:]==actual),*strata]
    return results


def reduced(draws=4):
    layouts=partitions()
    assert len(layouts)==factorial(12)//(24*6**4)
    results=defaultdict(list)
    probe=two_style()['balanced'][1]
    for j in range(draws):
        rng=np.random.default_rng([851790221,j])
        model=int(rng.integers(len(layouts)))
        pol=int(rng.integers(2))
        eps=(rng.random((32,6))<.05).astype('u1')
        fresh=rng.integers(12*8,size=(256,24))
        stay=rng.random((128,24))<.60
        for i in range(1,24):
            seq=fresh[128:,i]
            seq[stay[:,i]]=8*(fresh[128:,i-1][stay[:,i]]//8)+seq[stay[:,i]]%8
        uniform=rng.integers(96,size=(32,6))
        alt=np.array([8*rng.permutation(12)[:6]+ALTERNATE-1 for _ in range(32)])
        diagnostic=alt.copy()
        for i in range(3):
            diagnostic[i+2]=[8*(2*i+style)+h-1 for style,h in probe]
        for name,x in [('uniform',uniform),('alternating',alt),('diagnostic',diagnostic)]:
            x[0]=0
            x[1]=7
            values=label(x,layouts)
            if name=='alternating':
                assert np.array_equal(values[0],values[1])
            for mode in range(2):
                answer=values[mode,model]^pol^eps
                result=findings(values,(mode,model),pol,answer,(fresh,layouts))
                for cap,row in result.items():
                    results['/'.join((name,MODES[mode],cap))].append(row)
    return dict(partitions=len(layouts),signed=len(layouts)*4,fixtures=draws,groups=results)


def run():
    begin=time.process_time()
    limit=envelope(14,256)
    scores={}
    for m,t in [((0,0),True),((1,1),True),((0,1),False)]:
        scores['/'.join(MODES[i]for i in m)]=[paired_accuracy(m,t,v)for v in (False,True)]
    report=dict(partitions=COUNT,shape=shape_certificate(),comparison=two_style(),
                sixteen=limit,thirty_two=sphere(30,2*COUNT),distances=scores,
                gap=gap_bound(limit['known_rule']['upper']),exact=reduced())
    return dict(report,reader=dict(cpu=time.process_time()-begin,kib=resource.getrusage(0).ru_maxrss))


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
