"""Independent fixed proposals, library permutations and paid-set scoring."""
from functools import lru_cache
from collections import deque
import numpy as np
if __package__:
    from . import conduit_math as c,conduit_counts as counts,conduit_routes as routes
else:
    import conduit_math as c,conduit_counts as counts,conduit_routes as routes

check=c.check


def blind(buyer,g):
    rng=np.random.Generator(np.random.PCG64(82100+g-c.START))
    if buyer=='uniform':
        return c.OPEN+rng.integers(1<<30,size=(30,8)).tolist()
    check(buyer=='density','policy')
    calibrate=[c.FULL]
    for i in range(5):
        closed=15<<(8+4*i)
        if i<4:
            closed|=1<<(28+i//2)
        calibrate.append(c.FULL^closed)
    for low in (1,2):
        calibrate.append(sum(1<<j for j in range(8,30) if j&low))
    rates=np.resize([.25,.35,.40,.45,.5,.55,.6,.7],29)
    draws=rng.random((29,8,30))<rates[:,None,None]
    words=np.sum(draws<<np.arange(30),axis=2)
    return c.OPEN+[calibrate]+words.tolist()


def check_blind(t,buyer):
    check(t['seed']==82100+t['g']-c.START and t['x']==blind(buyer,t['g']) and
          t['work']==dict(settings=7680),'blind policy')


def columns(x):
    packed=np.asarray(x,dtype=np.int64) + (c.delayed(np.asarray(x,dtype=np.int64))<<30)
    return (packed.reshape(-1,1)>>np.arange(60))&1


def cart(cols,y):
    """Breadth first, exact rational order for each Gini improvement."""
    tree=[None]
    queue=deque([(tree,0,np.arange(len(y)),0)])
    splits=tests=0
    while queue:
        parent,index,subset,depth=queue.popleft()
        n=len(subset)
        count=int(y[subset].sum())
        parent[index]=int(2*count>n)
        if depth==8 or splits==24 or min(count,n-count)==0 or n<4:
            continue
        tests+=60
        best=-1
        num,den=0,1
        for j,v in enumerate(cols[subset].T):
            left=int(v.sum())
            if min(left,n-left)<2:
                continue
            lhit=int(y[subset[v==1]].sum())
            gain=(lhit*n-left*count)**2
            norm=left*(n-left)
            if gain*den>num*norm:
                num,den,best=gain,norm,j
        if best<0:
            continue
        splits+=1
        node=[best,None,None]
        parent[index]=node
        for bit in (1,0):
            queue.append((node,2-bit,subset[cols[subset,best]==bit],depth+1))
    return [3,tree[0]],dict(splits=splits,examined=tests)


@lru_cache(None)
def candidates():
    mask=(1<<64)-1
    s=(3271*0x94d049bb133111eb)&mask
    pool=[]
    p=list(range(30))
    for _ in range(256):
        for i in range(29,0,-1):
            s^=(s<<13)&mask
            s^=s>>7
            s^=(s<<17)&mask
            j=((s>>32)*(i+1))>>32
            p[j],p[i]=p[i],p[j]
        pool.append(tuple(p))
    return pool


def library(cols,y):
    def bits(a):
        return int.from_bytes(np.packbits(a),'big')
    target=bits(y)
    features=list(map(bits,cols.T))
    best=len(y)+1
    changes=0
    for p in candidates():
        for stateful in (False,True):
            state=(-1,-1,-1)
            for i in range(5):
                offset=30 if stateful and i<2 else 0
                e=[features[offset+j] for j in p[6*i:6*i+6]]
                state=tuple((state[j]&e[2*j])|(state[j-1]&e[2*j-1]) for j in range(3))
            error=(target^(state[0]|state[1]|state[2])).bit_count()
            if error<best:
                best=error
                result=[1+int(stateful),list(p)]
                changes+=1
    return result,best,changes


def inspect(t,arm,name,n,stats):
    x=t['x'][:n]
    check(arm['prefix']==c.sha([x,t['y'][:n]]),'fit digest')
    y=np.ravel(t['y'][:n])^t['y'][0][0]
    spec=arm['spec']
    work=arm['work']
    cost=int(np.count_nonzero(c.feature(spec,x).ravel()!=y))
    if 'error' in work:
        check(work['error']==cost,'paid error')
        stats['fit_errors_checked']+=1
    if name=='old':
        check(spec==[0,[0]] and work==dict(singles=1),'old')
        return
    cols=columns(x)
    if name=='tree':
        check((spec,work)==cart(cols,y),'tree')
        stats['trees']+=1
        return
    miss=np.count_nonzero(cols[:,:30]!=y[:,None],axis=0)
    chosen=int(miss.argmin())
    best=int(miss[chosen])
    if name=='single' or best==0:
        check(spec==[0,[chosen]] and work==dict(singles=30,error=best),'best contact')
        return
    if name in ('mass','role'):
        counts.check_weighted(spec,work,name,cols,y,stats)
        return
    if name=='routes':
        check(work['singles']==30,'route input test')
        routes.selected(t,n,spec,work['route'],cost,stats)
        return
    low=2 if ((np.ravel(x)==c.FULL)&(y==0)).any() else 1
    high=1 if y[::8].any() else 2
    check(work['timings']==[low,high] and work['singles']==30 and work['seed']==3271,
          'timing support')
    if name=='library':
        option,risk,updates=library(cols,y)
        check(spec==(option if risk<best else [0,[chosen]]) and
              work['trials']==work['accepted']==512 and work['improved']==updates and
              work['single_error']==best,'library')
        stats['library_trials']+=512
        stats['library_unrestricted_despite_interval']+=int(low==high)
    else:
        check(name in ('search','random') and low<=spec[0]<=high and
              work['trials']==2**21 and 1<=work['improved']<=work['accepted']<=2**21 and
              (name!='random' or work['accepted']==2**21),'native counters')
        stats[name+'_reported']+=work['trials']
        stats[name+'_exact_paid']+=int(cost==0)
