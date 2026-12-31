"""Independent replay of challenger priors, optimization and scores."""
import ctypes as ct
import gzip
import json
import os
import sys
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random
import numpy as np
from aliases.review.reference import check,canonical,sha
from joints.review import ident

HERE=Path(ident.__file__).resolve().parents[1]
LAWS=['Plain','Reverse','Rewire','Mesh','Stop']
BUYERS=['blind','coverage','info','challenge']
KEYS=list(product(range(340200,340208),LAWS))
D=1<<20
N=1058
G=24*4096
IDS=np.array([D-1,2*D-1]+[sum(j<<(4*p) for p,j in enumerate(combo))
                   for options in ((9,6),(14,13,11,7)) for combo in product(options,repeat=5)],'i4')
PRIOR=np.r_[2048,1024,np.full(32,32),np.ones(1024)]/5120
RATES=np.array([(a,20-b) if k==0 else (20-a,b)
               for k,a,b in product(range(2),(1,3,5),(1,3,5))],float)/20


@lru_cache(None)
def library():
    lib=ct.CDLL(os.environ['JOINTS_REVIEW_LIB'])
    i,p=ct.c_int,ct.c_void_p
    for key,args,t in [('render',[i,p,i,p,p],None),('setup',[i,p,p],i),
                       ('score',[i,p,ct.c_uint32,i,p,p,ct.c_double,p],i)]:
        f=getattr(lib,key+'_global')
        f.argtypes=args
        f.restype=t
    return lib


def load(tag):
    raw=gzip.decompress((HERE/(tag+'.json.gz')).read_bytes())
    rows=json.loads(raw)
    check([(t['g'],t['k']) for t in rows]==KEYS and raw==canonical(rows),'membership')
    return rows


def setup(tag):
    detail=json.loads((HERE/(tag+'-setup.json')).read_bytes())
    check(len(detail)>=1 and all(t['detail']==detail[0]['detail'] for t in detail),'setup logs')
    return detail[0]['detail']


def pack(words):
    check(all(len(w)<=10 and all(type(t) is int and (0<=t<8 or t in ident.JOINTS)
          for t in w) for w in words),'test words')
    return np.array([[len(w),*w]+[0]*(10-len(w)) for w in words],np.uint8)


def render(words,ids=IDS):
    x=np.ascontiguousarray(words,dtype=np.uint8)
    b=np.ascontiguousarray(ids,dtype='i4')
    check(x.shape==(len(x),11) and x[:,0].max()<=10 and x[:,1:].max()<88 and b.ndim==1,'shapes')
    table=np.empty((len(x),len(b)),np.uint8)
    library().render_global(len(x),x.ctypes.data,len(b),b.ctypes.data,table.ctypes.data)
    return table


def scenarios():
    r=np.random.default_rng(16204375)
    blocks=[]
    for length,clamps in product(range(3,11),range(3)):
        w=np.zeros((4096,11),np.uint8)
        w[:,0]=length
        previous=None
        for j in range(clamps):
            mount=r.integers(4-j,size=4096)
            if j:
                mount+=mount>=previous
            w[:,j+1]=2*mount+r.integers(2,size=4096)
            previous=mount
        size=(4096,length-clamps)
        cat=r.integers(5,size=size)
        pos=r.integers(4,size=size)
        partner=r.integers(3,size=size)
        partner+=partner>=pos
        w[:,1+clamps:1+length]=8+16*cat+4*pos+partner
        blocks.append(w)
    return np.stack(blocks,axis=1).reshape(-1,11)


def expansion(words):
    stats=np.zeros(5,np.int64)
    check(library().setup_global(len(words),words.ctypes.data,stats.ctypes.data)==0,'expansion')
    return dict(zip(['assignments','minimal','entries','expanded','largest'],stats.tolist()))


def priors(z,y):
    n=len(y)
    # Count the four (predicted, measured) outcomes for each program.
    yes=z.sum(0,dtype='i4')
    hit=np.array(y,'i4')@z
    m=sum(y)
    count=np.array([n-m-yes+hit,m-hit,yes-hit,hit])
    check(count.min()>=0,'contingency')
    a,b=RATES.T
    probs=np.array([1-a,a,1-b,b]).T
    like=np.prod(probs[None,:,:]**count.T[:,None,:],axis=2)
    weights=like*PRIOR[:,None]
    return weights/weights.sum()


def heads(y):
    n=len(y)
    k,j=np.indices((n+1,n+1))
    # Likelihood times 20**n for each possible head fit in an ordered tape.
    m=sum(y)
    a,b=(RATES.T*20).round()
    sums=np.zeros((n+1,n+1,18))
    count=(m-j,n-m-k+j,j,k-j)
    sums.fill(1.)
    for p,t in zip((a,20-a,b,20-b),count):
        sums*=p**np.maximum(t,0)[:,:,None]
    return (sums/sums.sum(axis=2,keepdims=True))@RATES


def check_posterior(detail,weights,n):
    family=[weights[0,:9].sum(),weights[0,9:].sum(),weights[1].sum(),
            weights[2:34].sum(),weights[34:].sum()]
    check(abs(np.array(family)-detail['posterior']).max()<2.e-13,'posterior probabilities')
    check(all(detail[k]==z for k,z in dict(observations=n,assignments=N*18,
          prior_models=N,observation_tests=n*N,head_slots=(n+1)**2).items()),'posterior work')


def under(cost):
    check(cost['cpu']>=0 and cost['wall']>=0 and cost['kib']>0,'clock')
    return cost['cpu']<=10 and cost['kib']<=524288


def fixture(g,k):
    rnd=Random(g)
    mesh=tuple(rnd.getrandbits(1) for _ in range(5))
    stop=tuple(rnd.randrange(4) for _ in range(5))
    f,m=[rnd.choice((1,3,5)) for _ in range(2)]
    flip=(int(k=='Reverse') if k in LAWS[:2] else rnd.getrandbits(1))
    return (k,mesh if k=='Mesh' else stop),[20-f,m] if flip else [f,20-m]


def paid_history(t):
    x,y=t['data']['x'],t['data']['y']
    check(len(x)==len(y)==32 and x[:2]==[[],[0,1]] and t['sha']==sha([x,y]),'tape')
    check(t['bill']=={str(n):ident.bill(x[:n]) for n in (1,2,4,8,16,32)} and
          t['within']==(under(t['cost']) and ident.bill(x)['actions']<=256),'paid costs')
    model,rates=fixture(t['g'],t['k'])
    r=Random(t['g']+100000)
    check(y==[int(r.random()<rates[ident.clean(model,w)]/20) for w in x],'paid answers')
    check(len(t['data']['events'])==32,'event count')
    for n,ev in enumerate(t['data']['events']):
        event={k:v for k,v in ev.items() if k!='prefix'}
        check(ev['prefix']==sha([x[:n],y[:n],x[n],event]),'prefix commitment')
    return x,y


def integrate(clean,q):
    # Direct average on each integration word by posterior mechanism.
    a,b=RATES.T
    mean=clean.mean(0)
    delta=(q@(b-a)).T
    base=(q@a).sum(1)
    second=(q@(a*a)).sum(1)+(q@(b*b-a*a))@mean
    result=np.empty((len(q),len(clean)))
    for first in range(0,len(clean),2048):
        sl=slice(first,first+2048)
        result[:,sl]=(clean[sl].astype(float)@delta+base).T
    return result,second


def costs(x,y,goal,second):
    paid=pack(x)
    rates=np.ascontiguousarray(heads(y))
    check(goal.shape==(G,) and goal.dtype==np.float64 and goal.flags.c_contiguous,'probabilities')
    labels=sum(t<<i for i,t in enumerate(y))
    table=np.empty(2*D)
    pick=library().score_global(len(x),paid.ctypes.data,labels,G,goal.ctypes.data,
                 rates.ctypes.data,float(second),table.ctypes.data)
    check(0<=pick<2*D and np.isfinite(table).all(),'optimization')
    return pick,table


def calibrated(z,y):
    hit=z.sum(axis=0,dtype='i4')
    pos=np.array(y,dtype='i4')@z
    return heads(y)[hit,pos]


def check_choice(choice,x,y,z,mu,variance,table):
    code=choice['id']
    clean=render(pack(x),[code])[:,0]
    trace=sum(int(k)<<i for i,k in enumerate(clean))
    head=calibrated(clean,y)
    check(choice['clean']==trace and max(abs(head-choice['head']))<1.e-13,'selected refit')
    loss=variance+np.square(head[z]-mu).mean()
    delta=max(abs(table[code]-loss),abs(choice['loss']-loss))
    check(delta<2.e-11,'direct word score')
    return float(delta)


def verify_solver(buyer,scenarios,clean):
    tapes,fits=load('tapes-'+buyer),load('fit-'+buyer)
    check(setup('fit-'+buyer)['challenge']==setup('tapes-challenge'),'solver setup')
    pri=[]
    items=[]
    winners=[]
    for t,c in zip(tapes,fits,strict=True):
        x,y=paid_history(t)
        check(c['sha']==t['sha'],'fit tape')
        paid=render(pack(x))
        for cap in (16,32):
            rec=c['arms']['challenge'][str(cap)]
            info=rec['info']
            check(rec['within']==under(rec['cost']) and rec['prefix']==sha([x[:cap],y[:cap]]),'cost/prefix')
            check(sha(rec['raw'].encode())==rec['hash'] and rec['bytes']==len(rec['raw'])
                  and rec['nodes']<=256 and rec['cells']<=32,'model')
            code=sum(a<<(4*i) for i,a in enumerate(rec['masks']))+D*rec['shift']
            check(code==info['best']['id'] and info['prior']['id'] in IDS,'candidate ID')
            q=priors(paid[:cap],y[:cap])
            check_posterior(info,q,cap)
            check(all(info[k]==v for k,v in dict(candidates=D*2,goals=G,
                  truth_pairs=G*N,paid_assignments=32*cap,subset_sums=20*D,subset_unions=20*D,
                  incidences=setup('tapes-challenge')['expanded'],variable_groups=2).items()),'fit work')
            items.append((x[:cap],y[:cap],rec))
            pri.append(q)
            winners.append(code)
    direct=render(scenarios,winners)
    predictions,seconds=integrate(clean,np.stack(pri))
    logs=Counter()
    maxerr=gap=0.
    discrepancies=[]
    for j,(x,y,rec) in enumerate(items):
        mu,second=predictions[j],seconds[j]
        variance=float(second-np.square(mu).mean())
        r=rec['info']
        check(abs(variance-r['real_loss'])<2.e-13 and abs(r['predicted_mean']-mu.mean())<2.e-12,
              'posterior mean and variance')
        pick,table=costs(x,y,mu,second)
        err1=check_choice(r['best'],x,y,direct[:,j],mu,variance,table)
        prior=r['prior']['id']
        alt=clean[:,list(IDS).index(prior)]
        err2=check_choice(r['prior'],x,y,alt,mu,variance,table)
        maxerr=max(maxerr,err1,err2)
        missed=table[winners[j]]-table.min()
        restricted=table[prior]-table[IDS].min()
        gap=max(gap,float(missed))
        logs.update(fits=1,passed=int(rec['within']),assigned=2*D,
                    outside=int(winners[j] not in IDS),prior_exact=int(prior==IDS[table[IDS].argmin()]),
                    exact=int(pick==winners[j]),tied=int((table<=table.min()+1.e-12).sum()>1),
                    profitable=int(table[prior]>table[winners[j]]+1.e-12))
        if pick!=winners[j]:
            discrepancies.append([j,pick,winners[j],float(missed)])
        check(missed<2.e-12 and restricted<1.e-12,'global minimization')
    return dict(counts=logs,max_loss_discrepancy=maxerr,max_winning_gap=gap,other_tie=discrepancies)


def run_solver(buyers):
    x=scenarios()
    work=expansion(x)
    check(all(setup('tapes-challenge')[key]==v for key,v in work.items()) and
          setup('tapes-challenge')['goal_sha256']==sha(x.tobytes()),'setup')
    truth=render(x)
    result={}
    for b in buyers:
        result[b]=verify_solver(b,x,truth)
        print(b,result[b],file=sys.stderr,flush=True)
    return dict(expansion=work,truth=sha(truth.tobytes()),buyers=result)


if __name__=='__main__':
    print(canonical(run_solver(sys.argv[1:] or BUYERS)).decode())
