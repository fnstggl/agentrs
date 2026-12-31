"""Inference only. Reconstruct pre-feedback moments, candidates and quantization."""
from itertools import combinations
import gzip
import json
import numpy as np
from conduit.review import conduit_math as c
if __package__:
    from . import conduit_treatment as tr
else:
    import conduit_treatment as tr

check=c.check
I,J=np.array(list(combinations(range(60),2))).T


def digest(*arrays):
    return c.sha(b''.join(np.asarray(a,dtype='<f8').tobytes() for a in arrays))


def load(root,store):
    history=json.loads(gzip.decompress((root/'practice.json.gz').read_bytes()))
    out={}
    for row in history:
        g=row['g']
        rng=np.random.default_rng([480288,g])
        fresh=[]
        for width in (10,17,30):
            fresh.extend([rng.normal(0,.15,(width,24)),np.zeros(24),rng.normal(0,.04,(24,1))])
        expected=row['snapshots']
        check(digest(*fresh)==expected['0']['true'],'initial')
        bundle={'prior0':fresh}
        for n in (100,1000,10000):
            lock=json.loads((store/str(g)/(str(n)+'.json')).read_bytes())
            check((lock['g'],lock['n'])==(g,n),'snapshot')
            for kind in ('true','repeat','shift') if n==1000 else ('true',):
                weights=[np.array(item,dtype=float) for item in lock['src'][kind][0]]
                check(digest(*weights)==expected[str(n)][kind],'parameters')
                key=('live' if kind=='true' else kind) if n==1000 else 'prior'+str(n)
                bundle[key]=weights
        out[g]=bundle
    check(list(out)==list(range(c.START,c.START+8)),'practice identities')
    return out


def signs(x,y):
    mask=np.asarray(x)
    word=(mask[:,:-1]<<30)+mask[:,1:]
    z=(2*((word.ravel()[:,None]>>np.arange(60))&1)-1).astype(float)
    response=2*(np.asarray(y)^y[0][0])-1
    return z,response[:,1:].ravel(),response[:,0]


def network_inputs(z,t,opener):
    # All noninitial readings are pooled. Remove a linear density trend
    # from the outcome before evaluating conditional terms.
    n=len(t)
    density=np.column_stack((z[:,:30].sum(1),z[:,30:].sum(1)))/np.sqrt(30.)
    delta=density-density.mean(0)
    rhs=delta.T@(t-t.mean()).reshape(n,1)
    slope=np.linalg.solve(delta.T@delta+5*np.eye(2),rhs).ravel()
    errors=(t-t.mean())-(delta*slope).sum(1)
    constant=np.r_[[1.5,t.mean(),opener.mean(),float(opener.max()<0)],
                   slope,density.std(0),density.mean(0)]
    def matrix(v):
        return (z*v[:,None]).T@z/n
    raw=matrix(t)
    controlled=matrix(errors)
    cov=matrix(np.ones(n))
    points=np.column_stack((z.mean(0),3*(z*t[:,None]).mean(0),5*(z*errors[:,None]).mean(0)))
    dual=(np.arange(60)+30)%60
    singles=np.column_stack((np.arange(60)//30,points,points[dual]))
    pair_features=np.column_stack((singles[I]+singles[J],abs(singles[I]-singles[J]),
        cov[I,J],4*raw[I,J],8*controlled[I,J],8*controlled[dual[I],dual[J]],
        4*(controlled[dual[I],J]+controlled[I,dual[J]]),I%30==J%30))
    def attach(x):
        return np.column_stack((np.tile(constant,(len(x),1)),x))
    return constant[None],attach(singles),attach(pair_features)


def estimate(x,y,params,rule):
    z,t,opener=signs(x,y)
    if rule=='empirical':
        cross=z.T@(z*t[:,None])
        return t.mean(),(z*t[:,None]).mean(0),cross[I,J]/len(t)
    if rule=='ridge':
        pairs=z[:,I]*z[:,J]
        gram=.25+(z@z.T)/60+(pairs@pairs.T)/len(I)
        solution=np.linalg.solve(gram+.8*np.eye(len(t)),t)
        return .25*solution.sum(),z.T@solution/60,pairs.T@solution/len(I)
    def layer(a,j):
        u,v,w=params[3*j:3*j+3]
        return (np.tanh(a@u+v)@w).ravel()
    bias,main,higher=[layer(a,j) for j,a in enumerate(network_inputs(z,t,opener))]
    return bias[0],main/np.sqrt(30),higher/30


def single(x,y):
    z=np.asarray(x)
    display=np.asarray(y)^y[0][0]
    return next((j for j in range(30) if np.array_equal((z>>j)&1,display)),None)


def produce(x,y,params,rule='live',action='intact'):
    wire=single(x,y)
    if wire is not None:
        return [0,[wire]],dict(singles=30,pairs=0,scale=1.)
    gate=int(np.all(np.asarray(y)[:,0]==y[0][0]))
    base=estimate(x,y,params,rule)
    raw=digest(*base)
    if rule=='pool':
        a,b=[estimate(x[:2]+x[start::2],y[:2]+y[start::2],params,'live') for start in (2,3)]
        base=[.5*u+.25*(v+w) for u,v,w in zip(base,a,b)]
    elif rule=='recent':
        base=estimate(x+x[len(x)//2:],y+y[len(y)//2:],params,'live')
    bias,main,pair=base
    if rule=='random':
        rng=np.random.default_rng(413711)
        index=rng.permutation(30)
        main=main[np.r_[index,index+30]]
        pair=pair[rng.permutation(len(I))]
    rank=sorted(range(len(I)),key=lambda j:-abs(pair[j]))[:24]
    coeff=np.concatenate(([bias],main,pair[rank]))
    scale=float(min(1024.,3900/max(1.,abs(coeff).sum())))
    quantized=np.rint(scale*coeff).astype(int).tolist()
    links=[[int(I[p]),int(J[p]),v] for p,v in zip(rank,quantized[61:],strict=True)]
    out=[5,[gate,quantized[0],quantized[1:61],links,action]]
    work=dict(singles=30,pairs=len(I),scale=scale,raw=raw,offers=digest(bias,main,pair),order=rank,
              discarded=len(I)-24,nonzero=int(np.count_nonzero(quantized[61:])))
    return out,work


def event(x,y,current,params):
    spec,info=produce(x,y,params)
    f,u=tr.evaluate(spec,[current])
    if u is None:
        logits=f[0].astype(int)*2-1
    else:
        logits=u[0].copy()
        if spec[1][0]:
            logits[0]=-4000
    probability=np.clip((logits/info['scale']+1.)*.5,.01,.99)
    if y[0][0]:
        probability=1.-probability
    return dict(n=len(y),state=c.sha([x,y]),offer=info.get('offers'),selected=spec,
                order=current,scale=info['scale'],forecast=probability.tolist())
