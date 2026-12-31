"""Reconstruct all forecast scores from a paid prefix and four saved moments."""
from functools import lru_cache
import gzip
import json
import numpy as np
if __package__:
    from .read_active import predictions
    from .read_trajectory import paths
    from .read_world import distance,require,sha
else:
    from read_active import predictions
    from read_trajectory import paths
    from read_world import distance,require,sha


@lru_cache(maxsize=8)
def snapshots(root,folder,h):
    entries=json.loads(gzip.decompress((root/f'practice-{h}.json.gz').read_bytes()))
    result={}
    for i in (0,1,10,100):
        p=folder/str(h)/(str(i)+'.json')
        raw=p.read_bytes()
        row=json.loads(raw)
        require((row['h'],row['b'])==(h,i))
        objects=entries['receipts']
        require({k:v for k,v in row.items()if k!='state'}==objects[i])
        require(sha(raw)==(objects[i+1]['parent'] if i<100 else entries['end']))
        raw=bytes.fromhex(row['state'])
        require(sha(raw)==row['stat'])
        corr=np.frombuffer(raw,dtype='<f8').reshape(2,110,112)
        out=[]
        for M,j in ((corr[0],110),(corr[1],110),(corr[0],111)):
            gram=M[:,:110].copy()
            gram.flat[::111]+=.0002*max(1.,M[0,0])
            coef=np.linalg.solve(gram,M[:,j])
            require(np.linalg.norm(gram@coef-M[:,j])<1.e-9*max(1.,np.linalg.norm(M[:,j])))
            out.append(coef)
        a=np.stack(out)
        require(sha(a.tobytes())==row['model'],'coefficients')
        if i<100:
            result[{0:'untrained',1:'paired-100',10:'paired-1000'}[i]]=a[0]
        else:
            result.update(dict(zip(('paired','value','shuffle'),a,strict=True)))
    return result


def evidence(bank,y,check):
    values=np.array(check['loss'])-4*(bank[:,0]>0)
    require(np.all(np.diff(values)>=0))
    gain=values.min()-values
    raw=predictions(bank,paths()).reshape(len(bank),768)
    z=raw^np.asarray(check['direction'],dtype='u1')[:,None]
    ordinary=np.exp(gain/.95)
    sharp=np.exp(gain/.34)
    ordinary/=ordinary.sum()
    sharp/=sharp.sum()
    moving=1.*(bank[:,1]>0)
    share=float(ordinary@moving)
    mixture=np.stack([ordinary,sharp,np.full(len(z),1./len(z)),
                      ordinary*moving,ordinary*(1-moving)])@z
    mixture[3]/=max(share,1.e-10)
    mixture[4]/=max(1-share,1.e-10)
    polarity=int(np.sum(y[:2])>4)
    mean=np.vstack((mixture,z[0]))
    return z,mean,share,polarity,2.*(ordinary@z)-1.


def prior(q):
    return np.pad(q[:,:-1],((0,0),(1,0))).ravel()


def matrix(x,y,mean,share,pol):
    query=paths().astype('i4')
    paid=np.array(x,'i4')
    current=query.ravel()
    lag=prior(query)
    sign=(np.ravel(y)^pol)*2.-1.
    separation=distance(current[:,None],paid.ravel())
    joint=separation+.25*np.clip(distance(lag[:,None],prior(paid)),0,100)
    def local(d,t):
        kernel=np.exp(-d/t)
        mass=kernel.sum(1)
        return (kernel*sign).sum(1)/(mass+.1),np.tanh(.5*mass)
    tiny,t1=local(separation,1.)
    near,t2=local(separation,7.)
    broad,t3=local(separation,28.)
    pair,t4=local(joint,7.)
    tight,_=local(joint,1.5)
    main,sharp,plain,dynamic,instant,best=(2*mean-1)*(1-2.*pol)
    if share<=1.e-10: dynamic=np.zeros(768)
    if share>=1-1.e-10: instant=np.zeros(768)
    first=np.arange(768)%12==0
    delay=np.where(first,-1.,np.roll(main,1))
    base=[np.ones(768),main,sharp,plain,dynamic,instant,best,delay,tiny,near,broad,pair,
          tight,np.full(768,np.tanh(sign.mean()))]
    edge=np.minimum.reduce([current%16,15-current%16,current//16,15-current//16])
    mod=[first,np.full(768,share),np.exp(-distance(current,lag)/24),
         np.exp(-distance(current,0)/35),1-abs(main),t1,t2,t3,t4,np.exp(-edge/2),
         abs(delay),abs(near)]
    products=[v*m for v in (main,plain,delay,tiny,near,pair,tight)for m in mod]
    a=np.column_stack(base+mod+products)
    require(a.shape==(768,110) and np.isfinite(a).all())
    return a


def forecast(x,y,bank,check,weights):
    z,mean,share,pol,ordinary=evidence(bank,y,check)
    f=matrix(x,y,mean,share,pol)
    output={}
    for label,v in weights.items():
        score=np.clip((f@v)*(1.-2.*pol),-1.,1.) if v.any() else np.zeros(768)
        output[label]=score
    output['vote']=ordinary
    return z,output,dict(members=sha(bank.tobytes()),coeff=share,orientation=pol,
        forecast=sha(np.packbits(z).tobytes()),features=sha(f.tobytes()),
        context=sha(paths().astype('<i4').tobytes()))
