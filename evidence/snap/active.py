"""Design mixed and local paths under small geometric search posteriors."""
import numpy as np
from . import port,search
from .records import digest,canonical


def choose(x,y):
    j=len(x)
    a,loss,w=search.pool(x,y,12,256,0,84506+j,True)
    ix,flip,r=search.posterior(a,loss,x,y,1.8)
    paths=search.paths(991128+j,128,4)
    z=search.simulate(a[ix],paths)^flip[:,None,None]
    # Each word differentiates competing execution paths. Compare all sixteen
    # possible four-bit reports under the public independent noise channel.
    code=z@np.array([1,2,4,8])
    wrong=np.array([m.bit_count()for m in range(16)])
    distance=wrong[code[:,:,None]^np.arange(16)]
    mixtures=r@(.05**distance*.95**(4-distance)).reshape(len(r),-1)
    mixtures=mixtures.reshape(-1,16)
    information=-np.sum(mixtures*np.log2(mixtures),axis=1)
    choice=int(information.argmax())
    forecasts=(r@z[:,choice,:]*.90+.05).tolist()
    return paths[choice].tolist(),dict(forecast=forecasts,entropy=float(information[choice]),
          index=choice,menu=digest(paths.astype('<i4').tobytes()),support=ix.tolist(),
          mass=r.tolist(),flip=flip.tolist(),rank=digest(canonical(information.tolist())),
          bank=a.tolist(),work=w,forecast_ticks=int(z.size+len(ix)*len(x)*4))


def buyer(ask):
    x,y,events=[],[],[]
    for j in range(32):
        if j<2:
            word,detail=port.OPEN[j].copy(),dict(forecast=[.5]*4)
        else:
            word,detail=choose(x,y)
        x.append(word)
        events.append(detail)
        y.append(ask(word))
    return dict(x=x,y=y,events=events)
