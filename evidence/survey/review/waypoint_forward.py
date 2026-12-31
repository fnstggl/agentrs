"""Check candidate consistency plus optional checkpoint-only forward passes."""
from functools import lru_cache
from pathlib import Path
import numpy as np
if __package__:
    from . import survey_math as a, waypoint_math as w
    from .read_fields import PRIOR
else:
    import survey_math as a, waypoint_math as w
    from read_fields import PRIOR

MODELS={'init':('live',0),'hundred':('live',100),'thousand':('live',1000),
        'live':('live',10000),'scramble':('scramble',10000)}



@lru_cache(1)
def literal_covariance():
    # A second path follows the specified separable arithmetic for hashes.
    t=np.arange(-6,7)
    window=np.zeros(24)
    window[t]=np.exp(-.5*(t/1.5)**2)
    power=window@window
    c=np.array([(window@np.roll(window,d))/power for d in range(24)])
    row,col=np.divmod(np.arange(576),24)
    r=c[np.subtract.outer(row,row)]*c[np.subtract.outer(col,col)]
    value=(2/np.pi)*np.arcsin(np.clip(r,-1,1))
    a.check(np.allclose(value,PRIOR,atol=1e-12,rtol=1e-12),'covariance')
    return value


def assignments(info,x,y,counts):
    # Independent signed components, using the nominated orientations.
    found=w.feasible(x,y)
    a.check([v['code'] for v in info['candidates']]==[list(c) for c,_,_ in found],'ordered support')
    seen=found[0][1]>=0
    tags=np.flatnonzero(seen)
    from scipy.linalg import cho_factor,cho_solve
    literal=literal_covariance()
    factor=cho_factor(literal[np.ix_(tags,tags)])
    cross=literal[:,tags]
    assigned=[]
    for (_,ids,phase),z in zip(found,info['candidates'],strict=True):
        orientation=np.array(z['orientation'],np.int8)
        a.check(z['support']==len(tags) and np.array_equal(seen,ids>=0)
                and len(orientation)==z['components']==ids.max()+1,'support size')
        a.check(orientation[0]==1 and np.all(abs(orientation)==1),'orientation')
        signs=phase*orientation[ids]
        a.check(a.sha(signs.tobytes())==z['bits'],'visits')
        s=z['search']
        a.check(s['starts']==len(s['energies'])==32 and min(s['energies'])==z['energy'],'starts')
        mat=(ids[tags,None]==np.arange(len(orientation))).astype(float)*phase[tags,None]
        estimate=cross@(cho_solve(factor,mat)@orientation.astype(float))
        a.check(a.sha(estimate.tobytes())==z['prediction'],'prediction seal')
        counts['prediction_seals']+=1
        assigned.append(signs)
    labels=np.stack(assigned)
    # Sharing groups are sorted by the full, unmasked signs. The other
    # frames are deterministic given that first channel and the tape length.
    unique,inv=np.unique(labels,axis=0,return_inverse=True)
    inv=inv.ravel()
    a.check(info['sharing']==inv.tolist(),'sharing')
    old=labels[:,tags].T
    weight=np.linalg.solve(PRIOR[np.ix_(tags,tags)],old)
    energy=(old*weight).sum(0)
    prior=PRIOR[:,tags]@weight
    a.check(np.allclose(energy,[v['energy'] for v in info['candidates']],atol=1e-9,rtol=1e-10),'energy')
    a.check(np.allclose(prior[seen],old,atol=1e-9,rtol=1e-10),'sign reconstruction')
    counts.update(proposals=len(labels),unique=len(unique),single=int(len(labels)==1),
                  one_spatial_fit=int(len(unique)==1),ambiguous=int(len(labels)>1),
                  near_zero_prior_sites=int(np.count_nonzero(abs(prior)<1.e-10)))
    return labels,unique,inv,(prior.T>0).astype(np.int8)


def frames(unique,n):
    sites=np.flatnonzero(unique[0])
    groups=np.random.default_rng(89801+n).permutation(len(sites))%4
    keep=np.ones((5,576),np.int8)
    keep[1+groups,sites]=0
    return unique[:,None,:]*keep[None,:,:]


@lru_cache(40)
def weights(directory,h,which,seal):
    import torch
    variant,n=MODELS[which]
    path=Path(directory)/f'{variant}-{h}'/f'{n}.npz'
    with np.load(path,allow_pickle=False) as data:
        params={k:data[k] for k in data}
    a.check(a.sha(b''.join(k.encode()+params[k].tobytes() for k in sorted(params)))==seal,'checkpoint')
    return {k:torch.from_numpy(v) for k,v in params.items()}


def forward(params,data):
    import torch
    import torch.nn.functional as F
    def layer(block,x):
        return F.conv2d(x,params[block+'.weight'],params[block+'.bias'])
    def net(z):
        pair=torch.stack((z,z.abs()),dim=1)
        h=F.silu(layer('start',pair))
        for _ in range(3):
            skip=torch.cat((h,pair),dim=1)
            t=F.pad(skip,(1,1,1,1),mode='circular')
            h=F.silu(layer('mix',t)+h*.5)
        return layer('end',h)[:,0]
    grid=torch.tensor(data.reshape(-1,24,24),dtype=torch.float32)
    with torch.inference_mode():
        return ((net(grid)-net(-grid))*.5).numpy().reshape(data.shape)


def check_forecast(log,batch,inv,raw):
    check=a.check
    check(a.sha(raw.tobytes())==log['logits'],'forward logits')
    target=batch[:,0]
    decided=target!=0
    values=np.where(decided,target,raw[:,0])>0
    signed=target[:,None,:]*raw[:,1:]
    active=(batch[:,1:]==0)&decided[:,None,:]
    check(np.array_equal(active.sum(1),decided),'four disjoint folds')
    losses=(np.logaddexp(0.,-signed)*active).sum((1,2))/decided.sum(1)
    check(losses[inv].tolist()==log['loss'],'log loss')
    check([np.packbits(v).tobytes().hex() for v in values[inv]]==log['fill'],'unmasked signs')


def network(log,group,which,n,labels,unique,inv,hashes,directory):
    seal=hashes[group,which]
    a.check(log['hash']==seal and log['evaluated']==len(unique)*10,'network')
    loss=np.asarray(log['loss'])
    a.check(loss.shape==(len(labels),) and np.all(loss>=0) and np.isfinite(loss).all(),'loss')
    packed=[np.frombuffer(bytes.fromhex(bits),dtype=np.uint8) for bits in log['fill']]
    fields=np.unpackbits(np.stack(packed),axis=1)
    a.check(fields.shape==labels.shape and np.all((labels==0)|(fields==(labels>0))),'pinned field')
    for j in range(len(unique)):
        ii=inv==j
        a.check(np.all(loss[ii]==loss[ii][0]) and np.all(fields[ii]==fields[ii][0]),'shared input')
    if directory is not None:
        batch=frames(unique,n)
        theta=weights(directory,group,which,seal)
        check_forecast(log,batch,inv,forward(theta,batch))
    return int(loss.argmin()),fields
