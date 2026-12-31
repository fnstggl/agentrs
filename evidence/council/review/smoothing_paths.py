"""Independent last-acceptance path enumeration for a full word of eight decisions."""
import numpy as np
from council.review.practice_read import check

# One bit per decision. State is the time index of the last acceptance,
# not a role ID. This distinguishes equal IDs reached through different paths.
HISTORY=(np.arange(256)[:,None]>>np.arange(8))&1
OWNER=np.zeros_like(HISTORY)
for t in range(1,8):
    OWNER[:,t]=np.where(HISTORY[:,t-1],t,OWNER[:,t-1])
INDEX=2*OWNER+HISTORY
OFFSET=np.cumsum([0]+list(range(1,9)))
INCIDENCE=np.zeros((256,36))
INCIDENCE[np.arange(256)[:,None],OFFSET[:-1]+OWNER]=1.


def paths(x,display):
    """Return per-word marginal likelihoods and posterior occupancy by time."""
    count=len(x)
    check(x.shape==(count,9) and display.shape==(count,8),'word shapes')
    weights=np.ones((2,count,256))
    for t in range(8):
        leader=x[:,:t+1]
        before=x[:,t:t+1]
        c=x[:,t+1:t+2]
        single=2*((leader!=c)&(c!=0))*(1+(leader==0))
        second=2*((before!=c)&(c!=0))*(1+(before==0))
        both=4-((4-single)*(4-second))//4
        appeal=np.where((leader==before)|(leader==c),single,both)
        # Probabilities in fourths and sensor likelihood in 150ths.
        accept=np.stack([single,appeal])
        seen=13+124*display[:,t:t+1]
        branch=np.empty((2,count,2*(t+1)))
        branch[:,:,::2]=(4-accept)*(150-seen)
        branch[:,:,1::2]=accept*seen
        weights*=np.take(branch,INDEX[:,t],axis=2)
    norm=weights.sum(axis=2)
    check(np.all(norm>0),'empty path law')
    visits=weights@INCIDENCE
    visits/=norm[:,:,None]
    return norm/600.**8,visits


def observations(x,y,size=25,caps=None):
    """Compute every requested prefix, mixing the two modes only at the end."""
    data=np.asarray(x,dtype=np.int64)
    replies=np.asarray(y,dtype=np.int64)
    b,n,width=data.shape
    if caps is None:
        caps=(n,)
    check(size>=2 and width==9 and replies.shape==(b,n,8) and
          np.all((data>=0)&(data<size)) and np.all((replies==0)|(replies==1)) and
          all(2<=t<=n for t in caps),'data range')
    # Correct orientation by nearest Hamming distance to the two known codes.
    orientation=np.zeros((2,8),np.int64)
    orientation[1,0]=1
    flip=np.count_nonzero(replies[:,:2]!=orientation,axis=(1,2))>8
    values=replies^flip[:,None,None]
    words=data.reshape(-1,9)
    signal=values.reshape(-1,8)
    marginal,visits=paths(words,signal)
    # Each pair (decision, prior time) gives at most two table additions.
    # The latent accept bit is deliberately absent from the table indices.
    dec,prior=np.tril_indices(8)
    current=words[:,dec+1]
    holder=words[:,prior]
    recent=words[:,dec]
    differs=holder!=recent
    bin1=(current*size+holder)*6+signal[:,dec]+2*differs
    bin2=(current*size+recent)*6+signal[:,dec]+4
    group=np.repeat(np.arange(b),n)
    flat=size*size*6
    bin1=bin1+flat*group[:,None]
    bin2=bin2+flat*group[:,None]
    time=np.tile(np.arange(n),b)
    matrices=[]
    traces=[]
    for k in caps:
        # Likelihood factors independently over whole purchased words.
        rates=marginal.reshape(2,b,n)[:,:,:k].prod(axis=-1)
        weights=rates/rates.sum(axis=0)
        mask=time<k
        region=weights[:,group[mask],None]*visits[:,mask,:]
        mass=region.sum(axis=0)
        same=np.bincount(bin1[mask].ravel(),weights=mass.ravel(),minlength=b*flat)
        other=np.bincount(bin2[mask].ravel(),weights=(mass*differs[mask]).ravel(),minlength=b*flat)
        out=(same+other).reshape(b,size,size,6)
        check(np.allclose(out[...,:4].sum(axis=(1,2,3)),8*k,rtol=0,atol=1.e-9),
              'one observation per decision')
        check(np.allclose(out[...,2:4].sum(axis=(1,2)),out[...,4:].sum(axis=(1,2)),rtol=0,atol=1.e-9),
              'matched alternatives')
        matrices.append(out)
        traces.append(weights[1])
    return np.stack(matrices),np.stack(traces)


def chunks(x,y,size,caps,width=32):
    batches=[]
    posteriors=[]
    for i in range(0,len(x),width):
        v,w=observations(x[i:i+width],y[i:i+width],size,caps)
        batches.append(v)
        posteriors.append(w)
    return np.concatenate(batches,axis=1),np.concatenate(posteriors,axis=1)
