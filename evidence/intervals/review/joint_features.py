"""Independent reconstruction of the short-grammar training features and credit."""
import numpy as np
if __package__:
    from . import interval_check as v
else:
    import interval_check as v

OPS = (np.add,np.subtract,np.minimum,np.maximum)
TERMS = [(i,i,-1) for i in range(6)]+[(i,j,op) for i in range(6) for j in range(6)
                                      for op in range(4) if i<=j or op==1]
MEMBERS = np.asarray([[int(j in (a,b)) for j in range(6)] for a,b,_ in TERMS])
ROOTOPS = np.asarray([[int(op==k) for k in range(4)] for _,_,op in TERMS])


def inputs(i):
    dense = np.random.default_rng(14896350+i).integers(-3,4,(30,8,6),dtype=np.int64)
    return np.concatenate((v.OPEN,dense))


def signals(x):
    z = np.empty((len(TERMS),len(x),8),dtype=np.int16)
    z[:6] = np.moveaxis(x,2,0)
    for j,(a,b,op) in enumerate(TERMS[6:],6):
        OPS[op](z[a],z[b],out=z[j])
    return z


def execute(z,indices,wires):
    """Evaluate many rows with the same wiring, new intervals beginning at the current tick."""
    r,s = wires
    g,p,h,q = z[indices.T]
    shape = p.shape
    a = b = np.zeros(shape[:2],dtype=np.int16)
    result = np.empty_like(p)
    for t in range(8):
        carry_a = g[:,:,t]<=(a,b,0)[r]
        na = a*carry_a+p[:,:,t]
        carry_b = h[:,:,t]<=(a,b,na,0)[s]
        a,b = na,b*carry_b+q[:,:,t]
        result[:,:,t] = a-b
    return result


def oriented(z,y):
    normal,reverse = abs(z-y),abs(z+y)
    plus,minus = normal.sum((1,2)),reverse.sum((1,2))
    flip = minus<plus
    normal[flip] = reverse[flip]
    return normal,np.column_stack((plus,minus)),np.where(flip,-1,1)


def average(z):
    return z.sum((1,2),dtype=np.int32).astype(np.float32)/np.float32(z.shape[1]*z.shape[2])


def profile(e,base):
    hits = e==0
    return [average(e)/4,average(hits),average(e[:,:,:1])/4,average(hits[:,:,:1]),
            average(e[:,:,-1:])/4,average(hits[:,:,-1:]),average(e<base),average(e>base),
            average((base>0)&hits),average((base==0)&~hits),average(e-base)/4]


def single(parent,slot,ids,pred,parent_value,y,base):
    f = np.zeros((16,32),dtype=np.float32)
    f[:,slot] = 1
    f[:,4:6] = (parent[4],parent[5]/2)
    f[:,6:10] = ROOTOPS[ids]
    f[:,10:14] = MEMBERS[ids]@MEMBERS[parent[:4]].T/3
    e,_,_ = oriented(pred,y)
    delta = pred-parent_value
    changed = delta!=0
    numbers = profile(e,base)+[average(changed),average(abs(delta))/4,average(changed[:,:,:1]),
                               average(changed[:,:,-1:]),average(changed&(base>0)),
                               average(changed&(base==0)),average(abs(np.diff(delta,axis=2)))/4]
    f[:,14:] = np.column_stack(numbers)
    return f,delta


def features(z,y,parent,sites,ids):
    """Only the observed prefix and one-edit candidate metadata cross this boundary."""
    v.check(z.shape==(105,16,8) and y.shape==(16,8),'visible tape')
    v.check(ids.shape==(2,16) and 0<=sites[0]<sites[1]<=3,'site pair')
    rows = np.tile(parent[:4],(33,1))
    rows[1:17,sites[0]],rows[17:,sites[1]] = ids
    v.check(np.all((rows!=rows[0]).sum(1)<=1),'single perturbations only')
    pred = execute(z,rows,parent[4:]).astype(np.int32)
    base = oriented(pred[:1],y)[0]
    left,a = single(parent,sites[0],ids[0],pred[1:17],pred[0],y,base)
    right,b = single(parent,sites[1],ids[1],pred[17:],pred[0],y,base)
    i,j = np.divmod(np.arange(256),16)
    u,w = a[i],b[j]
    e,_,_ = oriented(pred[0]+u+w,y)
    both = (u!=0)&(w!=0)
    stats = profile(e,base)+[average(both),average(both&(base>0)),average(both&(u==-w)),
                  average(u*w<0),average(u*w>0),average(abs(u+w))/4,
                  average((u[:,:,1:]!=0)&(w[:,:,:-1]!=0)),
                  average((u[:,:,:-1]!=0)&(w[:,:,1:]!=0))]
    return np.column_stack([left[i],right[j],*stats]).astype(np.float32)


def credits(z,y,parent,sites,ids,future):
    """Separate teacher computation. Fit every orientation on the first half only."""
    i,j = np.divmod(np.arange(256),16)
    rows = np.tile(parent[:4],(256,1))
    rows[:,sites[0]],rows[:,sites[1]] = ids[0,i],ids[1,j]
    forecast = execute(z,rows,parent[4:])
    _,costs,sign = oriented(forecast[:,:16],y)
    answer = forecast[:,16:]*sign[:,None,None]
    right = answer==future
    hits = right.sum((1,2))
    last = right[:,:,-1].sum(1)
    utility = ((hits+4*last)/16).astype(np.float32)
    return utility,dict(hits=hits.tolist(),last=last.tolist(),
        signs=''.join('+' if s>0 else '-' for s in sign),
        forecast=v.sha(answer.astype('<i2').tobytes()),errors=v.sha(costs.astype('<i4').tobytes()))


def rebuild(row):
    i = row['i']
    x = inputs(i)
    v.check(v.sha(x.astype(np.int8).tobytes())==row['x'],'practice schedule')
    y,parent,ids = [np.array(row[k],dtype=np.int32) for k in ('y','parent','ids')]
    z = signals(x)
    xmat = features(z[:,:16].copy(),y,parent,row['sites'],ids)
    truth = np.array(row['future'])
    target,record = credits(z,y,parent,row['sites'],ids,truth)
    v.equal(record,{k:row[k] for k in record},'fresh credit or signed forecasts')
    order = np.random.default_rng(15396350+i).permutation(256)
    return xmat,target,target[order]


def batch(group):
    return tuple(np.stack(a) for a in zip(*(rebuild(row) for row in group),strict=True))
