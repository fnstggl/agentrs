"""NumPy readback and explicit adjoint for the proposed three-step graph model."""
import numpy as np
if __package__:
    from . import practice_read as p
else:
    import practice_read as p

SIZES=(4,8,12,16)
FLOOR=26/300


def features(batch,size=13,caps=SIZES):
    """Only the requested complete prefix enters the evidence tensor."""
    shape=(len(batch),size,size,6)
    count=np.zeros(shape,dtype=np.int16)
    pictures=[]
    previous=0
    for cap in caps:
        p.check(cap>previous and cap>=2 and all(min(len(x),len(y))>=cap for x,y in batch),
                "prefix cap")
        for j,(words,bits) in enumerate(batch):
            flip=p.invert(bits[:2])
            for x,y in zip(words[previous:cap],bits[previous:cap],strict=True):
                owner=0
                for t,raw in enumerate(y):
                    vote=raw^flip
                    challenger=x[1+t]
                    holder,prior=x[owner],x[t]
                    feature=vote if holder==prior else 2+vote
                    count[j,challenger,holder,feature]+=1
                    if holder!=prior:
                        count[j,challenger,prior,4+vote]+=1
                    if vote:
                        owner=t+1
        pictures.append(count.copy())
        previous=cap
    return np.stack(pictures)


def targets(batch):
    pairs,answers,route=zip(*(p.targets(w) for w in batch))
    return np.array(pairs),np.array(answers),np.mean(route,axis=1)


def sigmoid(v):
    return 1/(1+np.exp(-v))


def losses(logit,target):
    q=sigmoid(logit)
    r=FLOOR+(1-2*FLOOR)*q
    cost=-np.mean(target*np.log(r)+(1-target)*np.log1p(-r))
    d=(r-target)*(1-2*FLOOR)*q*(1-q)/(r*(1-r)*target.size)
    return cost,d


def swap(x):
    return x.swapaxes(-2,-1)


def evaluate(theta,x,pair,target,rate,gradient=False):
    # Each of the two attention channels is normalized separately
    # over possible opponents, including the downweighted unobserved.
    b,n=x.shape[:2]
    q=x.astype(np.float64)
    w={k:np.asarray(v,dtype=np.float64) for k,v in theta.items()}
    def linear(parent,z):
        return z@w[parent+'.weight'].T+w[parent+'.bias']
    directed=q.sum(-1)>0
    mask=(directed|swap(directed))[...,None]
    degree=(1+mask.sum(2))**.5
    v=np.log1p(q)
    idle=np.zeros((b,n,n,2))
    idle[:,0,:,0]=1
    idle[:,:,0,1]=1
    evidence=np.concatenate([v,v.swapaxes(1,2),idle],axis=3)
    local=np.tanh(linear('embed',evidence))
    fixed=(local*mask).sum(2)/degree
    keys=linear('address',local)+np.where(mask,0.,-5.)
    att=np.exp(keys-keys.max(axis=2,keepdims=True))
    att/=att.sum(axis=2,keepdims=True)
    left,right=att[...,0],att[...,1]
    state=np.zeros_like(fixed)
    rounds=[]
    for _ in range(3):
        msgs=np.concatenate([fixed,left@state,right@state],axis=2)
        ir,iz,im=np.split(msgs@w['cell.weight_ih'].T+w['cell.bias_ih'],3,axis=2)
        hr,hz,hm=np.split(state@w['cell.weight_hh'].T+w['cell.bias_hh'],3,axis=2)
        gate=sigmoid(ir+hr)
        retain=sigmoid(iz+hz)
        proposal=np.tanh(im+gate*hm)
        rounds.append((state,msgs,gate,retain,proposal,hm))
        state=retain*state+(1-retain)*proposal
    whole=np.broadcast_to(state[:,:,None,:],local.shape)
    duel=np.concatenate([whole,whole.swapaxes(1,2),local],axis=3)
    active=state[:,1:]
    maxima=active.max(axis=1)
    route=np.concatenate([state[:,0],active.mean(axis=1),maxima],axis=1)
    dh=np.tanh(linear('duel.0',duel))
    rh=np.tanh(linear('route.0',route))
    raw=linear('duel.2',dh)[...,0]
    logits=raw-swap(raw)
    clock=linear('route.2',rh)[:,0]
    ix=(np.arange(b)[:,None],pair[:,:,0],pair[:,:,1])
    tested=logits[ix]
    edge,dl=losses(tested,target)
    mode,dc=losses(clock,rate)
    scores=dict(edge=float(edge),mode=float(mode),joint=float(edge+.20*mode))
    report=dict(scores=scores,logits=logits,route=clock,tested=tested,attention=att)
    if not gradient:
        return report

    # Reverse all operations, including both uses of the pair readout.
    grad={k:np.zeros_like(v) for k,v in w.items()}
    def reverse(name,x,d,cell=''):
        a=name+'.weight'+cell
        b_=name+'.bias'+cell
        d2=d.reshape(-1,d.shape[-1])
        grad[a]+=d2.T@x.reshape(-1,x.shape[-1])
        grad[b_]+=d2.sum(axis=0)
        return d@w[a]
    def layer(name,x,h,d):
        dh=reverse(name+'.2',h,d[...,None])
        return reverse(name+'.0',x,dh*(1-h*h))
    dmatrix=np.zeros_like(logits)
    np.add.at(dmatrix,ix,dl)
    direct=layer('duel',duel,dh,dmatrix-swap(dmatrix))
    a,b_,dlocal=np.split(direct,3,axis=-1)
    ds=a.sum(axis=2)+b_.sum(axis=1)
    initial,avg,top=np.split(layer('route',route,rh,.2*dc),3,axis=-1)
    ds[:,0]+=initial
    ties=active==maxima[:,None,:]
    ds[:,1:]+=avg[:,None,:]/(n-1)+ties*(top[:,None,:]/ties.sum(axis=1,keepdims=True))

    datt=np.zeros_like(att)
    df=np.zeros_like(fixed)
    for old,msg,gate,retain,proposal,hm in reversed(rounds):
        t=ds*(1-retain)*(1-proposal*proposal)
        r=t*hm*gate*(1-gate)
        z=ds*(old-proposal)*retain*(1-retain)
        up=reverse('cell',msg,np.concatenate([r,z,t],axis=2),'_ih')
        ds=ds*retain+reverse('cell',old,np.concatenate([r,z,t*gate],axis=2),'_hh')
        row,dl_,dr_=np.split(up,3,axis=2)
        df+=row
        for j,dpart in enumerate((dl_,dr_)):
            datt[...,j]+=dpart@swap(old)
            ds+=swap(att[...,j])@dpart
    dz=att*(datt-(datt*att).sum(axis=2,keepdims=True))
    dlocal=dlocal+mask*(df/degree)[:,:,None,:]+reverse('address',local,dz)
    reverse('embed',evidence,dlocal*(1-local*local))
    report['grad']=grad
    return report


def infer(theta,x,y,size=25):
    """Return the matrix of raw comparison margins and raw policy logit."""
    inputs=features([(x,y)],size,caps=(len(x),))[0]
    # Dummy targets keep the diagnostic loss unused. They are referenced
    # only after computing both raw outputs.
    result=evaluate(theta,inputs,np.zeros((1,1,2),dtype=int),np.zeros((1,1)),np.zeros(1))
    return result['logits'][0],float(result['route'][0])
