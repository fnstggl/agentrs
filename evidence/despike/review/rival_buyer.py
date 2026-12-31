"""Feedback design for distinguishing sparse age partitions."""
import hashlib
import json

import numpy as np

if __package__:
    from . import rival as r
else:
    import rival as r


WIDTH={3:[24,56,64],5:[80,224,384,640,64]}
REFRESH=(10,13,18,25)
MENU=64


def sha(obj):
    return hashlib.sha256(json.dumps(obj,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def candidates(rng,count):
    # All four windows have the same marginal stimulus distribution.
    out=np.empty((count,35),'u1')
    for i in range(count):
        if i%4<2:
            v=np.tile(np.arange(8),4)
        elif i%4==2:
            v=np.repeat(np.arange(8),[6,4,3,3,3,3,4,6])
        else:
            v=np.repeat(np.arange(8),[8,3,3,2,2,3,3,8])
        rng.shuffle(v)
        out[i,:32]=v
        out[i,32:]=v[:3]
    return out


def displayed(clean):
    # Mixture of a point mass and a uniform draw among all eight levels.
    return clean*(.95-.05/7)+.05/7


def information(raw,weights):
    # Shape (hypothesis, question, 4). Each sample's corruption is independent.
    size=raw.shape[1]
    keys=raw.astype('i4')@np.array([1,8,64,512],'i4')
    # Complementing four digits sends the radix-8 code v to 4095-v.
    hist=np.zeros((size,4096))
    indices=np.arange(size)[None,:]
    np.add.at(hist,(indices,keys),weights[:,0,None])
    np.add.at(hist,(indices,4095-keys),weights[:,1,None])
    for j in (1,8,64,512):
        blocks=hist.reshape(size,-1,8,j)
        mass=blocks.sum(2,keepdims=True)
        blocks*=.95-.05/7
        blocks+=(.05/7)*mass
    noise=-4*(.95*np.log2(.95)+.05*np.log2(.05/7))
    return -(hist*np.log2(hist)).sum(1)-noise


def forecast(raw,p):
    levels=np.arange(8)
    clean=np.sum((raw[:,:,None]==levels)*p[:,0,None,None]+
                 (raw[:,:,None]==7-levels)*p[:,1,None,None],axis=0)
    return displayed(clean)


def refresh(items,x,y):
    raw=r.predict(items,r.windows(x))
    return r.sign_errors(raw,y)


def run(ask):
    rng=np.random.default_rng(551239)
    items=list(r.SINGLE)
    for g in (3,5):
        for _ in range(48):
            items.append(r.encode(rng.permutation(32)[:15].reshape(g,-1).tolist()))
    # Before the first inverse solve, assign exact aggregate class masses
    # to the finite illustrative sample.
    initial=np.array([r.log_prior(m) if len(m)==1 else np.log(.1/48)for m in items])
    x,y,events=[],[],[]
    inverse=[]
    observed=np.zeros((len(items),2),dtype=int)
    money=dict(menu=0,profile_ticks=0,forecast_ticks=0,channel_cells=0)
    for n in range(32):
        if n in REFRESH:
            items,observed,fees=r.parts(x,y,WIDTH)
            inverse.append(dict(n=n,**fees))
        elif n:
            observed=refresh(items,x,y)
            money['profile_ticks']+=len(items)*4*n
        if n<REFRESH[0]:
            log=initial[:,None]-observed*r.LOG_ODDS
            p=np.exp(log-log.max())
            p/=p.sum()
        else:
            p=r.distribution(items,observed)
        # Concentrate the forecast, but expose more plausible alternatives
        # in the design criterion when one likelihood dominates.
        design=.5*p+.5*(p**.35)/(p**.35).sum()
        if n<2:
            menu=np.array([r.OPEN[n]],'u1')
        else:
            count=1 if n<REFRESH[0] or len(items)==32 else MENU
            menu=candidates(rng,count)
        values=r.predict(items,r.windows(menu)).reshape(len(items),len(menu),4)
        if len(menu)>1:
            info=information(values,design)
            i=int(info.argmax())
            benefit=float(info[i])
            money['channel_cells']+=len(menu)*4096*4
        else:
            i=0
            benefit=None
        word=menu[i].tolist()
        position=forecast(values[:,i],p)
        money['forecast_ticks']+=int(values.size)
        money['menu']+=len(menu)
        events.append(dict(n=n,before=sha([x,y,word]),forecast=position.tolist(),
                      prediction=position.argmax(1).tolist(),count=len(menu),index=i,
                      support=len(items),information=benefit,choice=sha(menu.tolist())))
        reply=ask(word[:])
        if type(reply)is not list or len(reply)!=4 or any(type(i)is not int or i not in range(8) for i in reply):
            raise ValueError('reply')
        x.append(word)
        y.append(reply[:])
    return dict(x=x,y=y,events=events,work=dict(money,refits=inverse))
