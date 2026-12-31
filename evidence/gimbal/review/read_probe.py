"""Independent two-anchor likelihood and sensor verification for Probe."""
from collections import Counter
from itertools import combinations,product
from pathlib import Path
import argparse
import json
import numpy as np
if __package__:
    from .read_world import HERE,MUL,PROJ,archive,require,sha,signal
    from .read_tape import verify
else:
    from read_world import HERE,MUL,PROJ,archive,require,sha,signal
    from read_tape import verify

KV=9
SENSORS=[0,1,2,3,4,5,6,8]
OPEN=[[KV*i]+SENSORS[1:]for i in range(13)]
VAR=.32**2
CONTEXT=np.array([(1,0,0,0,0)]+[(2,a,0,b,0)for a,b in product(range(2),repeat=2)]
                 +[(3,*z)for z in product(range(2),repeat=4)])
MODE=CONTEXT[:,0]
ROWS=np.array(list(product(range(24),range(2),range(2))))
LEGAL=np.where(((MODE[:,None]>=2)|(ROWS[:,1]==0))&((MODE[:,None]==3)|(ROWS[:,2]==0)),
               -np.log(24.)-(MODE[:,None]-1)*np.log(2.),-np.inf)
SIMILAR=np.exp(-(PROJ[:,None]-PROJ[None])**2*.95**2/(8*VAR))


def menu():
    r=np.random.default_rng(730928)
    x=r.choice(4,(176,8),p=[.2,.2,.2,.4])
    x[:,0]=r.integers(1,4,176)
    pair=[]
    for i in (1,2):
        j=3-i
        for a in ([i,3,3],[i,3,0,0,3],[3,i,3],[3,i,0,0,3],[3,i,i,3],
                  [i,3,3,i,3,i,3,i],[i,3,3,j],[i,3,0,0,j],[3,3,i,j]):
            pair.append(a+[0]*(8-len(a)))
    return np.vstack([pair,x[np.any(x==3,axis=1)]])


MENU=menu()


def weights(l):
    a=l.max(axis=-1,keepdims=True)
    u=np.exp(l-a)
    v=u.sum(axis=-1,keepdims=True)
    return u/v,(a+np.log(v)).squeeze(-1)


def estimate(z,y,polarity):
    # Preserve ordered dot products on the actual first 13 orders.
    u=np.ravel(z)
    v=np.ravel(y)
    center=u-u.mean()
    a=(v-v.mean())@center/max(1.e-9,center@center)
    a=polarity*np.clip(polarity*a,.9,1.1)
    b=np.clip(v.mean()-a*u.mean(),-.30,.30)
    return a,b


def scan(y):
    observed=np.asarray(y)[:13]
    trials=[]
    patterns=PROJ[:,SENSORS]
    for sign in (1.,-1.):
        a,b=sign,0.
        for _ in range(4):
            l=-np.sum((observed[:,None,:]-b-a*patterns)**2,axis=-1)/(2*VAR)
            catalog=l.argmax(axis=1)
            catalog[0]=0
            a,b=estimate(patterns[catalog],observed,sign)
        dist,volume=weights(l)
        trials.append((l[0,0]+volume[1:].sum(),catalog,dist,a,b))
    _,catalog,dist,a,b=max(trials,key=lambda t:t[0])
    def quality(pair):
        j,k=pair
        s,t=catalog[[j,k]]
        prod,rev=MUL[s,t],MUL[t,s]
        cnt=np.sum((MUL[s]!=MUL[:,s])|(MUL[t]!=MUL[:,t]))
        prob=min(dist[j,s],dist[k,t])
        return prod!=rev,cnt==23,prob>.9999,abs(PROJ[prod]-PROJ[rev]).max(),prob,cnt
    roots=max(combinations(range(1,13),2),key=quality)
    return catalog,roots,a,b


def generate(catalog,roots):
    # Rows are full hypotheses, columns are the two known keys and the free key.
    c=np.repeat(CONTEXT,len(ROWS),axis=0)
    d=np.tile(ROWS,(len(CONTEXT),1))
    m=np.zeros((3,len(c),4),dtype=int)
    m[0,:,1:3]=catalog[list(roots)]
    m[1,:,1:3]=c[:,[1,3]]
    m[2,:,1:3]=c[:,[2,4]]
    m[:,:,3]=d.T
    return c[:,0],m


def execute(model,scripts,idx=None):
    laws,tables=model
    if idx is not None:
        laws,tables=laws[idx],tables[:,idx]
    columns=np.arange(len(laws))[None,:]
    u=np.zeros((len(scripts),len(laws)),int)
    z=u.copy()
    out=[]
    for symbol in scripts.T:
        rot,f,c=tables[:,columns,symbol[:,None]]
        bind=(symbol[:,None]!=0)&(laws==1)
        u=np.where(bind,rot,np.where(z^f,MUL[rot,u],MUL[u,rot]))
        z^=c
        out.append(u)
    return np.stack(out,axis=2)


def readings(model,roots,x):
    key,axis=divmod(np.asarray(x),9)
    symbols=np.where(key==0,0,np.where(key==roots[0],1,np.where(key==roots[1],2,3)))
    q=np.where(symbols==3,key,0).max(axis=1)
    require(np.all((symbols!=3)|(key==q[:,None])),'coupled peripheral keys')
    u=execute(model,symbols)
    return q,PROJ[u,axis[:,None,:]].reshape(len(x),21,96,8)


def infer(q,z,y,a,b):
    # Independent likelihood factors. Empty factors on anchor keys contribute unity.
    local=np.broadcast_to(LEGAL,(13,21,96)).copy()
    prior=np.log(np.choose(MODE-1,[1.,.25,.0625]))
    ll=-np.sum((a*z+b-np.asarray(y)[:,None,None,:])**2,axis=3)/(2*VAR)
    for i,s in zip(q,ll):
        if i:
            local[i]+=s
        else:
            prior+=s[:,0]
    marg,evidence=weights(local)
    post=weights(prior+evidence.sum(0))[0]
    return post,marg


def sensors(paths,mass):
    # Greedy one-sensor overlap update for each fixed script.
    i,j=np.triu_indices(len(mass),1)
    initial=np.sqrt(mass[i]*mass[j])
    cost=np.broadcast_to(initial,(len(paths),len(i)))
    choices=[]
    for keys in paths.transpose(2,0,1):
        similarity=SIMILAR[keys[:,i],keys[:,j]]
        # Match the reference reduction order for tied hypotheses.
        choose=np.einsum('ab,abc->ac',cost,similarity).argmin(1)
        choices.append(choose)
        cost=cost*similarity[np.arange(len(paths)),:,choose]
    best=int(cost.sum(1).argmin())
    return best,np.asarray(choices)[:,best],cost[best].sum()/initial.sum()


def reciprocal(p,roots):
    tests=np.zeros((6,8),dtype=int)
    tests[:,0]=1
    tests[:,1]=2
    tests[np.arange(6),2+np.arange(6)]=2
    idx=np.array([0,5,6,7,8])*96
    u=execute(generate(p,roots),tests,idx)
    h,v,relative=sensors(u,np.ones(len(idx)))
    return (np.array([0,*roots])[tests[h]]*9+v).tolist(),relative


def proposed(post,local,seen,model,roots):
    law=post[None,:,None]*local
    marg=law.sum(1)
    marg[:,:2]+=marg[:,2:4]
    marg[:,2:4]=0.
    q=min((k for k in range(1,13)if k not in roots),
          key=lambda k:(seen[k]>1,marg[k].max(),seen[k],k))
    mix=law[q].copy()
    mix[:,:2]+=mix[:,2:4]
    mix[:,2:4]=0.
    mass=mix.ravel()
    ix=np.argsort(-mass,kind='stable')[:np.clip(np.count_nonzero(mass>1.e-11),5,16)]
    u=execute(model,MENU,ix)
    j,v,relative=sensors(u,np.maximum(mass[ix],1.e-14)**.75)
    x=(9*np.array([0,*roots,q])[MENU[j]]+v).tolist()
    return x,dict(key=q,risk=1.-marg[q].max(),profiles=len(ix),winner=j,
                  relative_overlap=relative,mode_mass=[post[MODE==m].sum()for m in (1,2,3)])


def close(actual,expect):
    require(actual.keys()==expect.keys())
    for k,v in actual.items():
        if k in ('key','winner','profiles','mode'):
            require(v==expect[k],k)
        else:
            require(np.allclose(v,expect[k],rtol=0,atol=2.e-11),k)


def audit(t,r,stats):
    verify(t,'probe')
    x,y=t['x'],t['y']
    require(x[:13]==OPEN and t['events'][:13]==[dict(forecast=[0.]*8)]*13)
    p,roots,a,b=scan(y)
    require(t['work']==dict(roots=list(roots),scans=13,scripts=len(MENU),
             reciprocal=2,adaptive=17,steps=32*21*96*8))
    model=generate(p,roots)
    # Cache one command response matrix per order. The choice at i only
    # depends on factors constructed from orders 0 through i-1.
    q,z=readings(model,roots,x)
    log=[]
    for i,e in enumerate(t['events'][13:],13):
        post,local=infer(q[:i],z[:i],y[:i],a,b)
        if i<15:
            w,rel=reciprocal(p,roots if i==13 else roots[::-1])
            raw=post@z[i,:,0,:]
            fields=dict(relative_overlap=rel)
        else:
            count=np.bincount(q[:i],minlength=13)
            w,fields=proposed(post,local,count,model,roots)
            raw=(post[:,None]*local[fields['key']]).ravel()@z[i].reshape(-1,8)
        require(w==x[i],str((t['g'],t['k'],i,w,x[i],e,fields)))
        fields['forecast']=(a*raw+b).tolist()
        close(e,fields)
        stats['choices']+=1
        stats['profiles']+=fields.get('profiles',5)
        log.append([i,w,e])
    require(r['sha']==t['sha'])
    for n,tag in ((16,''),(32,'-cold')):
        observed=np.asarray(y[:n])
        scale,bias=a,b
        arm=r['arms']['hub'+tag]
        work=arm['work']
        require(work['roots']==list(roots) and work['steps']==3*n*21*96*8 and len(work['passes'])==3)
        for saved in work['passes']:
            post,local=infer(q[:n],z[:n],observed,scale,bias)
            h=int(post.argmax())
            m,f,r1,j,r2=CONTEXT[h].tolist()
            slots=ROWS[local[1:,h].argmax(1)]
            slots[roots[0]-1]=[p[roots[0]],f,r1]
            slots[roots[1]-1]=[p[roots[1]],j,r2]
            u,v,w=slots.T.tolist()
            if m==1 and u==list(range(1,13)):
                m=0
            spec=[m,u if m else [],v if m>1 else [],w if m>2 else []]
            raw=signal(spec,x[:n])[0]
            scale,bias=estimate(raw,observed,np.sign(scale))
            loss=np.square(scale*raw+bias-observed).sum()
            close(saved,dict(loss=loss,mode=m,peak=post[h]))
            stats['fit_passes']+=1
        require(arm['s']==spec)
        log.append([n,spec,work])
    return [t['sha'],log]


def run(root):
    stats=Counter()
    data=[audit(t,r,stats)for t,r in zip(archive(root,'buy-probe'),archive(root,'hub-probe'),strict=True)]
    return dict(stats=stats,sha=sha(data))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(run(p.parse_args().root),indent=2,sort_keys=True))
