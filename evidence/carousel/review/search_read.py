"""Reconstruct paid losses and a small sample of the general search."""
import gzip
import json
import sys
import time
from pathlib import Path
import numpy as np
if __package__:
    from .read_single import digest,require
else:
    from read_single import digest,require


def flatten(spec):
    return [spec[0]]+sum(spec[1],[])


def simulate(population,x):
    # Vectorize over parallel candidate and question axes. Direct, Yield,
    # Dwell are indicated by first entry of a candidate.
    x=np.asarray(x,dtype=np.int64)
    rows=np.asarray(population,dtype=np.int8)
    mode=rows[:,0,None,None]
    motion=np.zeros((len(rows),8,6),dtype=np.int8)
    motion[:,1:]=rows[:,1:].reshape(-1,6,7).transpose(0,2,1)
    sites=np.arange(0,12,2,dtype=np.int8)
    held=False
    for tick in x[:,:-1].T:
        nxt=(sites+np.where(held,0,motion[:,tick]))%13
        same=np.zeros_like(nxt,dtype=bool)
        for i in range(6):
            for j in range(i):
                clash=nxt[...,i]==nxt[...,j]
                same[...,i]|=clash
                same[...,j]|=clash
        sites=np.where((mode==1)&same,sites,nxt)
        held=(mode==2)&same&np.logical_not(held)
    return (((sites-x[None,:,-1,None])%13)<4).sum(-1,dtype=np.int8)


def error(bank,x,y):
    gap=abs(simulate(bank,x)-np.asarray(y))
    return np.where(gap==0,0,4+gap).sum(1,dtype=np.int32)


def samples(rng,size):
    arr=np.repeat(np.arange(3,dtype=np.int8),size)
    draw=rng.integers(-1,2,(3*size,42),dtype=np.int8)
    return np.column_stack((arr,draw))


def forecast(cloud,logw,ref):
    rng=np.random.default_rng(401108)
    predictions=[]
    for n in (8,11):
        words=np.column_stack((rng.integers(8,size=(64,n)),rng.integers(13,size=64)))
        predictions.append(simulate(cloud,words))
    pred=np.ascontiguousarray(np.hstack(predictions))
    require(digest(pred.tobytes())==ref['synthetic'],'forecast inputs')
    w=np.exp(logw-max(logw))
    w/=w.sum()
    require(np.allclose(w,ref['mode'],rtol=1e-12,atol=1e-15),'law weights')
    # One weighted vote per endpoint particle, in fixed mode order.
    votes=np.zeros((128,7))
    for group,weight in zip(np.split(pred[1:],3),w):
        for i,col in enumerate(group.T):
            votes[i]+=weight*np.bincount(col,minlength=7)
    votes/=256
    scores=votes[np.arange(128),pred].sum(1)
    # Independent total checked before matching the exact storage arrangement.
    tally=np.empty((7,3,128),dtype=np.int64)
    for h,group in enumerate(np.split(pred[1:],3)):
        for i,col in enumerate(group.T):
            tally[:,h,i]=np.bincount(col,minlength=7)
    table=(tally*w[None,:,None]).sum(1)/256
    canonical=table[pred,np.arange(128)].sum(1)
    require(np.max(abs(canonical-scores))<1e-12,'forecast sums')
    require(digest(canonical.tobytes())==ref['values'],'agreements')
    scores=canonical
    chosen=int(np.round(scores,12).argmax())
    require(chosen==ref['choice'] and scores[chosen]==ref['agreement'],'forecast winner')
    return chosen


def replay(x,y,arms):
    for name,seed,count in [('library',401105,2048),('random',[401106,len(y)],23040)]:
        rng=np.random.default_rng(seed)
        bank=samples(rng,count)
        errs=np.concatenate([error(a,x,y) for a in np.array_split(bank,48)])
        w=arms[name]['work']
        j=int(errs.argmin()) if min(errs)<w['base'] else -1
        require(w['proposals']==digest(bank.tobytes()) and w['loss']==digest(errs.tobytes()),'simple proposals')
        require(w['index']==j and (j<0 or bank[j].tolist()==flatten(arms[name]['spec'])),'simple minimum')
    w=arms['posterior']['work']
    rng=np.random.default_rng([401107,len(y)])
    trail=[]
    best=w['base']
    saved=np.array(flatten(arms['old']['spec']),dtype=np.int8)
    def evaluate(a):
        nonlocal best,saved
        losses=error(a,x,y)
        trail.append(digest(a.tobytes()+losses.tobytes()))
        i=losses.argmin()
        if losses[i]<best:
            best=int(losses[i])
            saved=a[i].copy()
        return losses
    cloud=samples(rng,256)
    losses=evaluate(cloud)
    logmass=np.zeros(3)
    past=0
    for stage,temp in enumerate((.25,.5,1.,2.,4.,8.,16.)):
        record=w['steps'][stage]
        offsets=rng.random(3)
        replacement=[]
        for t,vals in enumerate(np.split(losses,3)):
            v=-(temp-past)*vals/4
            u=np.exp(v-v.max())
            logmass[t]+=np.log(u.sum()/256)+v.max()
            edges=np.cumsum(u)
            targets=(offsets[t]+np.arange(256))*(edges[-1]/256)
            replacement.extend((np.searchsorted(edges,targets,side='right')+t*256).tolist())
        cloud=cloud[replacement]
        losses=losses[replacement]
        moves=np.zeros(768,int)
        for j in range(12):
            a=cloud.copy()
            first=rng.integers(1,43,768)
            sites=[first]
            if j>=10:
                sites.append((first-1+rng.integers(1,42,768))%42+1)
            for loc in sites:
                index=(np.arange(768),loc)
                change=rng.integers(2,4,768)-1
                a[index]=(1+a[index]+change)%3-1
            candidate=evaluate(a)
            ok=rng.random(768)<np.exp((losses-candidate)*temp/4)
            cloud[ok]=a[ok]
            losses[ok]=candidate[ok]
            moves+=ok
        require(record['beta']==temp and np.allclose(logmass,record['weights'],rtol=1.e-14),'temperature')
        require(moves.reshape(3,256).sum(1).tolist()==record['accepted'],'moves')
        require(losses.reshape(3,256).min(1).tolist()==record['minima'],'stage minimum')
        require([len(set(map(bytes,group))) for group in np.split(cloud,3)]==record['distinct'],'diversity')
        past=temp
    evaluate(samples(rng,1280))
    require(digest(''.join(trail).encode())==w['trace'] and digest(cloud.tobytes())==w['final'],'search path')
    require(best==w['best'] and saved.tolist()==flatten(w['minimum']),'paid minimum')
    full=np.vstack([saved,cloud])
    pick=forecast(full,logmass,w['forecast'])
    require(full[pick].tolist()==flatten(arms['posterior']['spec']),'chosen graph')
    return dict(n=len(x),trace=w['trace'],stages=len(w['steps']),minimum=best,endpoint=pick)


def verify(t,fit,n,deep=False):
    keys=['old','minimum','library','random','posterior','identity']
    x,y=t['x'][:n],t['y'][:n]
    require(t['sha']==fit['sha']==digest([t['x'],t['y']]),'alignment')
    off=(y[0]-2)%7
    require(x[:2]==[[0]*6,[0]*5+[9]] and y[1]==(1+off)%7,'opening')
    y0=(np.asarray(y)-off)%7
    arms={k:fit['arms'][k+('-cold' if n==32 else '')] for k in keys}
    pop=[flatten(arms[k]['spec']) for k in keys]
    require(pop[0]==[0]+[1,-1,1,-1,1,-1,0]*6,'incumbent')
    vals=dict(zip(keys,map(int,error(pop,x,y0))))
    require(pop[-1]==pop[-2] and arms[keys[-1]]['work']==arms[keys[-2]]['work'],'identity')
    require(arms['minimum']['spec']==arms['posterior']['work']['minimum'],'minimum')
    stop=vals['old']==0 and off<2
    for k,r in arms.items():
        w=r['work']
        require(r['prefix']==digest([x,y]) and w['base']==vals['old'] and w['offset']==off,'prefix')
        require(w['direct']==stop,'early stop')
        if stop:
            require(r['spec']==arms['old']['spec'],'protected')
        elif k!='old':
            require(w['n']==(6144 if k=='library' else 69120),'count')
            require(w['best']==vals['minimum' if k in ('identity','posterior') else k],'loss')
    result=dict(minimum=int(vals['minimum']==0),selected=int(vals['posterior']==0),
                strictly_worse=int(vals['minimum']<vals['posterior']))
    if not stop:
        forecast_record=arms['posterior']['work']['forecast']
        result['concentrated_unfit']=int(max(forecast_record['mode'])>.99 and vals['minimum']>0)
    if deep and not stop:
        return result,replay(x,y0,arms)
    return result,None


def run(root):
    def get(name):
        return json.loads(gzip.decompress((Path(root)/(name+'.json.gz')).read_bytes()))
    out={}
    sample=[]
    for buyer in ('plain','pulse','pairs','mixed'):
        rows=get('buy-'+buyer)
        fits=get('base-'+buyer)
        require(len(rows)==len(fits)==40 and [r['k'] for r in rows]==['Keep','Code','Direct','Yield','Dwell']*8,'roster')
        for n in (16,32):
            total={}
            for i,(t,f) in enumerate(zip(rows,fits)):
                require((t['g'],t['k'])==(f['g'],f['k']),'join')
                z,s=verify(t,f,n,deep=(i==2 and buyer=='plain'))
                if i%5>=2:
                    for k,m in z.items():total[k]=total.get(k,0)+m
                if s:sample.append(s)
            out[f'{buyer}-{n}']=total
    return dict(all_traces=160,arms=1920,structural_per_line=24,structural=out,
                replay='first Direct row of plain',sample=sample)


if __name__=='__main__':
    start=time.process_time()
    print(json.dumps(run(sys.argv[1] if len(sys.argv)>1 else 'carousel'),sort_keys=True,separators=(',',':')))
    print('Search audit CPU seconds',time.process_time()-start,file=sys.stderr)
