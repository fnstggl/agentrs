"""Trace paid comparison evidence and recorded directions into the first writer."""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import sys
import numpy as np
if __package__:
    from . import check_profiles as p,check_policy as u,check_written as w
else:
    import check_profiles as p,check_policy as u,check_written as w

v=p.v
check=v.check
BITS=np.asarray(list(product(range(2),repeat=3)),np.int16)
LAYOUT={
    'live':('trained',10000,'trained'),
    'initial':('initial',10000,'trained'),
    'early':('trained',100,'trained'),
    'middle':('trained',1000,'trained'),
    'once':('once',10000,'trained'),
    'vote':('initial',10000,'trained'),
    'scramble':('rotate',10000,'trained'),
    'constant':('trained',10000,'flat'),
    'no_practice':('initial',10000,'flat'),
    'wrong_rules':('trained',10000,'rotated')}


def meter(y):
    z=np.asarray(y)*(1 if y[0]>=0 else -1)
    sweep=[]
    for scale in np.linspace(2.,3.,101):
        ticks=np.rint((z-z[0])/scale).clip(0,6)
        ticks[1]=min(ticks[1],1)
        residual=z-scale*ticks
        sweep.append((float(((residual-residual.mean())**2).sum()),ticks.astype(int).tolist()))
    _,ticks=min(sweep,key=lambda t:t[0])
    b,a=map(float,v.refit(ticks,z.tolist()))
    return z,[b,min(3.,max(2.,a))]


def simulate(pair,mask):
    # Whole local truth table. Evaluate one prefix row across the
    # whole slot dimension, padding missing requests through row 8.
    n,a,b=mask.shape
    states=np.zeros((2,n,9,b+1),np.int16)
    function=np.array([[sum(w*((key>>h)&1) for h,w in enumerate(r[:4]))>=r[-1] for key in range(16)]
                       for r in pair],np.int16)
    for i in range(1,9):
        for j in range(1,b+1):
            diag=states[:,:,i-1,j-1]
            key=2*(states[:,:,i,j-1]!=diag)+4*(states[:,:,i-1,j]!=diag)+8*(diag==i-1)
            if i<=a:
                key+=mask[:,i-1,j-1]
            states[:,:,i,j]=diag+function[np.arange(2)[:,None],key]
    return states[:,:,-1,-1]


def features(x):
    return (2*((x[...,None]>>np.arange(16))&1)-1).astype(np.float32)


@lru_cache(None)
def sample():
    return np.random.default_rng(9031).integers(-64,65,size=(16,1536))


@lru_cache(None)
def table(sides,pair):
    a,b=sides
    codes=np.array([[(i^255)+256*j for j in b] for i in a],np.int32)
    if len(a)==len(b) and min(len(set(a)),len(set(b)))==1:
        on_axis=np.diag(codes).tolist()
        order=list(dict.fromkeys(on_axis))
        index=np.array([order.index(k) for k in on_axis])
        if len(order)<=3 and np.all(np.diff(index)>=0):
            u=BITS[:,index]
            pattern=u[:,:,None] if len(set(b))==1 else u[:,None,:]
            mask=np.broadcast_to(pattern,(8,len(a),len(b)))
            return (order+[order[-1]]*2)[:3],simulate(pair,mask),None
    keys=np.array(sorted(set(codes.ravel())))
    signs=features(keys)@sample()>=0
    literal=signs[np.searchsorted(keys,codes)].transpose(2,0,1)
    counts=simulate(pair,literal)
    power=abs(signs@(counts-counts.mean(axis=1,keepdims=True)).T).max(axis=1)
    best=np.resize(np.argsort(-power,kind='stable')[:3],3)
    groups=(4*signs[best[0]]+2*signs[best[1]]+signs[best[2]])
    return keys[best],counts,groups


def evidence(x,y,pair,e):
    z,fit=meter(y)
    gap=max(abs(t-s) for t,s in zip(fit,e['meter'],strict=True))
    check(gap<1e-10 and e['rules']==pair,'meter or rules')
    # Reuse verified binary64 rounding of the two recorded meter
    # coefficients for the exact float32 potential digest.
    b,a=e['meter']
    weighted=[]
    columns=[]
    entries=0
    fallback=0
    scores=np.zeros(2)
    for word,t in zip(x[1:],z[1:]):
        ids,counts,labels=table(tuple(map(tuple,word)),tuple(map(tuple,pair)))
        columns.append(ids)
        entries+=counts.size
        ll=-.5*((t-b-a*counts)/.28)**2
        q=np.exp(np.maximum(-48.,ll))
        if labels is not None:
            q=np.array([np.bincount(labels,u,minlength=8) for u in q])*(8/len(labels))+1e-15
            fallback+=1
        scores+=np.log(q.mean(axis=1))
        weighted.append(q/q.sum(axis=1,keepdims=True))
    ids=np.asarray(columns,'<i4')
    masses=np.stack(weighted,axis=1).astype('<f4')
    check(e['sha']==v.sha(ids.tobytes()+masses.tobytes()),'potentials')
    check(entries==e['entries'] and fallback==e['generic'],'effort')
    diff=max(abs(scores-e['mass']))
    check(diff<1e-9 and scores.argmax()==np.argmax(e['mass']),'rule evidence')
    return int(scores.argmax()),ids,masses[int(scores.argmax())],gap,float(diff)


def profiles(folder):
    rules=json.loads((folder/'discovery.json').read_bytes())['results']
    profile={}
    for name,(config,n,basis) in LAYOUT.items():
        tag='trained' if config=='initial' else config
        result=json.loads((folder/f'train-{tag}-{n}.json').read_bytes())
        token=result['start' if config=='initial' else 'trained']
        profile[name]=[basis,rules[str(n)][basis]['rules'],token,1 if name in ('vote','once') else 4]
    return profile


def baseline(x,y,bill):
    predictions=np.asarray(u.static(x))
    score=p.score(y,predictions)
    base,alt=(bill['static'][k] for k in ('base','static'))
    check(base[0]==('Aligned' if y[0]>=0 else 'Reverse') and base[1]==v.LOW and
          alt[0]=='Binding' and d_valid(alt[1]),'controls')
    i,j=(s.index(1) for s in alt[1])
    check(abs(score[0]-base[2])<1e-7 and abs(score[7*(i-1)+j]-alt[2])<1e-7 and
          abs(score[1:].min()-alt[2])<1e-7,'library')
    limit={16:1.5,32:2.5}[len(x)]
    protect='base' if score[0]<=limit else 'static' if score[1:].min()<=limit else None
    check(bill['guard']==protect,'guard')
    return protect


def d_valid(rule):
    return w.d.valid('Binding',rule)


def replay(folder,buyer):
    design=profiles(folder)
    work=Counter()
    max_meter=max_rule=max_vote=0.
    sources=[v.archive(folder,key,buyer) for key in ('tapes','writer')]
    for tape,solution in zip(*sources,strict=True):
        x,readings=v.evidence(tape,buyer)
        for n in (16,32):
            y=readings[:n]
            q=solution['caps'][str(n)]
            m=q['models']
            b=q['bill']
            check(set(m)==w.FIRST and b['produced']==len(m) and set(b['paths'])==set(design),'labels')
            check(q['sha']==v.sha([x[:n],y]),'prefix')
            protect=baseline(x[:n],y,b)
            work['guard_'+str(protect)]+=1
            banks={}
            messages=0
            for name,(tag,pair,signature,steps) in design.items():
                e=b['evidence'][tag]
                check(e['rules']==pair,'checkpoint rules')
                if tag not in banks:
                    banks[tag]=evidence(x[:n],y,pair,e)
                    work.update(entries=e['entries'],generic=e['generic'],banks=1)
                selected,ids,mass,error,diff=banks[tag]
                max_meter=max(max_meter,error)
                max_rule=max(max_rule,diff)
                path=b['paths'][name]
                check(path['rule']==selected and path['params']==signature,'trained checkpoint')
                direction=np.array(path['directions'])
                check(direction.shape==(steps,16) and np.isfinite(direction).all() and
                      np.max(np.linalg.norm(direction,axis=1))<=1+1e-5,'directions')
                last=direction[-1]
                expected=np.rint(last*60/max(1e-8,max(abs(last)))).astype(int).reshape(2,8).tolist()
                check(path['v']==expected,'projected normal')
                if name=='vote':
                    signed=2*(mass@BITS.astype(np.float32))-1
                    unit=(signed[:,:,None]*features(ids)).sum((0,1))/np.sqrt(ids.size)
                    unit/=max(np.linalg.norm(unit),1e-6)
                    delta=max(abs(unit-last))
                    max_vote=max(max_vote,float(delta))
                    check(delta<1e-4,'vote')
                if protect:
                    law,params,_=b['static'][protect]
                    check(m[name]['kind']==law and m[name]['v']==params,'guard use')
                else:
                    model=m[name]
                    check(model['kind']=='induced' and model['v']==expected and
                          model['rule']==pair[selected] and model['edit']=='none','choice')
                messages+=steps*ids.size
            check(messages==b['messages'],'messages')
            if not protect:
                k=tape['k']
                work[k+'_decisions']+=1
                work[k+'_flat_identity']+=int(m['constant']['sha']==m['no_practice']['sha'])
                work[k+'_rotated_identity']+=int(m['wrong_rules']['sha']==m['live']['sha'])
                work[k+'_rotated_ties']+=int(len(set(b['evidence']['rotated']['mass']))==1)
                work[k+'_trained_ties']+=int(len(set(b['evidence']['trained']['mass']))==1)
                work[k+'_timing']+=int(w.KNOWN.get(tuple(m['live']['rule']))==k)
            work.update(paths=len(design),messages=messages)
    return dict(sources=[v.sha(z) for z in sources],checks=work,max_meter=max_meter,
                max_vote=max_vote,max_log_mass=max_rule)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('allot')
    buyers=sys.argv[2:] or ('blind','blocks','challenge')
    print(v.canonical({b:replay(folder,b) for b in buyers}).decode())
