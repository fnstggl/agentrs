"""Choose one last order, then cross buyer and inference on common evidence."""
import sys
import numpy as np
import torch
from . import port,choice,train,tutor,host,fit,search,grade,reuse,guided
from .records import (archive,read,measure,total,digest,canonical,require,eligible)

NAMES=('learned','shuffle','blind','uncertain','fixed','empty')
VOTES=('cold','delete','intact','restore','wrong','shuffled','boost')


@torch.inference_mode()
def estimate(h,x,y,binding,packet,wrong=False):
    port.check(x,y)
    require(len(x)==15,'lookahead')
    base,z=train.restore(h,False,10000)
    models,record=tutor.restore(h)
    n=24
    anchor=binding[0]
    subset=reuse.unpack(packet,binding,wrong)
    available=np.isin(np.arange(n),subset)[None]
    offer=choice.evidence(base,n,np.asarray([x]),np.asarray([y]),np.asarray([anchor]))
    def one(mask):
        values=choice.inputs(offer,np.asarray([x]),np.asarray([y]),mask)
        blind=choice.inputs(offer,np.asarray([x]),np.asarray([y]),mask,True)
        return [m(f)[0].numpy()for m,f in zip(models,[values,values,blind],strict=True)]
    full=one(available)
    blank=one(np.zeros_like(available))
    return dict(guide=z['sha'],value=record['sha'],available=subset,estimates=np.stack(full).tolist(),
                empty=np.stack(blank).tolist(),q=offer[0].tolist(),packet=packet.hex(),
                before=digest(canonical([x,y,binding])),bytes=train.checkpoint(h,False,10000).stat().st_size+
                tutor.location(h,10000).stat().st_size)


def plan(h,x,y,binding,packet,fixed):
    table=estimate(h,x,y,binding,packet)
    scores=np.array(table['estimates'])
    blank=np.array(table['empty'])
    q=np.array(table['q'])
    a=np.array(binding[1:])
    chooser={'learned':scores[0,:,0],'shuffle':scores[1,:,0],'blind':scores[2,:,0],
             'uncertain':-abs(q),'empty':blank[0,:,0]}
    choices={}
    for tag in NAMES:
        if tag=='fixed':
            word=fixed.copy()
            pred=8
            route=-1
        else:
            route=int(a[chooser[tag][a].argmax()])
            word=[4*binding[0]+3,4*route]*4
            pred=4 if q[route]>0 else 8
        port.order(15,word)
        choices[tag]=dict(route=route,word=word,forecast=-pred if min(y)<0 else pred,
                          before=digest(canonical([x,y,word])))
    return dict(table=table,choices=choices)


def buy(g,k,p,packet,binding,d):
    h=g-reuse.FIRST_NEW
    x,y=p['x'][:15],p['y'][:15]
    options,cost=measure(plan,h,x,y,binding,packet,p['x'][15])
    verify,replay=measure(plan,h,x,y,binding,packet,p['x'][15])
    require(canonical(options)==canonical(verify),'offer replay')
    meter=host.meter(d,host.noise(g))
    tapes={}
    for tag,c in options['choices'].items():
        u=c['word']
        v,fee=measure(meter,u,15)
        ax,ay=x+[u],y+[v]
        price=total(p['cost'],cost,fee)
        tapes[tag]=dict(x=ax,y=ay,sha=digest(canonical([ax,ay])),fee=fee,orders=16,
                         moves=416,cost=price,ok=eligible(price))
    require(tapes['fixed']['y']==p['y'],'control')
    return dict(options,tapes=tapes,cost=cost,replay=replay)


def weight(h,x,y,binding,packet,name):
    if name=='cold':
        return np.zeros(24),{}
    payload=b''if name=='delete'else packet
    v=estimate(h,x[:15],y[:15],binding,payload,name=='wrong')
    a=np.asarray(v['estimates'])
    b=np.asarray(v['empty'])
    if name=='boost':
        w=np.isin(np.arange(24),v['available']).astype(float)
    else:
        i=int(name=='shuffled')
        w=a[i,:,1]-b[i,:,1]
    w[binding[0]]=0
    return w,dict(receipt=digest(canonical(v)),packet=payload.hex(),slots=v['available'])


def vote(a,t,anchor,w):
    e=a[:,2:]==a[:,anchor+2,None]
    reward=(e@w)*.5
    reward[a[:,0]<2]=0
    idx,p=search.posterior(a,t.astype(float)-reward)
    return search.project(a,idx,p,dict(ticks=0,reward=reward.tolist()))


def apply(h,t,packet,binding,paths,paired):
    x,y=t['x'],t['y']
    (bank,loss,_,work),c=measure(guided.hypotheses,h,x,y,guided.SETTINGS['guide'])
    arms={}
    for name in (VOTES if paired else ['cold']):
        (w,info),fee=measure(weight,h,x,y,binding,packet,name)
        (s,b),u=measure(vote,bank,loss,binding[0],w)
        code=fit.package(s,dict(info=info,weight=w.tolist(),vote=b),total(c,fee,u),t['sha'])
        arms[name]=dict(body=code,price=fee,vote=u,score=grade.one(t,code,16,paths))
    if paired:
        for first,second in [('intact','restore'),('delete','cold')]:
            require(arms[first]['body']['raw']==arms[second]['body']['raw']and all(
                arms[first]['score'][i]==arms[second]['score'][i]for i in ('head','hits','features')),
                'restore')
    return dict(bank=work,make=c,arms=arms)


def condition(g,k,mode,old,packet):
    binding,d=reuse.environment(g,k,mode=='misleading')
    require(old['binding']==binding,'map')
    paths=reuse.goals(g,d)
    p=buy(g,k,old['purchase'],packet,binding,d)
    out={name:apply(g-reuse.FIRST_NEW,t,packet,binding,paths,name=='learned')
         for name,t in p['tapes'].items()}
    require(out['fixed']['arms']['cold']['body']['raw']==old['arms']['empty']['program']['raw'],
            'fixed buyer and fit parity')
    return dict(buy=p,programs=out,goals=digest(canonical(paths)))


def unit(g,k,prior):
    payload=bytes.fromhex(prior['packet'])
    return dict(g=g,k=k,cases={a:condition(g,k,a,c,payload)for a,c in prior['cases'].items()},
                sender=prior['sender'],predicate=prior['packet'])


if __name__=='__main__':
    a=read('reuse',reuse.FIRST_NEW)
    archive('question',lambda g,k:unit(g,k,a[g,k]),start=reuse.FIRST_NEW)
