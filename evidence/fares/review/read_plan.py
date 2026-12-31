"""Independent recipient public features, forward path and nomination."""
from functools import lru_cache
import gzip
import json
import numpy as np
import torch
from torch.nn.functional import linear,silu
from fares.review.read_world import require,sha
from fares.review.read_guidance import params,public
from fares.review.read_reuse import decode

BUYERS=('learned','shuffle','blind','uncertain','fixed','empty')
VOTES=('cold','intact','restore','wrong','shuffled','delete','boost')


@lru_cache(None)
def snapshot(root,prior,h):
    source,identity,size=params(root,prior,h,False,10000)
    receipt=json.loads(gzip.decompress((root/f'choices-{h}.json.gz').read_bytes()))
    stage=receipt['history'][-1]
    z=torch.load(prior/f'choice-{h}-10000.pt',map_location='cpu',weights_only=True)
    require((h,identity)==(receipt['h'],receipt['prior'])and (z['h'],z['n'])==(h,10000))
    measure=sha(b''.join(x.numpy().tobytes()for x in z['weights'].values()))
    require(stage['n']==10000 and measure==stage['rows'][-1]['post']==stage['sha']==z['sha'])
    return source,z['weights'],dict(guide=identity,value=measure,bytes=size+stage['storage'])


def affinity(state,x,y,anchor):
    parts,ids,c=public(x,y)
    def dense(key,z):
        return linear(z,state[key+'.weight'],state[key+'.bias'])
    def block(key,z):
        return dense(key+'.2',silu(dense(key+'.0',z)))
    pairs=torch.zeros(576,16)
    pairs.index_add_(0,ids,block('feature',parts))
    p=pairs.view(1,24,24,16)
    pair=p+p.swapaxes(1,2)
    context=block('law',c).view(1,1,1,16).expand_as(pair)
    h=torch.tanh(dense('bind',torch.cat((pair,context),dim=3)))
    off=1-torch.eye(24)
    for _ in range(2):
        msg=torch.tanh(dense('send',h)).permute(0,3,1,2)*off
        common=(msg@msg.transpose(2,3)).permute(0,2,3,1)/24**.5
        row=msg.mean(3).transpose(1,2)[:,:,None,:]
        h=h+block('update',torch.cat((h,common,row+row.transpose(1,2)),dim=3))
    return (torch.tanh(dense('edge',h))[0,:,:,0]*off).numpy()[anchor]


def features(x,y,q,members):
    require(len(x)==len(y)==15 and len(q)==24,'only the common paid prefix')
    observed={}
    for u,bill in zip(x[3:11],y[3:11],strict=True):
        k=u[1]//4
        require(k not in observed and u==[x[3][0],4*k]*4)
        observed[k]={4:1,8:-1}.get(abs(bill),0)
    inside=set(members)
    outside=set(range(24))-inside
    counts=[]
    for subgroup in (inside,outside):
        replies=[v for i,v in observed.items() if i in subgroup]
        counts.extend([replies.count(1)/4,replies.count(-1)/4,len(replies)/4])
    table=[]
    for i,p in enumerate(q):
        sign=observed.get(i,0)
        mask=i in inside
        table.append([i in observed,mask,bool(inside),mask and i in observed,p,abs(p),
                      sign>0,sign<0,sign if mask else -sign,*counts])
    return torch.tensor(np.asarray(table,dtype='f'))[None]


def lesson(z,first):
    outputs=[]
    for index in range(3):
        a=first.clone()
        if index==2:a[:,:,4:]=0
        for layer in (0,2,4):
            k=f'{index}.process.{layer}'
            v=linear(a,z[k+'.weight'],z[k+'.bias'])
            a=silu(v)if layer<4 else torch.tanh(v)
        outputs.append(a[0].tolist())
    return outputs


def tables(root,prior,h,x,y,binding,packet):
    net,z,meta=snapshot(root,prior,h)
    q=affinity(net,x,y,binding[0])
    def test(slots):
        return lesson(z,features(x,y,q,slots))
    blank=test([])
    items={}
    for key,body in [('intact',packet),('wrong',packet),('delete',b'')]:
        slots=decode(body,binding,key=='wrong')
        require(not slots or slots[0]==binding[0])
        items[key]=dict(meta,packet=body.hex(),available=slots,q=q.tolist(),empty=blank,
                        before=sha([x,y,binding]),estimates=test(slots)if slots else blank)
    return items


def plans(first,x,y,slot,fixed):
    require(len(y)==len(x)==15)
    candidates=slot[1:]
    rows=first['estimates']
    q=first['q']
    out={}
    for name in BUYERS:
        magnitude=8
        agent=-1
        word=fixed
        if name!='fixed':
            def preference(i):
                if name=='uncertain':return -abs(q[i])
                if name=='empty':return first['empty'][0][i][0]
                return rows[BUYERS.index(name)][i][0]
            agent=max(candidates,key=preference)
            magnitude=4 if q[agent]>0 else 8
            word=[slot[0]*4+3,agent*4]*4
        out[name]=dict(forecast=(-1 if any(v<0 for v in y)else 1)*magnitude,
                       before=sha([x,y,word]),route=agent,word=word)
    return out


def votes(table,anchor,arm):
    require(arm in VOTES)
    if arm=='cold':return np.zeros(24),{}
    z=table[arm if arm in ('delete','wrong')else 'intact']
    slots=z['available']
    model=int(arm=='shuffled')
    weights=np.zeros(24)
    for i in range(24):
        if i==anchor:continue
        if arm=='boost':
            weights[i]=float(i in slots)
        else:
            weights[i]=z['estimates'][model][i][1]-z['empty'][model][i][1]
    return weights,dict(slots=slots,packet=z['packet'],receipt=sha(z))


def incentive(bank,weights,anchor):
    ans=np.zeros(len(bank))
    for i in range(24):
        ans+=weights[i]*(bank[:,2+i]==bank[:,2+anchor])
    return np.where(bank[:,0]<2,0.,.5*ans)
