"""Independent decoding of paired edits and paid consequences."""
from collections import Counter
from pathlib import Path
from functools import lru_cache
import argparse
import gzip
import json
import math
import numpy as np
if __package__:
    from .read_world import HERE,FIRST,archive,fields,require,sha,signal
else:
    from read_world import HERE,FIRST,archive,fields,require,sha,signal

ARMS=('learned','marginal','shuffled','paid','likelihood','random-pair',
      'n0','n100','n1000','identity')
BUYERS=('plain','cover','single','active','rival')


def seal(d):
    return sha({k:a.tobytes().hex()for k,a in d.items()})


def array(s):
    fields(s)
    mode,rows,older=s
    z=np.zeros(86,dtype='<i4')
    z[0]=mode
    if rows:
        ar=np.asarray(rows).ravel()
        z[1:1+len(ar)]=ar
    if older:
        z[-5:]=older
    return z


def decode(z):
    m=int(z[0])
    require(m in (2,3))
    out=[m,z[1:81].reshape(8,10).tolist(),z[81:].tolist() if m==3 else []]
    fields(out)
    return out


def construction(s):
    """Store the parent followed by transpositions, temporal changes and joint edits."""
    mode,rows,older=s
    require(mode in (2,3))
    moves=[(p,i,j,q)for p in range(8)for i in range(5)for j in range(5)
                     if i!=j for q in range(5 if mode==3 else 2)]
    count=len(moves)
    raw=np.repeat(array(s)[None,:],1+3*count,axis=0)
    for index,(p,i,j,q) in enumerate(moves,1):
        a,b=1+10*p+i,1+10*p+j
        if q<2:
            site=a+5
            new=(rows[p][5+i]-1+q+1)%3+1
        else:
            site=81+i
            cycle=[(i+step)%5 for step in (1,2,3,4)]
            new=cycle[(cycle.index(older[i])+q-1)%4]
        require(new!=raw[0,site])
        raw[index,[a,b]]=raw[0,[b,a]]
        raw[index+count,site]=new
        raw[index+2*count,[a,b,site]]=raw[0,b],raw[0,a],new
    return np.array(moves,dtype='<i8'),raw


def rollout(block,orders):
    """Vectorized simulator with state axes program, experiment, channel."""
    x=np.array(orders,dtype='i4')
    require(x.shape==(len(x),6) and x.min()>=0 and x.max()<8192)
    mode=block[0,0]
    require(mode in (2,3) and (block[:,0]==mode).all())
    tables=block[:,1:81].reshape(-1,8,10)
    features=np.empty((len(block),len(x),6),dtype='i4')
    zero=np.zeros((len(block),len(x),5),dtype='i4')
    now=before=zero
    for t,words in enumerate(x.T):
        field=tables[:,words//1024]
        speeds=field[:,:,5:]
        drive=(words[None,:,None]>>(5+field[:,:,:5]))&1
        if mode==2:
            initial=now
        else:
            history=np.take_along_axis(before,block[:,None,81:],axis=2)
            initial=(history+now+1)//2
        value=2*speeds*drive+((4-speeds)*initial+2)//4
        mask=(words[:,None]>>np.arange(5,dtype='i4'))&1
        features[:,:,t]=(value*mask).sum(2)
        before,now=now,value
    return features.reshape(len(block),-1)


def forecasts(block,moves,x,y,artificial):
    """Independent feature construction preserving the declared floating order."""
    z=rollout(block,x)
    late=rollout(block,artificial)
    target=np.asarray(y).reshape(-1)
    mid=target.mean()
    center=z.mean(1)
    diff=z-center[:,None]
    denom=(diff*diff).sum(1)
    gain=(diff*(target-mid)).sum(1)/np.maximum(denom,1.e-30)
    bias=mid-gain*center
    pred=z*gain[:,None]+bias[:,None]
    fresh=late*gain[:,None]+bias[:,None]
    e=pred-target
    changed=z[:,12:]-z[0,12:]
    count=(changed!=0).sum(1)
    scale=np.maximum(count,1)
    amp=np.abs(e)
    loss=(e**2).mean(1)
    u=np.maximum(1.-amp/8,0.).mean(1)
    improvement=loss[0]-loss
    prospective=abs(fresh-fresh[0])
    g=abs(gain)
    affected=changed!=0
    residual=(amp[0,12:]-amp[:,12:])*affected
    log_loss=np.log1p(loss)
    scalars=[np.ones(len(z)),block[:,0]==3,g,g-g[0],abs(bias)*.25,
             np.full(len(z),log_loss[0]),log_loss,log_loss[0]-log_loss,(u-u[0])*10,
             np.log1p(abs(improvement))*np.sign(improvement),
             abs(changed).sum(1)/scale*.25,count/(len(target)-12),np.log1p(scale),
             residual.sum(1)/scale,prospective.mean(1),prospective.max(1)*.25,(amp>2).mean(1)]
    extra=[scalars[i]*scalars[j]for i in (7,8,9,13,14)for j in (1,5,11,14)]
    one,two,both=np.split(np.column_stack(scalars+extra)[1:],3)
    a,b,c=np.split(changed[1:],3)
    joint=np.column_stack([both,one,two,moves[:,3]>=2,(a+b!=c).mean(1),
        ((a!=0)&(b!=0)).mean(1),((a!=0)&(c==0)).mean(1),
        ((a==0)&(b==0)&(c!=0)).mean(1),both[:,8]-one[:,8]-two[:,8],
        one[:,8]*two[:,8],both[:,13]-one[:,13]-two[:,13]])
    data=dict(pair=joint,one=one,two=two,paid=both[:,8]/10,reduction=improvement[-len(moves):],
              loss=loss,head=np.column_stack([gain,bias]),pred=pred,later=fresh)
    return data,changed


def synthetic(n):
    x=np.random.default_rng([87433,n]).integers(8192,size=(4,6))
    x[1]=x[0]
    x[1,0]^=32
    return x.tolist()


@lru_cache
def anchors(root,g):
    doc=json.loads(gzip.decompress((root/f'practice-{g}.json.gz').read_bytes()))
    require(doc['h']==g and len(doc['events'])==100)
    return doc['params']


@lru_cache
def weights(root,folder,g,step):
    path=folder/str(g)/f'{step}.json'
    record=json.loads(path.read_bytes())
    require((record['h'],record['b'])==(g,step))
    require(sha(record['state'])==record['stat'])
    require(set(record['state'])=={'joint','single'})
    params={}
    for name,width in [('joint',119),('single',37)]:
        mat=np.frombuffer(bytes.fromhex(record['state'][name]),dtype='<f8').reshape(width,width+2)
        require(np.isfinite(mat).all() and np.array_equal(mat[:,:width],mat[:,:width].T))
        normal=mat[:,:width]+np.eye(width)*3.
        coeff=np.linalg.solve(normal,mat[:,width:])
        require(np.max(abs(normal@coeff-mat[:,width:]))<1e-6,'normal equations')
        params[name]=coeff
    require(anchors(root,g)[str(step)]==record['parameter']==seal(params),'parameter link')
    return params


def scores(m,params,data):
    if m=='random-pair':
        return np.random.default_rng(69616).random(len(data['one']))
    if m in ('paid','likelihood'):
        return data['paid'] if m=='paid' else data['reduction']
    if m=='marginal':
        return ((data['one']+data['two'])@params['single'])[:,0]
    return (data['pair']@params['joint'])[:,int(m=='shuffled')]


def pick(z):
    rounded=np.round(z,12)
    j=int(rounded.argmax())
    return j+1 if rounded[j]>0 else 0


def check(root,folder,buyer):
    records=[archive(root,stage+'-'+buyer)for stage in ('buy','base','edit')]
    stats=Counter()
    aux={}
    receipt=[]
    for t,original,r in zip(*records,strict=True):
        h=t['g']-FIRST
        require(t['sha']==original['sha']==r['sha'] and r['audit']=='learned')
        require(set(r['arms'])=={m+tag for tag in ('','-cold')for m in ARMS})
        for n,tag in ((16,''),(32,'-cold')):
            u=original['arms']['reheat-minimum'+tag]
            x,y=t['x'][:n],t['y'][:n]
            require(u['prefix']==sha([x,y]))
            s=u['s']
            common={'anchor':u['sha']}
            dynamic=s[0]>=2
            if dynamic:
                moves,block=construction(s)
                future=synthetic(n)
                data,changes=forecasts(block,moves,x,y,future)
                count=len(moves)
                common.update(proposals=count,alternatives=len(block),synthetic=future,
                              edits=sha(moves.tobytes()),candidates=sha(block.tobytes()),
                              forecasts=seal(data),evaluations=(n+4)*len(block))
                stats.update(dynamic=1,actions=count,hypotheses=len(block),
                             trials=common['evaluations'])
            else:
                stats['static']+=1
            learned=r['arms']['learned'+tag]
            identity=r['arms']['identity'+tag]
            require(dict(identity,cost=learned['cost'])==learned,'identity')
            for m in ARMS:
                v=r['arms'][m+tag]
                require(v['prefix']==u['prefix'])
                if m!='identity':
                    require(all(v['cost'][k]>=u['cost'][k] for k in ('cpu','wall','kib')),'charge')
                if not dynamic:
                    event=dict(common,index=0,action=[],proposals=0)
                    j=0
                else:
                    step={'n0':0,'n100':1,'n1000':10}.get(m,100)
                    params=weights(root,folder,h,step)
                    z=scores(m,params,data)
                    j=pick(z)
                    if m=='n0':
                        require(j==0)
                    trial=2*count+j if j else 0
                    event=dict(common,step=step,parameters=seal(params),rank=sha(z.tobytes()),
                               index=j,trial=trial,maximum=float(z.max()),
                               action=moves[j-1].tolist()if j else [],
                               loss=[float(data['loss'][k])for k in (0,trial)])
                    proposed=decode(block[trial])
                    require(v['s']==proposed,'action applied')
                    measure=aux.setdefault(f"{t['k']} {n} {m}",Counter())
                    measure['decisions']+=1
                    if j:
                        require(np.sum(block[trial]!=block[0])==3,'joint syntax')
                        first,second,both=changes[[j,count+j,trial]]
                        paid_delta=event['loss'][1]-event['loss'][0]
                        measure.update(changed=1,tap=int(event['action'][3]>=2),
                                       no_paid=int(not both.any()),joint=int((both!=first+second).any()),
                                       only_both=int(((both!=0)&(first==0)&(second==0)).any()),
                                       paid_worse=int(paid_delta>1.e-12),paid_better=int(paid_delta< -1.e-12))
                    else:
                        measure['kept']+=1
                if j==0:
                    require(v['s']==s and v['raw']==u['raw'],'no edit')
                else:
                    require(v['sha']!=u['sha'],'missing graph change')
                w=v['work']
                require(event==w,str((t['g'],t['k'],n,m,[k for k in event if event[k]!=w.get(k)])))
                stats.update(decisions=1,no_op=int(j==0))
                receipt.append([t['g'],t['k'],n,m,u['sha'],v['sha'],sha(event)])
    return dict(stats=stats,effect=aux,digest=sha(receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--training',type=Path)
    p.add_argument('buyers',nargs='*',default=BUYERS)
    args=p.parse_args()
    folder=args.training or args.root.parent/'work/.cache/afterglow/training'
    print(json.dumps({b:check(args.root,folder,b) for b in args.buyers},sort_keys=True,separators=(',',':')))
