"""Rival decisions with fixed-prefix sample using the original C++ endpoint generator."""
import argparse
from collections import Counter
import ctypes as ct
import json
import math
from pathlib import Path
import numpy as np
if __package__:
    from .read_active import preds,windows
    from .read_tape import legal
    from .read_world import FIRST,HERE,OPEN,archive,fit,require,sha,validate
else:
    from read_active import preds,windows
    from read_tape import legal
    from read_world import FIRST,HERE,OPEN,archive,fit,require,sha,validate

DEADLINES=(10,13,18,25)
WIDTH={3:[24,56,64],5:[80,224,384,640,64]}
BILLS=('group_count','partial_nodes','partial_trials','partial_conflicts','final_nodes',
       'node_cut','final_trials','final_conflicts','duplicate_admissions','beam_insertions')


def controls(x,y,w):
    n=len(x)
    rows=windows(x).T
    actual=np.ravel(y)
    require(w['complete']is False and w['control_ticks']==32*4*n)
    require(w['verification_ticks']==w['survivors']*4*n)
    costs=np.stack([rows!=q for q in (actual,7-actual)],axis=1)
    least=int(costs[:,:,8:].sum(2).min())
    require(w['lag_error']==least and w['best_lag']==int(costs.sum(2).min(1).argmin()))
    require(w['stop']is (least*5<=4*n-8))
    sign,error=fit(rows[0,:8],actual[:8])
    scans=[sign]if abs(error[0]-error[1])>=3 else [0,1]
    roles=[]if w['stop']else [(f,g)for f in scans for g in (3,5)]
    require([(q['sign'],q['branches'])for q in w['searches']]==roles)
    size=32
    for a in w['searches']:
        k=a['branches']
        choices=math.comb(32,15//k)
        counts=a['sizes']
        require(a['capacity']==WIDTH[k]and len(counts)==k)
        require(all(0<c<=m for c,m in zip(counts,WIDTH[k])))
        require(a['observations']==4*n-8 and a['group_count']==choices)
        require(a['partial_nodes']==1+sum(counts[:-2])and a['final_nodes']==counts[-2])
        require(a['partial_trials']==choices*a['partial_nodes'])
        require(a['final_trials']==choices*(a['final_nodes']-a['node_cut']))
        size+=counts[-1]
    require(32<=w['survivors']<=size)
    return roles


def recover(fn,x,y,w):
    rows=[[[j]]for j in range(32)]
    a,b=np.array(x,'i4'),np.array(y,'i4')
    require(len(x)in DEADLINES and a.shape==(len(x),35)and b.shape==(len(x),4))
    seen={validate(r)for r in rows}
    for log in w['searches']:
        g,f=log['branches'],log['sign']
        cap=np.array(WIDTH[g],'i4')
        out=np.empty((int(cap[-1]),16),'i4')
        costs=np.zeros(16,'u8')
        num=fn(len(x),a.ctypes.data,b.ctypes.data,f,g,cap.ctypes.data,out.ctypes.data,costs.ctypes.data)
        require(num==log['sizes'][-1]and 0<num<=len(out))
        require(costs[:10].tolist()==[log[m]for m in BILLS]and costs[10:10+g].tolist()==log['sizes'])
        bank=[sorted(sorted(part)for part in z.reshape(g,-1).tolist())for z in out[:num,1:]]
        scores=(preds(bank,x[2:])==(np.ravel(y[2:])^(7*f))).sum(1)
        require(scores.tolist()==out[:num,0].tolist()and int(scores.max())==log['score'])
        for s in bank:
            if validate(s)not in seen:
                seen.add(validate(s))
                rows.append(s)
    require(len(rows)==w['survivors'])
    return rows


def menu(r,n,count):
    if n<2:
        return [OPEN[n]]
    data=[list(range(8))*4,
          np.repeat(np.arange(8),[6,4,3,3,3,3,4,6]).tolist(),
          np.repeat(np.arange(8),[8,3,3,2,2,3,3,8]).tolist()]
    words=[]
    for i in range(count):
        p=r.permutation(data[max(0,i%4-1)]).tolist()
        words.append(p+p[:3])
    return words


def posterior(rows,x,y,literal=False):
    prior=[]
    for s in rows:
        g=len(s)
        if g==1:
            prior.append(.2 if s[0]==[0] else .1/31)
        elif len(x)<10:
            prior.append(.1/48)
        else:
            spaces=math.perm(32,15)//(math.factorial(15//g)**g*math.factorial(g))
            prior.append(.1/spaces)
    errors=np.zeros((len(rows),2))
    if x:
        u=preds(rows,x)
        errors[:,0]=(u!=np.ravel(y)).sum(axis=1)
        errors[:,1]=(u!=7-np.ravel(y)).sum(axis=1)
    base=np.array(list(map(math.log,prior)))if literal else np.log(np.array(prior))
    a=base[:,None]-errors*math.log(133)
    p=np.exp(a-a.max())
    return p/p.sum()


def benefit(votes,p):
    # Enumerate all four-digit clean responses in a joint tensor. Apply
    # the channel along each axis by a dense independent matrix product.
    design=.5*(p+p**.35/np.sum(p**.35))
    count=votes.shape[1]
    channel=(132*np.eye(8)+1)/140
    prob=np.zeros((count,8,8,8,8))
    for f in (0,1):
        key=tuple((votes^(7*f)).transpose(2,0,1))
        np.add.at(prob,(np.arange(count),*key),design[:,f,None])
    for axis in range(1,5):
        a=np.swapaxes(prob,axis,-1)
        prob=np.swapaxes(a@channel,axis,-1)
    q=prob.reshape(count,-1)
    require(np.max(abs(q.sum(1)-1.))<1.e-12)
    noise=-np.sum(channel[0]*np.log2(channel[0]))
    return -(q*np.log2(q)).sum(axis=1)-4*noise


def logged_order(votes,p):
    # Restore the prescribed floating reduction only in case of ambiguity.
    w=.5*p+.5*(p**.35)/(p**.35).sum()
    code=votes.astype('i4')@np.array([1,8,64,512],'i4')
    h=np.zeros((64,4096))
    np.add.at(h,(np.arange(64),code),w[:,0,None])
    np.add.at(h,(np.arange(64),4095-code),w[:,1,None])
    for stride in (1,8,64,512):
        s=h.reshape(64,-1,8,stride)
        mass=s.sum(2,keepdims=True)
        s*=.95-.05/7
        s+=.05/7*mass
    return -(h*np.log2(h)).sum(1)+4*(.95*np.log2(.95)+.05*np.log2(.05/7))


def run(root,library):
    beam=ct.CDLL(str(library)).beam
    beam.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]+[ct.c_void_p]*3
    beam.restype=ct.c_int
    info=Counter()
    registries=[]
    ties=[]
    for t in archive(root,'buy-rival'):
        legal(t)
        rng=np.random.default_rng(551239)
        rows=[[[j]]for j in range(32)]
        for g in (3,5):
            for _ in range(48):
                rows.append(sorted(sorted(v)for v in rng.permutation(32)[:15].reshape(g,-1).tolist()))
        work=t['work']
        require([v['n']for v in work['refits']]==list(DEADLINES))
        support=len(rows)
        expected=dict(menu=0,profile_ticks=0,forecast_ticks=0,channel_cells=0)
        for n,e in enumerate(t['events']):
            x,y=t['x'][:n],t['y'][:n]
            if n in DEADLINES:
                v=work['refits'][DEADLINES.index(n)]
                controls(x,y,v)
                support=v['survivors']
                rows=recover(beam,x,y,v)if t['g']==FIRST or v['stop']else None
                info['refits']+=1
                info['regenerated']+=int(rows is not None)
            else:
                expected['profile_ticks']+=support*4*n
            require(e['support']==support)
            count=1 if n<10 or support==32 else 64
            u=menu(rng,n,count)
            expected['menu']+=count
            expected['forecast_ticks']+=support*4*count
            expected['channel_cells']+=int(count>1)*count*4096*4
            index=e['index']
            require(e['count']==count and type(index)is int and 0<=index<count)
            require(t['x'][n]==u[index]and e['choice']==sha(u))
            probabilities=np.array(e['forecast'])
            require(probabilities.shape==(4,8)and probabilities.argmax(1).tolist()==e['prediction'])
            require(np.max(abs(probabilities.sum(1)-1.))<1.e-12 and probabilities.min()>.007)
            if count==1: require(e['information']is None)
            else: require(-1.e-11<e['information']<12.)
            if rows is None: continue
            p=posterior(rows,x,y)
            votes=preds(rows,u).reshape(-1,count,4)
            forecast=np.stack([p[:,0]@(votes[:,index]==j)+p[:,1]@(votes[:,index]==7-j)
                               for j in range(8)],axis=1)
            require(np.max(abs((1+132*forecast)/140-probabilities))<1.e-12)
            info['forecasts']+=1
            if count==1: continue
            value=benefit(votes,p)
            info['ranked']+=1
            if index!=int(value.argmax()):
                repeat=logged_order(votes,posterior(rows,x,y,True))
                require(index==int(repeat.argmax()) and repeat[index]==e['information'])
                alt=int(value.argmax())
                ties.append([t['g'],t['k'],n,index,alt,float(value[alt]-value[index]),
                             float(repeat[index]-repeat[alt])])
            info['argmax_roundoff']+=int(index!=int(value.argmax()))
            require(abs(value[index]-e['information'])<1.e-11 and value.max()-value[index]<1.e-11)
        require(all(work[j]==v for j,v in expected.items()))
        info.update(expected)
        registries.append([t['sha'],sha(t['events']),sha(work)])
    return dict(stats=info,digest=sha(registries),ties=ties)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--library',type=Path,default=Path('work/.cache/despike/rival.so'))
    a=p.parse_args()
    print(json.dumps(run(a.root,a.library),sort_keys=True,indent=2))
