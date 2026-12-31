"""Replay paid words. Freeze all continuous forecasts before reading validation replies."""
import gzip,json
import numpy as np
from . import binding as b,learned,practice,proposals
from .records import (CACHE,digest,measure,require,commit_once,canonical,pack,path)

ROOT=CACHE/'rebind'
SHAPE=(len(b.MODES),3,*b.SHAPE)


def load(group,n=100,root=ROOT):
    if n==0:
        return b.start(group)
    return np.frombuffer((root/str(group)/f'{n-1}.state').read_bytes(),
                         dtype='<f8').reshape(SHAPE).copy()


def examples(group,j,log,w):
    x,y,more=practice.begin(group,j)
    stats=log['stats']
    require(digest(x.tobytes()+y.tobytes())==stats['observations'],'prefix')
    bank=proposals.offer(x,y,2)
    require(digest(bank.tobytes())==stats['frozen'],'structure')
    z=b.evidence(x,y,bank,2)
    forecast=[b.forward(item,z)[0] for item in w]
    seal=digest(np.asarray(forecast).tobytes())
    u,v=more()
    require(digest(u.tobytes()+v.tobytes())==stats['feedback'],'new observations')
    design=b.design(u,v)
    labels=v.reshape(len(u),1,96)
    values=[]
    for f in forecast+[b.average(z),b.middle(z)]:
        pred=(design@f[...,None])[...,0]
        values.append(float(np.log1p(.1*pred*labels).mean()))
    return (z,design,labels),dict(forecast=seal,input=stats['observations'],
              feedback=stats['feedback'],observed=values,new_moves=0,replayed_moves=stats['moves'])


def advance(group,j,log,state,first):
    current,record=examples(group,j,log,state[:,0])
    if not j:
        first=current
    outcomes={}
    for i,m in enumerate(b.MODES):
        z,d,y=first if m=='repeated' else current
        if m=='exchange':
            p=np.random.default_rng([615428,group,j]).permutation(len(z))
            d,y=d[p],y[p]
        val=b.step(state[i],j,z,d,y)
        outcomes[m]=dict(loss=val,seal=digest(state[i,0].tobytes()))
    return dict(record,updates=outcomes),first


def run(group,logs,blocks=100,root=ROOT):
    folder=root/str(group)
    folder.mkdir(parents=True,exist_ok=True)
    state=b.start(group)
    result=[]
    first=None
    for j in range(blocks):
        note=folder/f'{j}.json'
        saved=folder/f'{j}.state'
        old=digest(state.tobytes())
        if note.exists():
            row=json.loads(note.read_bytes())
            if not j:
                first,check=examples(group,j,logs[j],state[:,0])
                require(row['forecast']==check['forecast'],'repeat')
            state=load(group,j+1,root)
        else:
            (v,first),cost=measure(advance,group,j,logs[j],state,first)
            row=dict(v,old=old,new=digest(state.tobytes()),cost=cost,block=j)
            if saved.exists():
                require(saved.read_bytes()==state.tobytes(),'interruption')
            else:
                commit_once(saved,state.tobytes())
            commit_once(note,canonical(row))
        require(row['block']==j and row['old']==old and row['new']==digest(state.tobytes())
                and row['input']==logs[j]['stats']['observations']
                and row['feedback']==logs[j]['stats']['feedback'],'resume')
        result.append(row)
    return result


def reports():
    return json.loads(gzip.decompress(path('retune').read_bytes()))


if __name__=='__main__':
    data=[]
    for i,logs in enumerate(learned.histories()):
        rows=run(i,logs)
        data.append(rows)
        print(i,rows[-1]['new'][:12],flush=True)
    target=path('retune')
    if target.exists():
        require(data==reports(),'changed run')
    else:
        commit_once(target,pack(data))
