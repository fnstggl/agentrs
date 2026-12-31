"""Measure return forecasts without sending evaluation outcomes into training."""
import gzip,json
import numpy as np
import torch
from .records import measure,commit_once,pack,path,require,digest
from . import practice,train,network


def training(h,shuffle):
    v=json.loads(gzip.decompress(train.trace(shuffle,h).read_bytes()))
    require(v['h']==h and v['shuffle']==shuffle,'training subject')
    z=v['history']
    require([a['n']for a in z]==list(train.STOPS),'points')
    rows=[r for a in z for r in a['rows']]
    require([r['t']for r in rows]==list(range(1,401)),'training order')
    return z,rows


def replay():
    # No cached optimizer. Recompute history zero without its training restart.
    net,a,b=train.blank(0)
    z,rows=training(0,False)
    require(train.segment(net,a,b,0,False,0,10000)==rows,'interrupted')
    return dict(steps=len(rows),end=train.fingerprint(net.parameters()),
                resumed=z[-2]['sha'],pairs=80000)


@torch.inference_mode()
def check(h):
    tables={}
    actual,first=training(h,False)
    control,second=training(h,True)
    require(all((u['prefix'],u['returns'])==(v['prefix'],v['returns'])
                for u,v in zip(first,second,strict=True)),'pairing')
    for variant,shuffle,stages in (('true',False,actual),('shuffled',True,control)):
        for r in stages:
            n=r['n']
            net,w=train.restore(h,shuffle,n)
            require(w['sha']==r['sha'],'weights')
            observed=[]
            for j in range(20):
                (m,x,y,ids,queries),feedback=practice.draw([710215,h,j],train.BATCH)
                t=network.incidence(m,x,y)
                guess=network.sample(net(m,t),ids).numpy()
                local=network.sample(net(m,t,0),ids).numpy()
                before=digest(guess.tobytes()+local.tobytes()+queries.tobytes())
                goal=practice.gains(feedback())
                observed.append((goal,guess,local,before))
            goal,guess,local=[np.vstack(v) for v in list(zip(*observed))[:3]]
            def assessment(a):
                return dict(mse=np.square(a-goal).mean(0).tolist(),
                            signed=np.where(a>0,goal,0).mean(0).tolist(),
                            amount=a.mean(0).tolist(),output=digest(a.tobytes()))
            keep=np.full(guess.shape,-.5,dtype='f')
            keep[:,-1]=0
            tables[variant+str(n)]=dict(sha=r['sha'],commitments=[v[-1]for v in observed],
                                      truth=digest(goal.tobytes()),outcome=goal.mean(0).tolist(),
                                      full=assessment(guess),direct=assessment(local),
                                      fixed=assessment(keep))
    require(len({v['truth']for v in tables.values()})==1,'validation stream')
    return dict(h=h,episodes=500,orders=16000,tables=tables)


def run():
    v,c=measure(replay)
    print('continuity',v,flush=True)
    a=[]
    for h in range(8):
        z,w=measure(check,h)
        a.append(dict(z,cost=w))
    commit_once(path('validation'),pack(dict(replay=v,cost=c,checks=a)))
    for k in a[0]['tables']:
        out=np.mean([[q['tables'][k][z]['mse']for z in ('full','direct','fixed')]for q in a],0)
        print(k,out[:,:7].mean(1).round(5),out[:,7].round(5))


if __name__=='__main__':
    run()
